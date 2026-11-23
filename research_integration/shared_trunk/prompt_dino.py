"""Shared-trunk prompted DINOv2 for decoupled OCTTA (CPU-prepared; no GPU run here).

PromptDINO exposes the PromptViT interface that imagenet/method/doco.py uses, so native DOCO runs on it unmodified:
  .prompts (nn.Parameter [1, n, D]), .forward_features(x), .forward_raw_features(x), .vit.head.weight, .vit.forward_head(f)
Design (recorded in DESIGN_SHARED_TRUNK.md):
  * Backbone = official torch-hub dinov2_vitl14_lc (DINOv2-L/14 + linear4 IN-1k head), frozen; loaded from the local hub cache.
  * Blocks [0, k) are the SHARED TRUNK: computed once per image under no_grad, cached per row, shared by every branch
    (classification branch, detection branch, raw/anchor path). Prompts are inserted after the CLS token at block k, so
    only blocks [k, L) run per branch and backprop never enters the trunk (activation memory ~ L - k blocks).
  * Packed feature tensor (so DOCO's f[:, 0] is the final normalised CLS): [cls_L-1, patch_L-1 (P), cls_L-4, cls_L-3, cls_L-2],
    all after the final norm, prompt tokens stripped. forward_head rebuilds the official linear4 input
    cat(cls_L-4, cls_L-3, cls_L-2, cls_L-1, mean(patch_L-1)).
  * DOCO routing prototypes (.vit.head.weight) = the head columns that multiply the last-block CLS, W[:, 3D:4D]
    (DOCO uses cosine(CLS, class weight); this is the slice of the official head acting on that CLS).
"""
from __future__ import annotations

import hashlib
import os
from collections import OrderedDict

import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HUB = os.path.join(REPO, "reproduction_setup", ".runtime", "torch-cache")


def load_dinov2_lc_local(hub_dir: str | None = None):
    """Official dinov2_vitl14_lc from a local hub cache only (no download). Order: hub_dir arg, $ST_TORCH_HOME,
    the repo runtime cache (3060), then torch.hub.get_dir()'s parent (5080 default ~/.cache/torch)."""
    cands = [hub_dir, os.environ.get("ST_TORCH_HOME"), HUB, os.path.dirname(torch.hub.get_dir())]
    hub = next((os.path.join(c, "hub") for c in cands
                if c and os.path.isdir(os.path.join(c, "hub", "facebookresearch_dinov2_main"))), os.path.join(HUB, "hub"))
    repo = os.path.join(hub, "facebookresearch_dinov2_main")
    need = [repo, os.path.join(hub, "checkpoints", "dinov2_vitl14_pretrain.pth"),
            os.path.join(hub, "checkpoints", "dinov2_vitl14_linear4_head.pth")]
    miss = [p for p in need if not os.path.exists(p)]
    if miss:
        raise RuntimeError(f"DINOv2 not in local hub cache; missing {miss}. No download.")
    torch.hub.set_dir(hub)
    m = torch.hub.load(repo, "dinov2_vitl14_lc", source="local", pretrained=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _blocks(backbone):
    """Flat list of the L transformer blocks (handles chunked BlockChunk lists with Identity padding)."""
    if getattr(backbone, "chunked_blocks", False):
        out = []
        for ch in backbone.blocks:
            out.extend(b for b in ch if not isinstance(b, nn.Identity))
        return out
    return list(backbone.blocks)


class SharedTrunk:
    """Per-row cache of (a) tokens after block k-1 and (b) the raw packed output, shared across branches.
    Row key = sha1 of a fixed strided pixel subset; every hit is verified by exact row equality."""

    def __init__(self, lc_model, k: int, max_rows: int = 512):
        self.m = lc_model
        self.bb = lc_model.backbone
        self.blocks = _blocks(self.bb)
        self.L = len(self.blocks)
        if not 0 <= k <= self.L:
            raise ValueError(f"k={k} outside [0, {self.L}]")
        self.k = k
        self.take = list(range(self.L - 4, self.L))
        self.max_rows = max_rows
        self._rows: OrderedDict[str, dict] = OrderedDict()
        self.stats = {"trunk_rows": 0, "raw_rows": 0, "hits": 0}

    @staticmethod
    def _key(row: torch.Tensor) -> str:
        sub = row[:, ::17, ::19].contiguous().detach().cpu().numpy().tobytes()
        return hashlib.sha1(sub + str(tuple(row.shape)).encode()).hexdigest()

    def clear(self):
        self._rows.clear()

    @torch.no_grad()
    def _compute(self, x):
        h = self.bb.prepare_tokens_with_masks(x)
        inter = {}
        for i in range(self.k):
            h = self.blocks[i](h)
            if i in self.take:
                inter[i] = h
        trunk = h
        r = h
        for i in range(self.k, self.L):
            r = self.blocks[i](r)
            if i in self.take:
                inter[i] = r
        raw = self._pack(inter)
        return trunk, {i: inter[i] for i in self.take if i < self.k}, raw

    def _pack(self, inter):
        """inter: dict block -> tokens WITHOUT prompts (raw path) for all 4 take blocks."""
        nrm = self.bb.norm
        last = nrm(inter[self.L - 1])
        prev = [nrm(inter[i])[:, :1] for i in self.take[:-1]]
        return torch.cat([last] + prev, dim=1)

    def get(self, x):
        """Returns (trunk_tokens [B,1+P,D], trunk_inter {block: tokens} for take blocks < k, raw_packed [B,1+P+3,D])."""
        keys = [self._key(x[j]) for j in range(x.shape[0])]
        miss = [j for j, kk in enumerate(keys) if kk not in self._rows or not torch.equal(self._rows[kk]["x"], x[j])]
        if miss:
            t, ti, raw = self._compute(x[miss])
            for a, j in enumerate(miss):
                self._rows[keys[j]] = {"x": x[j].detach().clone(), "t": t[a], "ti": {b: v[a] for b, v in ti.items()},
                                       "raw": raw[a]}
                self._rows.move_to_end(keys[j])
            self.stats["trunk_rows"] += len(miss); self.stats["raw_rows"] += len(miss)
        self.stats["hits"] += x.shape[0] - len(miss)
        rows = [self._rows[kk] for kk in keys]
        while len(self._rows) > max(self.max_rows, x.shape[0]):
            self._rows.popitem(last=False)
        t = torch.stack([r["t"] for r in rows])
        ti = {b: torch.stack([r["ti"][b] for r in rows]) for b in rows[0]["ti"]}
        raw = torch.stack([r["raw"] for r in rows])
        return t, ti, raw


class ProtoHead(nn.Module):
    """DOCO routing prototypes: head columns acting on the last-block CLS (buffer, not trained)."""

    def __init__(self, W):
        super().__init__()
        self.register_buffer("weight", W)


class DinoFacade(nn.Module):
    """Stands in for PromptViT.vit: .head (routing prototypes) and .forward_head(packed) = official linear4 head."""

    def __init__(self, lc_model):
        super().__init__()
        lin = lc_model.linear_head
        D = lc_model.backbone.embed_dim
        self.embed_dim = D
        self.register_buffer("W", lin.weight.detach().clone())
        self.register_buffer("b", lin.bias.detach().clone())
        self.head = ProtoHead(self.W[:, 3 * D:4 * D].clone())

    def forward_head(self, f):
        P = f.shape[1] - 4
        lin_in = torch.cat([f[:, -3], f[:, -2], f[:, -1], f[:, 0], f[:, 1:1 + P].mean(1)], dim=1)
        return lin_in @ self.W.t() + self.b


class PromptDINO(nn.Module):
    """One branch: prompts inserted at block k of a frozen DINOv2 whose trunk [0,k) is shared via `trunk`."""

    def __init__(self, trunk: SharedTrunk, num_prompts: int = 8, init_std: float | None = None):
        super().__init__()
        object.__setattr__(self, "trunk", trunk)  # not a submodule: DINO weights stay out of state_dict/deepcopy
        self.vit = DinoFacade(trunk.m)
        D = trunk.bb.embed_dim
        self.num_prompts = num_prompts
        self.prompts = nn.Parameter(torch.zeros(1, num_prompts, D))
        # VPT xavier-uniform init as PromptViT (patch 14x14x3)
        val = (6.0 / float(3 * 14 * 14 + D)) ** 0.5
        nn.init.uniform_(self.prompts.data, -val, val)

    def reset(self):
        val = (6.0 / float(3 * 14 * 14 + self.prompts.shape[-1])) ** 0.5
        nn.init.uniform_(self.prompts.data, -val, val)

    def forward_raw_features(self, x):
        return self.trunk.get(x)[2]

    def forward_features(self, x):
        tr = self.trunk
        t, ti, _ = tr.get(x)
        n = self.prompts.shape[1]
        h = torch.cat([t[:, :1], self.prompts.expand(t.shape[0], -1, -1).to(t.dtype), t[:, 1:]], dim=1)
        inter = dict(ti)  # take-blocks inside the trunk: unprompted (shared)
        for i in range(tr.k, tr.L):
            h = tr.blocks[i](h)
            if i in tr.take:
                inter[i] = h
        nrm = tr.bb.norm
        last = nrm(inter[tr.L - 1])
        if tr.k < tr.L:  # prompts were inserted before the last block -> strip them (k == L: never inserted)
            last = torch.cat([last[:, :1], last[:, 1 + n:]], dim=1)
        prev = []
        for i in tr.take[:-1]:
            v = nrm(inter[i])  # CLS is index 0 with or without prompts
            prev.append(v[:, :1])
        return torch.cat([last] + prev, dim=1)

    def forward(self, x):
        return self.vit.forward_head(self.forward_features(x))


def block_cost(k: int, L: int = 24, branches: int = 2, raw_path: bool = True) -> dict:
    """Forward block-evaluations per image relative to ONE plain forward (L blocks) and backprop depth."""
    top = L - k
    fwd = k + top * (branches + (1 if raw_path else 0))
    return {"k": k, "forward_rel": fwd / L, "backprop_blocks_per_branch": top}

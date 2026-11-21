"""DCP (DINO-conditioned prompts) module and prompt-injection patch (DESIGN_INTERACTIVE_DB.md, AUDIT_DCP.md). No upstream change.

PromptViT (imagenet/method/vpt.py) injects ONE shared prompt tensor [1, P, 768] for the whole batch in `prompt_injection`
(the only injection point; used by forward_features and layers_cls_features_with_prompts). DCP replaces it, per call,
by P.expand(B) + U(P, D) with D = the DINOv2 last-block patch tokens of exactly the images in that call ([B, 256, 1024]).
U = gated multi-head cross-attention read-out: queries from the prompts, keys / values from D.
Two parity-safe initialisations:
  "gate0": g (P x 768) = 0, W_* xavier -> offset exactly 0; dL/dg != 0 at step 1, dL/dW = 0 at step 1, then scaled by g.
  "wo0"  : W_o = 0 (weight and bias), g = 1 -> offset exactly 0; dL/dW_o != 0 at step 1 (LoRA / zero-conv style).
When no tokens are set (`_dcp_tokens is None`) the native expand is used unchanged (e.g. routing, if so configured).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DCPReadout(nn.Module):
    def __init__(self, n_prompts=8, d_vit=768, d_dino=1024, d_attn=256, heads=4, init="wo0"):
        super().__init__()
        self.h, self.dh = heads, d_attn // heads
        self.q = nn.Linear(d_vit, d_attn)
        self.k = nn.Linear(d_dino, d_attn)
        self.v = nn.Linear(d_dino, d_attn)
        self.o = nn.Linear(d_attn, d_vit)
        for m in (self.q, self.k, self.v, self.o):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        if init == "gate0":
            self.g = nn.Parameter(torch.zeros(n_prompts, d_vit))
        elif init == "wo0":
            nn.init.zeros_(self.o.weight)
            nn.init.zeros_(self.o.bias)
            self.g = nn.Parameter(torch.ones(n_prompts, d_vit))
        else:
            raise ValueError(init)
        self.init_mode = init

    def forward(self, prompts, tokens):
        """prompts [1, P, dv] (the adapting VRDD prompts), tokens [B, N, dd] -> offsets [B, P, dv]."""
        B, N, _ = tokens.shape
        P = prompts.shape[1]
        q = self.q(prompts).view(1, P, self.h, self.dh).transpose(1, 2).expand(B, -1, -1, -1)   # [B, h, P, dh]
        k = self.k(tokens).view(B, N, self.h, self.dh).transpose(1, 2)                          # [B, h, N, dh]
        v = self.v(tokens).view(B, N, self.h, self.dh).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / self.dh ** 0.5, dim=-1)                    # [B, h, P, N]
        out = (att @ v).transpose(1, 2).reshape(B, P, self.h * self.dh)
        return self.g * self.o(out)


def install(prompt_vit, readout):
    """Patch prompt_vit.prompt_injection; set prompt_vit._dcp_tokens to [B, N, dd] (or None) before each forward."""
    prompt_vit._dcp_tokens = None
    # stored outside nn.Module registration: the read-out must not enter PromptViT.state_dict (DOCO's strict
    # load_model_and_optimizer at bootstrap and the runtime boundary state would otherwise change or fail)
    prompt_vit.__dict__["_dcp_readout"] = readout
    prompt_vit._dcp_last_offset_norm = None

    def prompt_injection(x):
        if prompt_vit.num_prompts <= 0:
            return x
        tok = prompt_vit._dcp_tokens
        base = prompt_vit.prompts.expand(x.shape[0], -1, -1)
        if tok is None:
            p = base
        else:
            if tok.shape[0] != x.shape[0]:
                raise RuntimeError(f"DCP tokens for {tok.shape[0]} images, forward has {x.shape[0]}")
            off = readout(prompt_vit.prompts, tok.to(device=x.device, dtype=x.dtype))
            prompt_vit._dcp_last_offset_norm = float(off.detach().norm(dim=(1, 2)).mean())
            p = base + off
        return torch.cat((x[:, :1, :], p, x[:, 1:, :]), dim=1)

    prompt_vit.prompt_injection = prompt_injection
    return prompt_vit


# ---------------------------------------------------------------------------------------------------------------------
# Harness pieces (pure PyTorch, CPU-testable; used by strong_method/run_dcp.py)
# ---------------------------------------------------------------------------------------------------------------------
class DCPOptimizer:
    """One object with step()/zero_grad() as DOCO expects, built per batch by DOCO._build_prompt_optimizer.
    Prompts: the harness's own prompt optimizer (PersistentAdamW for PO_LR arms, fresh native AdamW for A0_DCP), untouched.
    Read-out: one AdamW over the read-out parameters that lives for the whole process (state carried across batches) and
    is restored across domains from dcp_state.pt. It is not stepped during the stream bootstrap or when frozen.
    Gradient norms are recorded right before each step (online monitoring, no labels)."""

    def __init__(self, readout, lr_u, frozen):
        self.readout, self.frozen = readout, frozen
        for p in readout.parameters():
            p.requires_grad_(not frozen)
        self.opt_u = None if frozen else torch.optim.AdamW(readout.parameters(), lr=lr_u, weight_decay=0.0)
        self.opt_p = None
        self.train_readout_now = False
        self.last_grads = {k: 0.0 for k in ("prompts", "g", "q.weight", "k.weight", "v.weight", "o.weight")}  # fixed keys (CSV)

    def bind(self, opt_p, bootstrap):
        self.opt_p = opt_p
        self.train_readout_now = (not self.frozen) and (not bootstrap)
        return self

    def _norms(self):
        g = {"prompts": float(self.opt_p.param_groups[0]["params"][0].grad.norm())
             if self.opt_p.param_groups[0]["params"][0].grad is not None else 0.0}
        for n, p in self.readout.named_parameters():
            if n.endswith("weight") or n == "g":
                g[n] = float(p.grad.norm()) if p.grad is not None else 0.0
        return g

    def step(self):
        self.last_grads = self._norms()
        self.opt_p.step()
        if self.train_readout_now:
            self.opt_u.step()

    def zero_grad(self):
        self.opt_p.zero_grad()
        if self.opt_u is not None:
            self.opt_u.zero_grad()
        else:
            for p in self.readout.parameters():
                p.grad = None

    # DOCO / the runtime boundary state call model.optimizer.state_dict() / load_state_dict() (S1 BLOCKED on 2026-11-22 without
    # these). They carry the PROMPT optimizer only, exactly as for PO_LR; the read-out and its AdamW go to dcp_state.pt.
    def state_dict(self):
        return self.opt_p.state_dict()

    def load_state_dict(self, sd):
        return self.opt_p.load_state_dict(sd)

    @property
    def param_groups(self):
        return self.opt_p.param_groups

    @property
    def defaults(self):
        return self.opt_p.defaults

    def state(self):
        return {"readout": {k: v.detach().cpu().clone() for k, v in self.readout.state_dict().items()},
                "opt_u": None if self.opt_u is None else self.opt_u.state_dict()}

    def load(self, st, device):
        self.readout.load_state_dict({k: v.to(device) for k, v in st["readout"].items()})
        if st["opt_u"] is not None and self.opt_u is not None:
            self.opt_u.load_state_dict(st["opt_u"])
            for s in self.opt_u.state.values():
                for k, v in s.items():
                    if torch.is_tensor(v):
                        s[k] = v.to(device) if k != "step" else v


def load_dinov2_lc_local():
    """DINOv2-L/14 + linear head from the local torch hub cache only (no download; the prompts forbid downloads).
    Refuses if the cached repo or either checkpoint is missing."""
    import os
    hub = torch.hub.get_dir()
    repo = os.path.join(hub, "facebookresearch_dinov2_main")
    need = [repo, os.path.join(hub, "checkpoints", "dinov2_vitl14_pretrain.pth"),
            os.path.join(hub, "checkpoints", "dinov2_vitl14_linear4_head.pth")]
    miss = [p for p in need if not os.path.exists(p)]
    if miss:
        raise RuntimeError(f"DINOv2 not in the local torch hub cache ({hub}); missing {miss}. No download: set TORCH_HOME.")
    return torch.hub.load(repo, "dinov2_vitl14_lc", source="local", pretrained=True)


def select_tokens(full_tokens, mode, cls_tokens=None):
    """full_tokens [B, N, dd] patch tokens of the whole batch in batch order. mode: paired | shuffled | cls."""
    if mode == "paired":
        return full_tokens
    if mode == "shuffled":   # tokens of the next image of the same batch (same corruption, other semantics)
        return torch.roll(full_tokens, shifts=1, dims=0)
    if mode == "cls":
        if cls_tokens is None:
            raise ValueError("cls mode needs cls tokens [B, 1, dd]")
        return cls_tokens
    raise ValueError(mode)


def install_token_routing(doco, ctx):
    """Wrap the DOCO instance so each prompted forward receives the tokens of exactly its images.
    ctx["tokens"] = [B, N, dd] for the current batch (set by the harness before doco(x)), ctx["bootstrap_native"] = True
    keeps the stream bootstrap native. Routing (_compute_routing_features) always runs unconditioned (tokens None)."""
    pv = doco.model
    orig = {n: getattr(doco, n) for n in ("_split_batch", "_compute_routing_features", "_refine_existing_prompt",
                                           "_bootstrap_new_prompt", "_infer_id_without_adaptation", "_infer_ood")}
    ctx.setdefault("calls", [])

    def with_tokens(name, sel):
        def f(*a, **k):
            tok = ctx.get("tokens")
            pv._dcp_tokens = None if (tok is None or sel is None) else sel(tok)
            ctx["calls"].append((name, None if pv._dcp_tokens is None else int(pv._dcp_tokens.shape[0])))
            pv._dcp_last_offset_norm = None
            try:
                return orig[name](*a, **k)
            finally:
                ctx[f"offset_norm{name}"] = pv._dcp_last_offset_norm   # online monitor, per call type
                pv._dcp_tokens = None
        return f

    def split(*a, **k):
        info = orig["_split_batch"](*a, **k)
        ctx["id_mask"] = info["id_mask"]
        return info

    idm = lambda t: t[ctx["id_mask"]]            # noqa: E731
    odm = lambda t: t[~ctx["id_mask"]]           # noqa: E731
    doco._split_batch = split
    doco._compute_routing_features = with_tokens("_compute_routing_features", None)
    doco._refine_existing_prompt = with_tokens("_refine_existing_prompt", idm)
    doco._bootstrap_new_prompt = with_tokens("_bootstrap_new_prompt", None)      # native bootstrap
    doco._infer_id_without_adaptation = with_tokens("_infer_id_without_adaptation", idm)
    doco._infer_ood = with_tokens("_infer_ood", odm)
    return ctx

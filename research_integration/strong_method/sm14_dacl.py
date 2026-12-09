"""DACL: DINOv2-anchored complementarity loss for the TRIADE detection branch (PROTOCOL_SM14_DACL.md, frozen 2026-12-09).

Loss on the refine steps of arm PO_LR_DACL<k>_ALL (the TRIADE branch A, every sample of the batch admitted):
    L = L_DOCO(A) + lambda * rho_B(r_A, r_V)^2
    e_A = lse(head(K2_A(f_A)))   in graph; K2_A affine from the branch's own K2 state BEFORE this batch (detached)
    e_V = lse(K2_V(z_V))         constant: stored PO_LR logits of the same stream/seed/batch, K2 replayed from domain 0
    e_D = lse(z_D)               constant: DINOv2-L/14 lc cache
    r_X = (e_X - mean) - beta_X (e_D - mean),  beta_X = sg(cov(e_X, e_D) / var(e_D))   (batch statistics, 64 samples)
    rho_B = Pearson correlation over the batch
Only the part of the two ViT energies not explained by the frozen DINOv2 energy is decorrelated; no subset is selected
by any score. lambda = 0 (arm DACL0) computes and logs rho but never adds it, so its trajectory equals PO_LR_ALL.
K2 rule = research_integration/strong_method/diag/final_tables_k2.py K2 (EMA 0.9 on mean and std of 64-sample blocks,
std ddof 0 + 1e-6, state carried over the domains of a stream, logits rounded to fp16 as stored).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
HEAD = REPO / "research_integration/strong_method/diag/head_vitb_augreg2_wb.npz"
BS, RHO_K2, EPS_SD, EPS_RHO = 64, 0.9, 1e-6, 1e-8


def lse_np(L):
    L = L.astype(np.float64)
    m = L.max(1, keepdims=True)
    return (m + np.log(np.exp(L - m).sum(1, keepdims=True)))[:, 0]


class K2State:
    """Causal K2 in float64 on fp16-rounded logits, identical rule to final_tables_k2.K2."""

    def __init__(self, W, b, mu_src, sd_src):
        self.W, self.b = W.astype(np.float64), b.astype(np.float64)
        self.pinv = np.linalg.pinv(self.W)
        self.mu_src, self.sd_src = mu_src.astype(np.float64), sd_src.astype(np.float64)
        self.mu = self.sd = None

    def update(self, L):
        """Consume logits block by block (as stored, fp16); return the K2 logits of these samples."""
        f = (np.asarray(L, dtype=np.float16).astype(np.float64) - self.b) @ self.pinv.T
        out = np.empty_like(f)
        for i in range(0, len(f), BS):
            x = f[i:i + BS]
            mu, sd = x.mean(0), x.std(0) + EPS_SD
            self.mu = mu if self.mu is None else RHO_K2 * self.mu + (1 - RHO_K2) * mu
            self.sd = sd if self.sd is None else RHO_K2 * self.sd + (1 - RHO_K2) * sd
            out[i:i + BS] = (x - self.mu) / self.sd * self.sd_src + self.mu_src
        return out @ self.W.T + self.b

    def affine(self):
        """f_K2 = a * f + c with the current state (None before the first block)."""
        if self.mu is None:
            return None
        a = self.sd_src / self.sd
        return a, self.mu_src - a * self.mu


def dacl_rho(eA, eV, eD):
    """Pearson correlation of the DINOv2-residualised energies; gradient flows into eA only. Returns (rho, ok)."""
    eV, eD = eV.detach(), eD.detach()
    dc = eD - eD.mean()
    vd = (dc * dc).sum()
    ac = eA - eA.mean()
    vc = eV - eV.mean()
    if float(vd) < EPS_RHO:
        return torch.zeros((), dtype=eA.dtype, device=eA.device), False
    beta_a = ((ac.detach() * dc).sum() / vd)
    beta_v = ((vc * dc).sum() / vd)
    rA = ac - beta_a * dc
    rV = vc - beta_v * dc
    nA, nV = rA.norm(), rV.norm()
    if float(nV) < EPS_RHO or float(nA.detach()) < EPS_RHO:
        return torch.zeros((), dtype=eA.dtype, device=eA.device), False
    return (rA * rV).sum() / (nA * nV), True


def energy_k2(head, f, a, c):
    """In-graph energy of the K2-calibrated CLS feature (fc_norm is Identity for this model; gated in Ctx)."""
    return torch.logsumexp(head(f * a + c), dim=1)


def add_term(loss, eA, ctx, lam, log):
    """lambda = 0: loss returned unchanged (same object); rho still logged."""
    rho, ok = dacl_rho(eA, ctx["eV"], ctx["eD"])
    log["dacl_rho"] = float(rho.detach()) if ok else ""
    log["dacl_ok"] = ok
    if lam == 0 or not ok:
        return loss
    return loss + lam * rho * rho


class Ctx:
    """Per-domain context: constant e_V / e_D for the domain, own K2_A state replayed from the stored previous domains."""

    def __init__(self, arm, runs, tag, stream, domains, index, labels, nb, events):
        z = np.load(HEAD)
        W, b = z["W"], z["b"]
        src = os.environ.get("SM14_K2_SRC")
        droot = os.environ.get("SM14_DROOT")
        if not src or not droot:
            raise RuntimeError("SM14_K2_SRC and SM14_DROOT must be set")
        st = torch.load(src, map_location="cpu", weights_only=False)
        mu_src, sd_src = st["mean"].double().numpy(), st["std"].double().numpy()
        self.W32, self.b32 = W, b
        keys = [f"{i:02d}_{d}" for i, d in enumerate(domains)]
        n = nb * BS
        # e_V: K2 replay of the stored PO_LR run (same tag / stream / seed) over domains 0..index
        vtag = os.environ.get("SM14_V_TAG", tag)  # gate runs (own tag) read branch V from the stored run
        kV = K2State(W, b, mu_src, sd_src)
        for k in keys[: index + 1]:
            o = np.load(Path(runs) / vtag / stream / "PO_LR" / k / "outputs.npz")
            LV = kV.update(o["logits"])
            if k == keys[index]:
                if not np.array_equal(o["labels"][:n], labels[:n]):
                    raise RuntimeError(f"PO_LR labels differ {k}")
                self.eV = lse_np(LV)[:n]
        # e_D: DINOv2-L/14 lc cache
        dz = np.load(Path(droot) / stream / f"{keys[index]}.npz")
        if not np.array_equal(dz["labels"][:n], labels[:n]):
            raise RuntimeError(f"DINOv2 labels differ {keys[index]}")
        self.eD = lse_np(dz["logits"])[:n]
        # own K2_A state: replay this arm's stored outputs of the previous domains
        self.kA = K2State(W, b, mu_src, sd_src)
        for k in keys[:index]:
            self.kA.update(np.load(Path(runs) / tag / stream / arm / k / "outputs.npz")["logits"])
        events({"sm14": {"v_tag": vtag, "k2_src": src, "k2_src_sha256": _sha(src), "droot": droot, "head_sha256": _sha(HEAD),
                         "eV_mean": float(self.eV.mean()), "eD_mean": float(self.eD.mean()),
                         "kA_replayed_domains": index}})
        self.checked = False

    def before(self, model, x, b, alog):
        v = model.model.vit
        if not self.checked:
            if not isinstance(v.fc_norm, torch.nn.Identity) or getattr(v, "global_pool", "token") != "token":
                raise RuntimeError("SM14 assumes token pooling and Identity fc_norm")
            Wm = v.head.weight.detach().float().cpu().numpy()
            bm = v.head.bias.detach().float().cpu().numpy()
            if not (np.array_equal(Wm, self.W32) and np.array_equal(bm, self.b32)):
                raise RuntimeError("model head != head_vitb_augreg2_wb.npz")
            self.checked = True
        sl = slice(b * BS, (b + 1) * BS)
        aff = self.kA.affine()
        dev = x.device
        model._sm14_ctx = {
            "x": x, "eV": torch.as_tensor(self.eV[sl], dtype=torch.float32, device=dev),
            "eD": torch.as_tensor(self.eD[sl], dtype=torch.float32, device=dev),
            "a": None if aff is None else torch.as_tensor(aff[0], dtype=torch.float32, device=dev),
            "c": None if aff is None else torch.as_tensor(aff[1], dtype=torch.float32, device=dev)}
        alog["dacl_rho"] = ""
        alog["dacl_ok"] = ""

    def after(self, logits):
        self.kA.update(logits)


def in_loop(model, v, features_prompted, x, loss, lam, log):
    """Called inside the ML-path forward_and_adapt of a DACL arm (refine steps only)."""
    ctx = getattr(model, "_sm14_ctx", None)
    if ctx is None:
        raise RuntimeError("SM14 context missing")
    if x.shape[0] != BS or not torch.equal(x, ctx["x"]):
        raise RuntimeError("SM14: refine batch is not the full ordered batch (expected _ALL admission)")
    if ctx["a"] is None:
        log["dacl_rho"] = ""
        log["dacl_ok"] = False
        return loss
    eA = energy_k2(v.head, features_prompted[:, 0], ctx["a"], ctx["c"])
    return add_term(loss, eA, ctx, lam, log)


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

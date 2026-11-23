"""SPRDA core (PROTOCOL_SPRDA_PILOT.md, frozen). Detection adapter on the K2-calibrated CLS of the FILTERED (PO_LR) branch.
Arms: B0 (F+K2, no adapter), B1 (moment alignment on ALL), B2 (B1 + cosine preservation on FILTERED candidates),
B3 (B2 with residual-aware dimension weights), B3P (B3 with a fixed permutation of the weights; control).
Everything is label-free; labels are only passed to the evaluation code, never to this module.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS = ("B0", "B1", "B2", "B3", "B3P")
RANK, LR, LAM, EMA_W, EMA_K2 = 16, 1e-3, 1.0, 0.9, 0.9


class K2Feat:
    """K2 of d30/d31/final_tables_k2 returning FEATURES: causal EMA(0.9) per-dim batch moments -> source moments."""

    def __init__(self, mu_s, sd_s):
        self.mu_s, self.sd_s = mu_s, sd_s
        self.m = self.s = None

    def __call__(self, f):  # one batch, float64 [n, 768]
        mu, sd = f.mean(0), f.std(0) + 1e-6
        self.m = mu if self.m is None else EMA_K2 * self.m + (1 - EMA_K2) * mu
        self.s = sd if self.s is None else EMA_K2 * self.s + (1 - EMA_K2) * sd
        return (f - self.m) / self.s * self.sd_s + self.mu_s


class Adapter(nn.Module):
    def __init__(self, d=768, r=RANK, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.down = nn.Parameter(torch.randn(r, d, generator=g) / np.sqrt(d))
        self.up = nn.Parameter(torch.zeros(d, r))

    def forward(self, f0):
        return f0 + F.gelu(f0.detach() @ self.down.t()) @ self.up.t()


class SPRDA:
    def __init__(self, arm, mu_s, sd_s, W, b, seed=0):
        assert arm in ARMS
        self.arm = arm
        self.mu_s = torch.as_tensor(mu_s, dtype=torch.float32); self.sd_s = torch.as_tensor(sd_s, dtype=torch.float32)
        self.W = torch.as_tensor(W, dtype=torch.float32); self.b = torch.as_tensor(b, dtype=torch.float32)
        self.ad = Adapter(seed=seed) if arm != "B0" else None
        self.opt = torch.optim.Adam(self.ad.parameters(), lr=LR, betas=(0.9, 0.999)) if self.ad is not None else None
        self.rho = None
        self.perm = torch.randperm(768, generator=torch.Generator().manual_seed(0)) if arm == "B3P" else None
        self.steps = 0
        self.last = {}

    def weights(self, f0):
        """Residual-aware weights from the K2 output of the CURRENT batch (before the update) and the causal EMA."""
        r = (f0.mean(0) - self.mu_s).abs() / self.sd_s + (torch.log((f0.std(0) + 1e-6) / self.sd_s)).abs()
        self.rho = r if self.rho is None else EMA_W * self.rho + (1 - EMA_W) * r
        w = self.rho / self.rho.mean()
        return w[self.perm] if self.perm is not None else w

    def score(self, f0):
        with torch.no_grad():
            fd = self.ad(f0) if self.ad is not None else f0
            return torch.logsumexp(fd @ self.W.t() + self.b, 1), fd

    def loss(self, f0, cand, w):
        fd = self.ad(f0)
        sd, mu = fd.std(0), fd.mean(0)
        if self.arm in ("B3", "B3P"):
            lm = torch.sqrt((w * (sd - self.sd_s) ** 2).sum()) + torch.sqrt((w * (mu - self.mu_s) ** 2).sum())
        else:
            lm = torch.norm(sd - self.sd_s) + torch.norm(mu - self.mu_s)
        lp = torch.zeros(())
        if self.arm in ("B2", "B3", "B3P") and cand.any():
            lp = (1 - F.cosine_similarity(fd[cand], f0[cand].detach(), dim=1)).mean()
        return lm + LAM * lp, float(lm), float(lp)

    def step(self, f0_np, cand_np):
        """Score batch t with theta_{t-1} (pre), then one Adam step on batch t. Returns (pre score, post score, fd_pre)."""
        f0 = torch.as_tensor(f0_np, dtype=torch.float32); cand = torch.as_tensor(cand_np, dtype=torch.bool)
        pre, fd_pre = self.score(f0)
        if self.ad is None:
            return pre.double().numpy(), pre.double().numpy(), fd_pre.double().numpy()
        w = self.weights(f0) if self.arm in ("B3", "B3P") else None
        self.opt.zero_grad()
        L, lm, lp = self.loss(f0, cand, w)
        L.backward()
        self.last = {"loss": float(L), "l_mom": lm, "l_pres": lp,
                     "g_up": float(self.ad.up.grad.norm()), "g_down": float(self.ad.down.grad.norm())}
        self.opt.step(); self.steps += 1
        post, _ = self.score(f0)
        return pre.double().numpy(), post.double().numpy(), fd_pre.double().numpy()

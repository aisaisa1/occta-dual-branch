"""PACE: a standalone, explanatory reference implementation (online, per batch).

PACE = F + K2 + DINOv2
  F       DOCO with a Persistent optimizer: DOCO normally re-creates its AdamW at every batch (all optimizer memory is lost);
          F keeps the AdamW state (step, exp_avg, exp_avg_sq) across batches and domains and scales the refine lr by 6.5.
  K2      source-moment calibration of the ViT logits: map logits back to the 768-d feature space through the classifier
          head, re-standardise them with causal batch moments (EMA 0.9), re-colour them with the source moments, map back.
  DINOv2  a frozen DINOv2-L/14 linear classifier fused with the adapted ViT: classes by averaging log-probabilities,
          unknown score by adding the causally z-scored energies of both backbones.

PURPOSE: explanation only. This file is NOT the code that produced the paper numbers and has NOT been parity-tested.
The numbers come from (same formulas, run as separate stages on stored logits):
  F        research_integration/strong_method/run_sm8.py      (arm PO_LR: PersistentAdamW, install(), PO_LR_SCALE)
  DINOv2   research_integration/port_5080/dino_list_infer.py  (shared_trunk/prompt_dino.load_dinov2_lc_local)
  K2       research_integration/strong_method/diag/final_tables_k2.py  (class K2)
  fusion   research_integration/dual_backbone/final_system.py  (logsm, lse, RunningZ, hm)
  assembly research_integration/port_5080/tables_part2.py      (stream_seed, row "F+K2+DINOv2")
Every PACE component is causal (uses only the current and past batches), so the online form below is equivalent to the
post-hoc assembly used for the tables.

Usage sketch:
    doco = DOCO(...)                         # native DOCO from imagenet/method/doco.py, built as in octta_main.py
    dino = load_dinov2_lc_local().cuda().eval()
    pace = PACE(doco, dino, head_npz="research_integration/strong_method/diag/head_vitb_augreg2_wb.npz",
                source_stats="research_integration/port_5080/source_stats_3060.pt")
    for x_vit, x_dino in stream:             # same images, ViT transform (P1) and DINOv2 transform; batch 64
        pred, unknown_score = pace.step(x_vit, x_dino)   # higher unknown_score = more likely KNOWN (energy convention)
"""
from __future__ import annotations

import numpy as np
import torch

PO_LR_SCALE = 6.5      # refine lr multiplier (native/persistent median live step ratio, measured once; never tuned on test)
K2_MOMENTUM = 0.9      # EMA momentum of K2's batch moments
Z_MOMENTUM = 0.99      # EMA momentum of the running z-score of each energy
BATCH = 64


# ----------------------------------------------------------------------------------------------------------------------
# 1. F: persistent optimizer plugged into native DOCO (doco.py is not edited; we only replace one method on the instance)
# ----------------------------------------------------------------------------------------------------------------------
class PersistentAdamW:
    """DOCO calls _build_prompt_optimizer() at every batch and, after loading the saved prompt, the prompt is a NEW
    nn.Parameter each time. So the AdamW state cannot simply be kept in one optimizer object: we copy the state onto
    the new parameter when DOCO builds its optimizer (build) and read it back after the update (harvest)."""

    def __init__(self):
        self.state = None   # {"step", "exp_avg", "exp_avg_sq"} of the prompt parameter
        self.opt = None

    def build(self, param, lr):
        self.opt = torch.optim.AdamW([param], lr=lr)          # same constructor as DOCO._build_prompt_optimizer
        if self.state is not None:
            self.opt.state[param] = {k: v.clone().to(param.device) if torch.is_tensor(v) else v
                                     for k, v in self.state.items()}
        return self.opt

    def harvest(self):
        if self.opt is None:
            return
        (p,) = self.opt.param_groups[0]["params"]
        st = self.opt.state.get(p)
        if st:
            self.state = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in st.items()}


def make_persistent(doco) -> PersistentAdamW:
    """Turn a native DOCO instance into F. Bootstrap (no adapted prompt yet) keeps the native lr; refine steps use
    lr x PO_LR_SCALE so the step taken with the carried AdamW moments has the native step size."""
    po = PersistentAdamW()
    doco._build_prompt_optimizer = lambda: po.build(
        doco.model.prompts, doco.lr if doco.adapted_prompt_stats is None else doco.lr * PO_LR_SCALE)
    return po


# ----------------------------------------------------------------------------------------------------------------------
# 2. K2: source-moment calibration of the logits (CPU, numpy)
# ----------------------------------------------------------------------------------------------------------------------
class K2:
    """Logits L (n x 1000) of the ViT head L = f W^T + b.  f = (L - b) W^+ recovers the 768-d CLS feature (the head has
    full column rank, so W^+ W = I on the feature space). Under shift the per-dimension mean / std of f drift away from
    the source; K2 standardises f with causal batch moments (EMA) and re-colours it with the source moments, then maps
    back to logits. State is carried across batches and domains (continual), never reset inside a stream."""

    def __init__(self, W, b, mu_src, sd_src):
        self.W, self.b = W.astype(np.float64), b.astype(np.float64)
        self.Wp = np.linalg.pinv(self.W)                  # 768 x 1000
        self.mu_src, self.sd_src = mu_src.astype(np.float64), sd_src.astype(np.float64)
        self.mu = self.sd = None

    def __call__(self, L):
        f = (L.astype(np.float64) - self.b) @ self.Wp.T  # n x 768
        mu, sd = f.mean(0), f.std(0) + 1e-6               # batch moments
        self.mu = mu if self.mu is None else K2_MOMENTUM * self.mu + (1 - K2_MOMENTUM) * mu
        self.sd = sd if self.sd is None else K2_MOMENTUM * self.sd + (1 - K2_MOMENTUM) * sd
        f = (f - self.mu) / self.sd * self.sd_src + self.mu_src
        return f @ self.W.T + self.b


# ----------------------------------------------------------------------------------------------------------------------
# 3. Fusion helpers
# ----------------------------------------------------------------------------------------------------------------------
def log_softmax(L):
    L = L.astype(np.float64); L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def energy(L):
    """Negative free energy = logsumexp of the logits (higher = more likely known)."""
    L = L.astype(np.float64); m = L.max(1)
    return m + np.log(np.exp(L - m[:, None]).sum(1))


class RunningZ:
    """Causal z-score: the batch is scored with the statistics of the PAST batches (the first batch with its own),
    then the EMA is updated. Puts the ViT and DINOv2 energies on a common scale before adding them."""

    def __init__(self):
        self.m = self.v = None

    def __call__(self, s):
        if self.m is None:
            self.m, self.v = float(s.mean()), float(s.var()) + 1e-8
        z = (s - self.m) / np.sqrt(self.v)
        self.m = Z_MOMENTUM * self.m + (1 - Z_MOMENTUM) * float(s.mean())
        self.v = Z_MOMENTUM * self.v + (1 - Z_MOMENTUM) * float(s.var())
        return z


def h_score(acc, auroc):
    """Harmonic mean of known accuracy and unknown-detection AUROC (both in [0, 1])."""
    return 2 * acc * auroc / (acc + auroc) if acc + auroc > 0 else 0.0


# ----------------------------------------------------------------------------------------------------------------------
# 4. PACE: one step per incoming batch
# ----------------------------------------------------------------------------------------------------------------------
class PACE:
    def __init__(self, doco, dino, head_npz, source_stats):
        self.doco = doco                              # native DOCO (prompted ViT-B/16), adapts online
        self.po = make_persistent(doco)               # -> F
        self.dino = dino                              # frozen DINOv2-L/14 lc, never updated
        hw = np.load(head_npz)
        st = torch.load(source_stats, map_location="cpu", weights_only=False)
        self.k2 = K2(hw["W"], hw["b"], st["mean"].double().numpy(), st["std"].double().numpy())
        self.z_vit, self.z_dino = RunningZ(), RunningZ()

    def reset(self):
        """Only before the first domain of a stream (continual setting: no reset between domains)."""
        self.doco.reset()
        self.po.state = None
        self.k2.mu = self.k2.sd = None
        self.z_vit, self.z_dino = RunningZ(), RunningZ()

    @torch.no_grad()
    def _dino_logits(self, x_dino):
        return self.dino(x_dino).float().cpu().numpy()

    def step(self, x_vit, x_dino):
        # (a) F: native DOCO forward = routing + prompt update on routed-ID samples, with the persistent optimizer
        out = self.doco(x_vit)
        L_vit = (out[0] if isinstance(out, tuple) else out).detach().float().cpu().numpy()
        self.po.harvest()                             # keep the AdamW moments for the next batch

        # (b) K2 on the adapted ViT logits
        L_k2 = self.k2(L_vit)

        # (c) frozen DINOv2 on the same images
        L_dino = self._dino_logits(x_dino)

        # (d) fusion
        cls_logp = (log_softmax(L_k2) + log_softmax(L_dino)) / 2        # equal-weight log-probability average
        pred = cls_logp.argmax(1)
        unknown_score = self.z_vit(energy(L_k2)) + self.z_dino(energy(L_dino))   # high = known
        return pred, unknown_score


# Evaluation (offline, labels only here): per domain, ACC = accuracy of `pred` on known samples, AUROC = roc_auc_score(
# is_known, unknown_score), H = h_score(ACC, AUROC); averaged over domains, then over seeds.

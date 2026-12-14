"""PART 20 (PREREG_PART20.md): shared CPU engine for X0-X4, X7, X8, X13-X16. New file; posthoc.py / tables_part2.py /
final_tables_k2.py are imported, never edited.

K2X generalises posthoc.K2G: the mean and the std can come from different per-batch populations (X1 V-mu / V-sd) and can be
recomputed on sub-batches (X16). With mask_mu == mask_sd (or both None) and sub = 64 it is bitwise K2G (gate G-parity-K2/pop).
Loading: tables_part2 roots for imagenet_c / laion_c (int 3); laion_c_i1 = SM15 stage 2 roots (sm15_fcs_analyze.bench_cfg).
"""
from __future__ import annotations

import os
import zlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.port_5080 import tables_part2 as T2
from research_integration.port_5080.pace_final import posthoc as PH
from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse

E = os.environ.get
REPO = Path(__file__).resolve().parents[3]
OUTROOT = Path(E("VRDD_5080_ROOT", "")) / "PART20"
MIR = REPO / "research_integration/port_5080/PACE_FINAL"
ST = T2.ST
NEAR = ("ssb_hard", "ninco")
FAR = ("places365", "textures", "inaturalist", "sun")
CONF = {"imagenet_c": ST[1:], "laion_c": ST, "laion_c_i1": ST}
BENCH = {"imagenet_c": T2.BENCH["imagenet_c"], "laion_c": T2.BENCH["laion_c"],
         "laion_c_i1": {"p1": Path(E("VRDD_5080_ROOT", "")) / "LAION1_P1" / "P1",
                        "runs": Path(E("SM15_I1_RUNS", str(Path(E("VRDD_5080_ROOT", "")) / "work_laion1" / "DOCO_SM" / "runs"))),
                        "dino": Path(E("SM15_I1_DINO", str(Path(E("DB0_OUT", "/home/aisya/DOCO_5080_rw/DB0")) / "dinov2_l14_lc" / "laion_c_i1"))),
                        "tags": {1: "L1_main", 2: "seed2_laion1", 3: "seed3_laion1"}, "corr": T2.CORR_L}}
W, B, PINV, SD_SRC, MU_SRC = PH.W, PH.B, PH.PINV, PH.SD_SRC, PH.MU_SRC
feat, to_logit, metr, pair_transitions = PH.feat, PH.to_logit, PH.metr, PH.pair_transitions


def group(st):
    return "near" if st in NEAR else "far"


def keys(bench):
    return [f"{i:02d}_{c}" for i, c in enumerate(BENCH[bench]["corr"])]


def load(bench, st, seed, k, need=("L1", "Ld")):
    """Arrays of one domain. need: subset of L0 (A0 / DOCO+P1), L1 (PO_LR), L2 (PO_LR_ALL), Ld (DINOv2-L lc). Raises
    FileNotFoundError naming what is missing. used1 = PO_LR routing mask (DOCO admission), y = labels (-1 unknown)."""
    b = BENCH[bench]
    zf = T2.load_run(b, st, seed, "PO_LR", k)
    if zf is None:
        raise FileNotFoundError(f"{bench} {st} s{seed} {k} PO_LR")
    y = zf["labels"]
    d = {"y": y, "used1": zf["used"].astype(bool), "L1": zf["logits"]}
    if "L0" in need:
        za = T2.load_a0(b, st, seed, k)
        if za is None:
            raise FileNotFoundError(f"{bench} {st} s{seed} {k} A0")
        assert np.array_equal(za["labels"], y)
        d["L0"] = za["logits"]
    if "L2" in need:
        z2 = T2.load_run(b, st, seed, "PO_LR_ALL", k)
        if z2 is None:
            raise FileNotFoundError(f"{bench} {st} s{seed} {k} PO_LR_ALL")
        assert np.array_equal(z2["labels"], y)
        d["L2"] = z2["logits"]
    if "Ld" in need:
        fd = b["dino"] / st / f"{k}.npz"
        if not fd.is_file():
            raise FileNotFoundError(f"{bench} {st} s{seed} {k} DINO {fd}")
        zd = np.load(fd)
        assert np.array_equal(zd["labels"], y)
        d["Ld"] = zd["logits"]
    return d


class K2X:
    """posthoc.K2G with separate populations for mu and sd and an optional sub-batch size for the moments.
    __call__(f, mask_mu=None, mask_sd=None): masks are lists with one bool array per sub-batch (len sub). A population with
    < 2 samples leaves that EMA unchanged (first sub-batch: whole sub-batch), counted in fallback_mu / fallback_sd."""

    def __init__(self, rho=0.9, eps=1e-6, mode="affine", sub=64, mu_src=None, sd_src=None):
        self.rho, self.eps, self.mode, self.sub = rho, eps, mode, sub
        self.mu_src = MU_SRC if mu_src is None else mu_src
        self.sd_src = SD_SRC if sd_src is None else sd_src
        self.mu = self.sd = None
        self.fallback_mu = self.fallback_sd = 0
        self.n_mu, self.n_sd = [], []

    def _ema(self, old, new):
        if old is None or self.rho == 0:
            return new
        wn = round(1 - self.rho, 12)
        return self.rho * old + wn * new

    def __call__(self, f, mask_mu=None, mask_sd=None):
        out = np.empty_like(f)
        for j, i in enumerate(range(0, len(f), self.sub)):
            x = f[i:i + self.sub]
            smu = x if mask_mu is None else x[mask_mu[j]]
            ssd = x if mask_sd is None else x[mask_sd[j]]
            if len(smu) < 2:
                self.fallback_mu += 1
                if self.mu is None:
                    smu = x
            if len(ssd) < 2:
                self.fallback_sd += 1
                if self.sd is None:
                    ssd = x
            if len(smu) >= 2:
                self.mu = self._ema(self.mu, smu.mean(0))
            if len(ssd) >= 2:
                self.sd = self._ema(self.sd, ssd.std(0) + self.eps)
            self.n_mu.append(len(smu)); self.n_sd.append(len(ssd))
            if self.mode == "affine":
                c = (x - self.mu) / self.sd * self.sd_src + self.mu_src
            elif self.mode == "mean":
                c = x - self.mu + self.mu_src
            elif self.mode == "std":
                c = (x - self.mu) / self.sd * self.sd_src + self.mu
            elif self.mode == "center":  # X15 S-BC: batch-EMA centring only, no source statistics, no scale
                c = x - self.mu
            else:
                raise ValueError(self.mode)
            out[i:i + self.sub] = c
        return out


class Fuse:
    """tables_part2 PACE fusion: class = mean log-softmax, score = RunningZ(lse ViT) + RunningZ(lse DINO), own state."""

    def __init__(self):
        self.zv, self.zd = RunningZ(), RunningZ()

    def __call__(self, Lv, Ld):
        return (logsm(Lv) + logsm(Ld)) / 2, self.zv(lse(Lv)) + self.zd(lse(Ld))


def met(cls, det, y):
    kn = y >= 0
    acc = 100 * float((cls.argmax(1)[kn] == y[kn]).mean())
    u = 100 * float(roc_auc_score(kn, det))
    return {"acc": acc, "auroc": u, "h": 100 * hm(acc / 100, u / 100)}


def unit_rng(bench, st, seed, tag):
    return np.random.default_rng(0 + zlib.crc32(f"{bench}|{st}|{seed}|{tag}".encode()))


# ---------------------------------------------------------------- statistics (analysis.boot conventions)
def boot(units, B=10000, seed=0):
    """units: {cluster(stream): [delta per unit]} -> mean, CI95, p two-sided (analysis.boot, identical code)."""
    S = list(units)
    arr = [np.asarray(units[s], float) for s in S]
    mean = float(np.mean(np.concatenate(arr)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(S), (B, len(S)))
    stat = np.array([np.mean(np.concatenate([arr[i] for i in row])) for row in idx])
    lo, hi = np.percentile(stat, [2.5, 97.5])
    p = max(2 * min((stat <= 0).mean(), (stat >= 0).mean()), 1 / B)
    n = int(sum(len(a) for a in arr))
    wins = int(sum((a > 0).sum() for a in arr))
    return {"mean": mean, "ci_lo": float(lo), "ci_hi": float(hi), "p": float(min(p, 1.0)), "wins": wins, "n_units": n,
            "n_clusters": len(S)}


def boot_strat(g1, g2, B=10000, seed=0):
    """mean(g1) - mean(g2), streams resampled within each group separately (PREREG C.3)."""
    a1 = [np.asarray(v, float) for v in g1.values()]; a2 = [np.asarray(v, float) for v in g2.values()]
    m = float(np.mean(np.concatenate(a1)) - np.mean(np.concatenate(a2)))
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, len(a1), (B, len(a1))); i2 = rng.integers(0, len(a2), (B, len(a2)))
    stat = np.array([np.mean(np.concatenate([a1[i] for i in r1])) - np.mean(np.concatenate([a2[i] for i in r2]))
                     for r1, r2 in zip(i1, i2)])
    lo, hi = np.percentile(stat, [2.5, 97.5])
    p = max(2 * min((stat <= 0).mean(), (stat >= 0).mean()), 1 / B)
    return {"mean": m, "ci_lo": float(lo), "ci_hi": float(hi), "p": float(min(p, 1.0))}


def holm(pvals, alpha=0.05):
    """{name: p} -> {name: (p_adj, reject)} Holm step-down."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    stop = False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(run, (m - i) * p)); run = adj
        rej = (not stop) and p <= alpha / (m - i)
        stop = stop or not rej
        out[k] = (adj, rej)
    return out


def fmt(r, d=2):
    return f"{r['mean']:+.{d}f} [{r['ci_lo']:+.{d}f}, {r['ci_hi']:+.{d}f}]"


def wcsv(p, rows):
    import csv
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    keys_ = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys_, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def git_head():
    import subprocess
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()

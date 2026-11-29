"""PACE design ablations A1 (population separation for K2) and A3 (unknown composition). PILOT_PACE_ABL.md (frozen).
CPU only, RTX 3060 stored logits, IN-C dev, seeds 1-3. A2 (optimizer x lr) is GPU and not in this file.
  python -B -m research_integration.strong_method.diag.pilot_pace_abl > research_integration/strong_method/logs/pilot_pace_abl.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK

REPO = Path(__file__).resolve().parents[3]
RUNS = Path("E:/DOCO_SM/runs")
DINO = Path("E:/DOCO_DB_3060/dinov2_l14_lc/imagenet_c")
OUTJ = REPO / "research_integration/strong_method/logs/pilot_pace_abl.json"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
KEYS = [f"{i:02d}_{c}" for i, c in enumerate(CORR)]
TAGS = {1: "main", 2: "seed2", 3: "seed3"}
W, B, PINV, MU_SRC, SD_SRC = FK.W, FK.B, FK.PINV, FK.MU_SRC, FK.SD_SRC
NR = 5
A1_ARMS = ["none", "K-all", "K-rk", "K-ru"] + [f"K-rand{j}" for j in range(NR)] + ["K-orc"]
A3_R = [0.10, 0.25, 0.50, 0.75, 0.90]
A3_ARMS = ["none", "K-all", "K-rk"]


class K2M:
    """final_tables_k2.K2 with the batch moments taken from a subset (mask) of the batch; applied to all samples."""

    def __init__(self):
        self.mu = self.sd = None
        self.emu, self.esd = [], []

    def __call__(self, f, masks, kn):
        out = np.empty_like(f)
        for bi, i in enumerate(range(0, len(f), 64)):
            x = f[i:i + 64]; m = masks[bi]
            if m.sum() >= 2:
                mu, sd = x[m].mean(0), x[m].std(0) + 1e-6
                self.mu = mu if self.mu is None else 0.9 * self.mu + 0.1 * mu
                self.sd = sd if self.sd is None else 0.9 * self.sd + 0.1 * sd
            if self.mu is None:
                out[i:i + 64] = x
                continue
            out[i:i + 64] = (x - self.mu) / self.sd * SD_SRC + MU_SRC
            k = kn[i:i + 64]
            if k.sum() >= 2:
                self.emu.append(float(np.mean(np.abs(self.mu - x[k].mean(0)) / SD_SRC)))
                self.esd.append(float(np.mean(np.abs(np.log(self.sd / (x[k].std(0) + 1e-6))))))
        return out @ W.T + B


def batch_masks(n, used, kn, arm, rng):
    nb = (n + 63) // 64
    sl = [slice(i * 64, min(n, i * 64 + 64)) for i in range(nb)]
    if arm == "K-all":
        return [np.ones(s.stop - s.start, bool) for s in sl]
    if arm == "K-rk":
        return [used[s].copy() for s in sl]
    if arm == "K-ru":
        return [~used[s] for s in sl]
    if arm == "K-orc":
        return [kn[s].copy() for s in sl]
    out = []                                    # K-rand: same size as routed-known in that batch
    for s in sl:
        m = np.zeros(s.stop - s.start, bool); m[rng.choice(len(m), int(used[s].sum()), replace=False)] = True
        out.append(m)
    return out


def metrics(cls, sc, y):
    kn = y >= 0
    acc = float((cls.argmax(1)[kn] == y[kn]).mean()); auc = float(roc_auc_score(kn, sc))
    t2 = np.sort(cls[kn], 1)[:, -2:]; marg = float((t2[:, 1] - t2[:, 0]).mean())
    a, b = sc[kn], sc[~kn]; dp = float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var())))
    return [100 * acc, 100 * auc, 100 * hm(acc, auc), marg, dp]


def load(st, sd, k):
    z = np.load(RUNS / TAGS[sd] / st / "PO_LR" / k / "outputs.npz")
    dz = np.load(DINO / st / f"{k}.npz")
    if "labels" in dz.files:
        assert np.array_equal(dz["labels"], z["labels"]), (st, sd, k)
    return z["logits"], z["used"].astype(bool), z["labels"], dz["logits"]


def sub_index(y, r, rng):
    ik, iu = np.flatnonzero(y >= 0), np.flatnonzero(y < 0)
    if r < 0.5:
        iu = np.sort(rng.choice(iu, int(round(len(ik) * r / (1 - r))), replace=False))
    elif r > 0.5:
        ik = np.sort(rng.choice(ik, int(round(len(iu) * (1 - r) / r)), replace=False))
    return np.sort(np.concatenate([ik, iu]))


def run():
    res = {}   # (study, r, cfg, arm) -> {(st,k): [rows over seeds]}
    mom = {}   # (study, r, arm) -> [e_mu], [e_sd]
    parity_checked = False
    for st in ST:
        for sd in (1, 2, 3):
            for r in A3_R:
                study = "A1" if r == 0.50 else "A3"
                arms = A1_ARMS if r == 0.50 else A3_ARMS
                k2 = {a: K2M() for a in arms if a != "none"}
                zz = {a: (RunningZ(), RunningZ()) for a in arms}
                fk = FK.K2() if not parity_checked else None
                rng_r = np.random.default_rng(0)
                for k in KEYS:
                    L, used, y, Ld = load(st, sd, k)
                    if r != 0.50:
                        ix = sub_index(y, r, rng_r); L, used, y, Ld = L[ix], used[ix], y[ix], Ld[ix]
                    kn = y >= 0
                    f = (L.astype(np.float64) - B) @ PINV.T
                    lpd, ed = logsm(Ld), lse(Ld)
                    for a in arms:
                        if a == "none":
                            Lc = L.astype(np.float64)
                        else:
                            j = int(a[-1]) if a.startswith("K-rand") else 0
                            rng = np.random.default_rng([j, ST.index(st), sd, KEYS.index(k), int(100 * r)])
                            Lc = k2[a](f, batch_masks(len(y), used, kn, a, rng), kn)
                            if a == "K-all" and fk is not None:
                                assert np.abs(Lc - fk(L)).max() < 1e-6, "K-all != final_tables_k2.K2"
                        lc = logsm(Lc); ec = lse(Lc)
                        rows = {"FK": metrics(lc, ec, y),
                                "PACE": metrics((lc + lpd) / 2, zz[a][0](ec) + zz[a][1](ed), y)}
                        for cfg, m in rows.items():
                            res.setdefault((study, r, cfg, a), {}).setdefault((st, k), []).append(m)
                if fk is not None:
                    parity_checked = True
                for a, o in k2.items():
                    e = mom.setdefault((study, r, a), ([], [])); e[0].extend(o.emu); e[1].extend(o.esd)
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    return res, mom


def units(d):
    return np.array([np.mean(v, 0) for _, v in sorted(d.items())])


def contrast(x, z):
    d = x[:, 2] - z[:, 2]
    p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
    return d, f"{(x[:, 0] - z[:, 0]).mean():+.2f} | {(x[:, 1] - z[:, 1]).mean():+.2f} | {d.mean():+.2f} | " \
              f"{int((d > 0).sum())}/{len(d)} | {p:.1e}"


def report(res, mom):
    P = print; J = {}
    P("# PACE design ablations A1 + A3 (PILOT_PACE_ABL.md), RTX 3060 IN-C sev 5, seeds 1-3\n")
    P("Unit = (stream, domain), seed mean, 90 units. F = PO_LR. K-rand = mean over 5 draws.\n")
    P("## A1. Population for the K2 moments (stored ratio 0.50)\n")
    for cfg in ("PACE", "FK"):
        P(f"### {cfg} ({'F+K2+DINOv2' if cfg == 'PACE' else 'F+K2, no DINOv2'})\n")
        P("| Arm | ACC | AUROC | H | known margin | d' | e_mu | e_sd |"); P("|---|---|---|---|---|---|---|---|")
        U = {a: units(res[("A1", 0.5, cfg, a)]) for a in A1_ARMS}
        U["K-rand"] = np.mean([U[f"K-rand{j}"] for j in range(NR)], 0)
        for a in ["none", "K-all", "K-rk", "K-ru", "K-rand", "K-orc"]:
            if a == "none":
                em = es = "--"
            else:
                ks = [f"K-rand{j}" for j in range(NR)] if a == "K-rand" else [a]
                em = f"{np.mean([np.mean(mom[('A1', 0.5, q)][0]) for q in ks]):.3f}"
                es = f"{np.mean([np.mean(mom[('A1', 0.5, q)][1]) for q in ks]):.3f}"
            u = U[a]; m = u.mean(0)
            P(f"| {a}{' (ORACLE)' if a == 'K-orc' else ''} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.3f} | "
              f"{m[4]:.3f} | {em} | {es} |")
            J[f"A1/{cfg}/{a}"] = m.tolist()
        P("\n| Contrast | dACC | dAUROC | dH | wins | Wilcoxon p |"); P("|---|---|---|---|---|---|")
        for x, z in (("K-rk", "K-all"), ("K-rk", "K-rand"), ("K-all", "K-rand"), ("K-ru", "K-all"),
                     ("K-all", "none"), ("K-orc", "K-all")):
            d, s = contrast(U[x], U[z]); P(f"| {x} - {z} | {s} |")
            if cfg == "PACE":
                J[f"A1/d/{x}-{z}"] = d.tolist()
        P("")
    d1 = np.array(J["A1/d/K-rk-K-all"]); d2 = np.array(J["A1/d/K-rk-K-rand"])
    if d1.mean() >= 0.5 and (d1 > 0).sum() >= 60 and d2.mean() >= 0.5 and (d2 > 0).sum() >= 60:
        v1 = "SUPPORTED (separation needed)"
    elif d1.mean() <= 0 and (d1 > 0).sum() <= 45:
        v1 = "REFUTED (global K2 suffices)"
    else:
        v1 = "INCONCLUSIVE"
    P(f"**A1 verdict (PACE): {v1}.** K-rk - K-all {d1.mean():+.2f} ({int((d1 > 0).sum())}/90), "
      f"K-rk - K-rand {d2.mean():+.2f} ({int((d2 > 0).sum())}/90).\n")

    P("## A3. Unknown composition (F trajectory fixed at r = 0.50; K2 and fusion re-run on the subsampled stream)\n")
    fails = []
    for cfg in ("PACE", "FK"):
        P(f"### {cfg}\n")
        P("| r (unknown) | arm | ACC | AUROC | H | known margin | d' | e_mu | e_sd |")
        P("|---|---|---|---|---|---|---|---|---|")
        for r in A3_R:
            study = "A1" if r == 0.5 else "A3"
            for a in A3_ARMS:
                m = units(res[(study, r, cfg, a)]).mean(0)
                em = es = "--"
                if a != "none":
                    em = f"{np.mean(mom[(study, r, a)][0]):.3f}"; es = f"{np.mean(mom[(study, r, a)][1]):.3f}"
                P(f"| {r:.2f} | {a} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.3f} | {m[4]:.3f} | {em} | {es} |")
                J[f"A3/{cfg}/{r}/{a}"] = m.tolist()
        P("\n| r | K-all - none dH | wins | K-rk - K-all dH | wins |"); P("|---|---|---|---|---|")
        for r in A3_R:
            study = "A1" if r == 0.5 else "A3"
            u = {a: units(res[(study, r, cfg, a)]) for a in A3_ARMS}
            g = u["K-all"][:, 2] - u["none"][:, 2]; h = u["K-rk"][:, 2] - u["K-all"][:, 2]
            P(f"| {r:.2f} | {g.mean():+.2f} | {int((g > 0).sum())}/90 | {h.mean():+.2f} | {int((h > 0).sum())}/90 |")
            if cfg == "PACE" and not (g.mean() >= 0 and (g > 0).sum() >= 45):
                fails.append(r)
        P("")
    v3 = "composition-robust" if not fails else f"composition-sensitive at r = {fails}"
    P(f"**A3 verdict (PACE): K2 is {v3}.**\n")
    J["verdict"] = {"A1": v1, "A3": v3}
    with open(OUTJ, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(J, indent=1))


if __name__ == "__main__":
    report(*run())

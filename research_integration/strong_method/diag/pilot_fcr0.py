"""FCR stage 0b (PILOT_FCR0.md, frozen): full-covariance recolouring of the TRIADE class feature. CPU, 3060 logits, seed 1.
  python -B -m research_integration.strong_method.diag.pilot_fcr0 > research_integration/strong_method/logs/pilot_fcr0.md
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK
from research_integration.strong_method.diag.pilot_ck2_id import CACHE, DINO, KEYS, REPO, RUNS, ST

W, B, PINV = FK.W, FK.B, FK.PINV
feat = lambda L: (L.astype(np.float64) - B) @ PINV.T  # noqa: E731
logit = lambda f: f @ W.T + B                          # noqa: E731
D_ = W.shape[1]


def sym_pow(C, p, ridge=True):
    if ridge:
        C = C + 1e-6 * np.trace(C) / len(C) * np.eye(len(C))
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 1e-12, None) ** p) @ V.T


class EMAFC:
    def __init__(self, Ct_half, mu_t):
        self.Ct_half, self.mu_t, self.m, self.C = Ct_half, mu_t, None, None

    def __call__(self, f):
        out = np.empty_like(f)
        for i in range(0, len(f), 64):
            x = f[i:i + 64]
            mu = x.mean(0); xc = x - mu; Cb = xc.T @ xc / len(x)
            self.m = mu if self.m is None else 0.9 * self.m + 0.1 * mu
            self.C = Cb if self.C is None else 0.9 * self.C + 0.1 * Cb
            Cs = 0.9 * self.C + 0.1 * np.diag(np.diag(self.C))
            A = self.Ct_half @ sym_pow(Cs, -0.5)
            out[i:i + 64] = (x - self.m) @ A.T + self.mu_t
        return out


def main():
    cz = np.load(CACHE)
    Fclean = feat(cz["logits"])
    mu_t, C_t = Fclean.mean(0), np.cov(Fclean, rowvar=False)
    Ct_half = sym_pow(C_t, 0.5, ridge=False)

    def whole(f, pop):
        m, C = f[pop].mean(0), np.cov(f[pop], rowvar=False)
        return (f - m) @ (Ct_half @ sym_pow(C, -0.5)).T + mu_t

    ARMS = ["base", "O-FULL", "MIX-FULL", "MIX-EMA", "MIX-EMA-VA"]
    res = {a: [] for a in ARMS}
    for st in ST:
        kL, kA = FK.K2(), FK.K2()
        eV, eA = EMAFC(Ct_half, mu_t), EMAFC(Ct_half, mu_t)
        Z = {a: (RunningZ(), RunningZ()) for a in ARMS}
        for k in KEYS:
            r = lambda arm: np.load(RUNS / "main" / st / arm / k / "outputs.npz")  # noqa: E731
            zL, zA = r("PO_LR"), r("PO_LR_ALL")
            y = zL["labels"]; assert np.array_equal(zA["labels"], y)
            kn = y >= 0
            Ld = np.load(DINO / st / f"{k}.npz")["logits"]
            lpd, ed = logsm(Ld), lse(Ld)
            fV, fA = feat(kL(zL["logits"])), feat(kA(zA["logits"]))
            allp = np.ones(len(y), bool)
            fV_ema, fA_ema = eV(fV), eA(fA)
            cand = {"base": (fV, fA), "O-FULL": (whole(fV, kn), fA), "MIX-FULL": (whole(fV, allp), fA),
                    "MIX-EMA": (fV_ema, fA), "MIX-EMA-VA": (fV_ema, fA_ema)}
            for a in ARMS:
                v, al = cand[a]
                acc = float((((logsm(logit(v)) + lpd) / 2).argmax(1)[kn] == y[kn]).mean())
                auc = float(roc_auc_score(kn, Z[a][0](lse(logit(al))) + Z[a][1](ed)))
                res[a].append((100 * acc, 100 * auc, 100 * hm(acc, auc)))
            print(f"{st} {k} done", file=sys.stderr, flush=True)

    P = print
    U = {a: np.array(v) for a, v in res.items()}
    P("# FCR stage 0b (PILOT_FCR0.md), RTX 3060 IN-C stored logits, seed 1, r 0.50 (identification only)\n")
    P("| Arm | ACC | AUROC | H | dACC | dAUROC | dH | wins (ACC) | Wilcoxon p (ACC) |")
    P("|---|---|---|---|---|---|---|---|---|")
    out = {}
    for a in ARMS:
        u = U[a]; d = u - U["base"]
        p = wilcoxon(d[:, 0])[1] if np.any(d[:, 0] != 0) else 1.0
        P(f"| {a} | {u[:, 0].mean():.2f} | {u[:, 1].mean():.2f} | {u[:, 2].mean():.2f} | {d[:, 0].mean():+.2f} | "
          f"{d[:, 1].mean():+.2f} | {d[:, 2].mean():+.2f} | {int((d[:, 0] > 0).sum())}/90 | {p:.1e} |")
        out[a] = {"acc": float(u[:, 0].mean()), "auc": float(u[:, 1].mean()), "h": float(u[:, 2].mean()),
                  "dacc": float(d[:, 0].mean()), "dauc": float(d[:, 1].mean()), "dh": float(d[:, 2].mean()),
                  "wins": int((d[:, 0] > 0).sum())}
    P("\n### Per stream (MIX-EMA - base, dACC / dH)\n")
    for i, st in enumerate(ST):
        d = U["MIX-EMA"][i * 15:(i + 1) * 15] - U["base"][i * 15:(i + 1) * 15]
        P(f"- {st}: {d[:, 0].mean():+.2f} / {d[:, 2].mean():+.2f}")
    m = out["MIX-EMA"]
    ok_a = m["dacc"] >= 0.40 and m["wins"] >= 60
    ok_b = m["dh"] >= 0.25
    out["verdict"] = "GO" if ok_a and ok_b else "NO-GO"
    P(f"\n## Verdict\n- (a) MIX-EMA dACC {m['dacc']:+.2f} ({m['wins']}/90): {'pass' if ok_a else 'fail'} (>= +0.40, >= 60/90)")
    P(f"- (b) MIX-EMA dH {m['dh']:+.2f}: {'pass' if ok_b else 'fail'} (>= +0.25)\n\n**{out['verdict']}**")
    (REPO / "research_integration/strong_method/logs/pilot_fcr0.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

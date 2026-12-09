"""FCR stage 0c (PILOT_FCR0C.md, frozen): recolour the detection branch K2(A) with a source-train target. CPU, 3060, seed 1.
  python -B -m research_integration.strong_method.diag.pilot_fcr0c > research_integration/strong_method/logs/pilot_fcr0c.md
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
from research_integration.strong_method.diag.pilot_fcr0 import EMAFC, feat, logit, sym_pow

TRAIN = "E:/DOCO_SM/se/feats_train.npz"
LOG = REPO / "research_integration/strong_method/logs"
ARMS = ["base", "A-TRAIN", "A-DIAG-TRAIN", "A-VALCLEAN"]


class EMADiag(EMAFC):
    """Same EMA state as EMAFC; per-dimension map only."""

    def __init__(self, sd_t, mu_t):
        super().__init__(None, mu_t)
        self.sd_t = sd_t

    def __call__(self, f):
        out = np.empty_like(f)
        for i in range(0, len(f), 64):
            x = f[i:i + 64]
            mu = x.mean(0); xc = x - mu; Cb = xc.T @ xc / len(x)
            self.m = mu if self.m is None else 0.9 * self.m + 0.1 * mu
            self.C = Cb if self.C is None else 0.9 * self.C + 0.1 * Cb
            Cs_diag = np.diag(self.C)            # 0.9 C + 0.1 diag(C) has the same diagonal as C
            out[i:i + 64] = (x - self.m) * (self.sd_t / np.sqrt(np.clip(Cs_diag, 1e-12, None))) + self.mu_t
        return out


def main():
    Xtr = np.load(TRAIN)["X"][:, -1].astype(np.float64)
    mu_tr, C_tr = Xtr.mean(0), np.cov(Xtr, rowvar=False)
    cz = np.load(CACHE)
    Fc = feat(cz["logits"])
    mu_vc, C_vc = Fc.mean(0), np.cov(Fc, rowvar=False)
    H_tr, H_vc = sym_pow(C_tr, 0.5, ridge=False), sym_pow(C_vc, 0.5, ridge=False)
    print(f"train target: n {len(Xtr)}, mean norm {np.linalg.norm(mu_tr):.2f}, tr C {np.trace(C_tr):.1f}; "
          f"val-clean: n {len(Fc)}, mean norm {np.linalg.norm(mu_vc):.2f}, tr C {np.trace(C_vc):.1f}", file=sys.stderr)
    res = {a: [] for a in ARMS}
    for st in ST:
        kL, kA = FK.K2(), FK.K2()
        maps = {"A-TRAIN": EMAFC(H_tr, mu_tr), "A-DIAG-TRAIN": EMADiag(np.sqrt(np.diag(C_tr)), mu_tr),
                "A-VALCLEAN": EMAFC(H_vc, mu_vc)}
        Z = {a: (RunningZ(), RunningZ()) for a in ARMS}
        for k in KEYS:
            r = lambda arm: np.load(RUNS / "main" / st / arm / k / "outputs.npz")  # noqa: E731
            zL, zA = r("PO_LR"), r("PO_LR_ALL")
            y = zL["labels"]; assert np.array_equal(zA["labels"], y)
            kn = y >= 0
            Ld = np.load(DINO / st / f"{k}.npz")["logits"]
            ed = lse(Ld)
            acc = float((((logsm(kL(zL["logits"])) + logsm(Ld)) / 2).argmax(1)[kn] == y[kn]).mean())
            fA = feat(kA(zA["logits"]))
            for a in ARMS:
                g = fA if a == "base" else maps[a](fA)
                auc = float(roc_auc_score(kn, Z[a][0](lse(logit(g))) + Z[a][1](ed)))
                res[a].append((st, k, 100 * acc, 100 * auc, 100 * hm(acc, auc)))
            print(f"{st} {k} done", file=sys.stderr, flush=True)
    json.dump(res, open(LOG / "pilot_fcr0c.json", "w"))
    report(res)


def report(res):
    P = print
    U = {a: np.array([r[2:] for r in v]) for a, v in res.items()}
    P("# FCR stage 0c (PILOT_FCR0C.md), RTX 3060 IN-C stored logits, seed 1, r 0.50 (identification only)\n")
    P("| Arm | ACC | AUROC | H | dAUROC | dH | AUROC wins | Wilcoxon p (AUROC) |"); P("|---|---|---|---|---|---|---|---|")
    out = {}
    for a in ARMS:
        u = U[a]; d = u - U["base"]
        p = wilcoxon(d[:, 1])[1] if np.any(d[:, 1] != 0) else 1.0
        P(f"| {a} | {u[:, 0].mean():.2f} | {u[:, 1].mean():.2f} | {u[:, 2].mean():.2f} | {d[:, 1].mean():+.2f} | "
          f"{d[:, 2].mean():+.2f} | {int((d[:, 1] > 0).sum())}/90 | {p:.1e} |")
        out[a] = dict(dauc=float(d[:, 1].mean()), dh=float(d[:, 2].mean()), wins=int((d[:, 1] > 0).sum()))
    P("\n### Per stream dAUROC vs base (A-TRAIN / A-DIAG-TRAIN / A-VALCLEAN)\n")
    for i, st in enumerate(ST):
        s = slice(i * 15, (i + 1) * 15)
        P(f"- {st}: " + " / ".join(f"{(U[a][s, 1] - U['base'][s, 1]).mean():+.2f}" for a in ARMS[1:]))
    gap = out["A-TRAIN"]["dauc"] - out["A-DIAG-TRAIN"]["dauc"]
    a_ok = out["A-TRAIN"]["dauc"] >= 1.00 and out["A-TRAIN"]["wins"] >= 60
    b_ok = out["A-TRAIN"]["dh"] >= 0.50
    c_ok = gap >= 0.50
    v = "GO" if a_ok and b_ok and c_ok else "NO-GO"
    P(f"\n## Verdict\n- (a) A-TRAIN dAUROC {out['A-TRAIN']['dauc']:+.2f} ({out['A-TRAIN']['wins']}/90): "
      f"{'pass' if a_ok else 'fail'} (>= +1.00, >= 60/90)")
    P(f"- (b) A-TRAIN dH {out['A-TRAIN']['dh']:+.2f}: {'pass' if b_ok else 'fail'} (>= +0.50)")
    P(f"- (c) A-TRAIN - A-DIAG-TRAIN dAUROC {gap:+.2f}: {'pass' if c_ok else 'fail'} (>= +0.50)\n\n**{v}**")


if __name__ == "__main__":
    main()

"""DB1-E3 analysis (CPU), gates of PROTOCOL_DB1_E3.md. Labels only for evaluation.

For each E3 arm (PO_LR_XD05, PO_LR_XD10) and dev stream: student ACC alone, ACC of LOGP(student, candidate), AUROC of the
D1 detector ZRUN(PO_LR_ALL energy, candidate energy) (unchanged by E3), H per domain; references PO_LR (VRDD + cand) and
DOCO + cand with the same rules.
  python -B -m research_integration.dual_backbone.db1_e3_analyze --streams places365 ssb_hard
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.db1_e1_fusion import CORR, OUT, P1, RUNS, RunningZ, h, logsm, lse

CAND = "dinov2_l14_lc"
ARMS = ["PO_LR_XD05", "PO_LR_XD10"]


def stream_rows(st, arms):
    za, zb, zda, zdb = RunningZ(), RunningZ(), RunningZ(), RunningZ()
    rows = []
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        zc = np.load(OUT / CAND / st / f"{k}.npz")
        Lc, y = zc["logits"], zc["labels"]
        kn = y >= 0
        lpc = logsm(Lc)
        z1 = np.load(P1 / st / "domains" / k / "samples.npz")
        Ldet = np.load(RUNS / st / "PO_LR_ALL" / k / "outputs.npz")["logits"]
        auc_v = float(roc_auc_score(kn, za(lse(Ldet)) + zb(lse(Lc))))
        auc_d = float(roc_auc_score(kn, zda(lse(z1["logits"])) + zdb(lse(Lc))))
        r = {"domain": k, "auc_VRDD_D1": auc_v, "auc_DOCO_D1": auc_d}
        srcs = {"DOCO": z1["logits"], "PO_LR": np.load(RUNS / st / "PO_LR" / k / "outputs.npz")["logits"]}
        for a in arms:
            f = RUNS / st / a / k / "outputs.npz"
            if f.is_file():
                o = np.load(f)
                if not np.array_equal(o["labels"], y):
                    raise RuntimeError(f"label order {st} {a} {k}")
                srcs[a] = o["logits"]
        for name, L in srcs.items():
            lp = logsm(L)
            a_alone = float((lp.argmax(1)[kn] == y[kn]).mean())
            a_fused = float((((lp + lpc) / 2).argmax(1)[kn] == y[kn]).mean())
            u = auc_d if name == "DOCO" else auc_v
            r[f"acc_{name}"], r[f"accF_{name}"], r[f"H_{name}"] = a_alone, a_fused, h(a_fused, u)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    res = {st: stream_rows(st, ARMS) for st in a.streams}
    names = ["DOCO", "PO_LR"] + ARMS
    dev = {}
    print(f"E3 (dev): alone ACC | fused ACC (LOGP with {CAND}) | H (fused ACC, D1 ZRUN AUROC); mean of 15 domains")
    for st, rows in res.items():
        for n in names:
            if f"acc_{n}" not in rows[0] or any(f"acc_{n}" not in r for r in rows):
                continue
            m = [100 * np.mean([r[f"{p}_{n}"] for r in rows]) for p in ("acc", "accF", "H")]
            dev.setdefault(n, []).append(m)
            print(f"  {st:10s} {n:12s} {m[0]:7.2f} | {m[1]:7.2f} | {m[2]:7.2f}")
    print("  DEV (mean of streams):")
    for n, ms in dev.items():
        if len(ms) == len(res):
            m = np.mean(ms, 0)
            print(f"  {'DEV':10s} {n:12s} {m[0]:7.2f} | {m[1]:7.2f} | {m[2]:7.2f}")
    if "DOCO" in dev and len(dev["DOCO"]) == len(res):
        d0, p0 = np.mean(dev["DOCO"], 0), np.mean(dev["PO_LR"], 0)
        for n in ARMS:
            if n in dev and len(dev[n]) == len(res):
                m = np.mean(dev[n], 0)
                collapse = [r["domain"] for st in res for r in res[st] if 100 * (r[f"acc_{n}"] - r["acc_PO_LR"]) < -5]
                print(f"  GATES {n}: primary fusedACC {m[1] - d0[1]:+.2f} (>= +1.0) and H {m[2] - d0[2]:+.2f} (>= +1.0) vs DOCO+cand;"
                      f" secondary alone ACC vs PO_LR {m[0] - p0[0]:+.2f} (>= +1.0); collapse domains {collapse}")
    (OUT / "DB1_E3_RESULTS.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

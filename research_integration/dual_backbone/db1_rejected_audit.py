"""DB1 audit R (CPU, information only): where the classification errors sit, split by native routing.

For DOCO (P1 native_routing_mask), PO_LR and the E3 arms (outputs 'used' = natively admitted samples), on dev known samples:
  share of knowns rejected; ACC on admitted vs rejected knowns for the branch alone, the frozen candidate alone, LOGP fusion,
  and oracle(either correct); E3 minus PO_LR on admitted vs rejected (does E3 transfer to the rejected population?);
  potential extra-supervision pool among REJECTED samples: fused detector z > 0 and both branches agree on top-1 ->
  coverage of rejected knowns, unknown contamination, pseudo-label accuracy. Labels only for evaluation.
  CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_rejected_audit --streams places365 ssb_hard
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from research_integration.dual_backbone.db1_e1_fusion import CORR, OUT, P1, RUNS, RunningZ, logsm, lse

CAND = "dinov2_l14_lc"
ARMS = ["DOCO", "PO_LR", "PO_LR_XD05", "PO_LR_XD10"]


def pct(m, a):
    return 100 * float(m[a].mean()) if a.any() else float("nan")


def stream(st):
    zv, zc, zd, zdc = RunningZ(), RunningZ(), RunningZ(), RunningZ()
    acc = {a: [] for a in ARMS}
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        zc_ = np.load(OUT / CAND / st / f"{k}.npz")
        Lc, y = zc_["logits"], zc_["labels"]
        kn = y >= 0
        lpc = logsm(Lc)
        okc = lpc.argmax(1) == y
        z1 = np.load(P1 / st / "domains" / k / "samples.npz")
        Ldet = np.load(RUNS / st / "PO_LR_ALL" / k / "outputs.npz")["logits"]
        ec = lse(Lc)
        zf_v = zv(lse(Ldet)) + zc(ec)
        zf_d = zd(lse(z1["logits"])) + zdc(ec)
        ref = None
        for a in ARMS:
            if a == "DOCO":
                L, used, zf = z1["logits"], z1["native_routing_mask"].astype(bool), zf_d
            else:
                f = RUNS / st / a / k / "outputs.npz"
                if not f.is_file():
                    continue
                o = np.load(f)
                if not np.array_equal(o["labels"], y):
                    raise RuntimeError(f"label order {st} {a} {k}")
                L, used, zf = o["logits"], o["used"].astype(bool), zf_v
            lp = logsm(L)
            pb = lp.argmax(1)
            okb = pb == y
            okf = ((lp + lpc) / 2).argmax(1) == y
            adm, rej = kn & used, kn & ~used
            if a == "PO_LR":
                ref = used
            refm = ref if ref is not None else used
            pool = ~used & (zf > 0) & (pb == lpc.argmax(1))
            acc[a].append({
                "domain": k, "rej_frac_known": 100 * float(rej.sum() / kn.sum()),
                "adm_branch": pct(okb, adm), "rej_branch": pct(okb, rej), "adm_cand": pct(okc, adm), "rej_cand": pct(okc, rej),
                "adm_fused": pct(okf, adm), "rej_fused": pct(okf, rej), "rej_either": pct(okb | okc, rej),
                "all_branch": pct(okb, kn), "refadm_branch": pct(okb, kn & refm), "refrej_branch": pct(okb, kn & ~refm), "all_fused": pct(okf, kn),
                "pool_cover_rej_known": 100 * float((pool & kn).sum() / max(rej.sum(), 1)),
                "pool_unknown_frac": 100 * float((pool & ~kn).sum() / max(pool.sum(), 1)),
                "pool_label_acc": pct(okb, pool & kn),
                "pool_per_batch": float(pool.sum() / (len(y) / 64)),
            })
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    res = {st: stream(st) for st in a.streams}
    keys = ["rej_frac_known", "adm_branch", "rej_branch", "adm_cand", "rej_cand", "adm_fused", "rej_fused", "rej_either",
            "all_branch", "all_fused", "pool_cover_rej_known", "pool_unknown_frac", "pool_label_acc", "pool_per_batch"]
    print("Audit R (dev, known samples split by native routing; mean of 15 domains). Branch = arm alone, cand = " + CAND)
    for st in a.streams + ["DEV"]:
        print(f"--- {st}")
        sts = a.streams if st == "DEV" else [st]
        for arm in ARMS:
            if any(len(res[s][arm]) != 15 for s in sts):
                continue
            m = {key: float(np.mean([np.mean([r[key] for r in res[s][arm]]) for s in sts])) for key in keys}
            print(f"  {arm:11s} rejected {m['rej_frac_known']:.1f}% of knowns | ACC admitted: branch {m['adm_branch']:.1f} cand {m['adm_cand']:.1f}"
                  f" fused {m['adm_fused']:.1f} | rejected: branch {m['rej_branch']:.1f} cand {m['rej_cand']:.1f} fused {m['rej_fused']:.1f}"
                  f" either {m['rej_either']:.1f} | all: branch {m['all_branch']:.2f} fused {m['all_fused']:.2f}")
            print(f"  {'':11s} pool(rejected & fused z>0 & agree): covers {m['pool_cover_rej_known']:.1f}% of rejected knowns,"
                  f" unknown {m['pool_unknown_frac']:.1f}%, label acc {m['pool_label_acc']:.1f}%, {m['pool_per_batch']:.1f}/batch")
        for arm in ("PO_LR_XD05", "PO_LR_XD10"):
            if all(len(res[s][arm]) == 15 for s in sts):
                d = {key: float(np.mean([np.mean([r[key] - q[key] for r, q in zip(res[s][arm], res[s]["PO_LR"])]) for s in sts]))
                     for key in ("refadm_branch", "refrej_branch", "all_branch", "rej_frac_known")}
                print(f"  {arm} - PO_LR: branch ACC on PO_LR-admitted knowns {d['refadm_branch']:+.2f}, on PO_LR-rejected knowns {d['refrej_branch']:+.2f}, all {d['all_branch']:+.2f};"
                      f" rejected share {d['rej_frac_known']:+.2f} pp")
    (OUT / "DB1_REJECTED_AUDIT.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

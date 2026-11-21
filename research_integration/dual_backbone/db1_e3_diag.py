"""DB1 E3 diagnostic (CPU, read-only, exploratory; complements db1_rejected_audit.py). Labels only for evaluation.

Part 1 rejected knowns (split by the PO_LR routing mask): top-1 / top-5 / median true-class rank of branch, DINO, fusion;
       oracle top-1 (either correct); unknown share among rejected samples; coverage-purity curve of candidate XD_REJ pools
       (rejected & fused z > t, with / without top-1 agreement), t in T_GRID.
Part 2 complementarity on identical known samples: per arm vs DINO both-wrong, error correlation (phi), disagreement,
       fused ACC; XD vs PO_LR rescue / harm, and for rescued samples whether DINO was already right (absorbed) or not (new).
Part 3 update audit from xd_stats.csv: refine steps, selected / admitted per step, logged label-flip rate; exact
       reconstruction of the selected set (used & fused z > 0) checked against the logged counts; pseudo-label accuracy
       and unknown share of the selected set (pseudo-label approximated from SAVED logits, whose timing differs from the
       training forward: the logged vs reconstructed flip count measures that gap); per-domain dACC vs these quantities.
       No gradients or checkpoints are stored: gradient conflict cannot be assessed.
Part 4 attribution: the same complementarity numbers for DOCO + DINO.
  CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_e3_diag --streams places365 ssb_hard
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from research_integration.dual_backbone.db1_e1_fusion import CORR, OUT, P1, RUNS, RunningZ, logsm, lse

CAND = "dinov2_l14_lc"
XD = ["PO_LR_XD05", "PO_LR_XD10"]
T_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)


def rank_of_true(lp, y):
    t = lp[np.arange(len(y)), np.maximum(y, 0)]
    return (lp > t[:, None]).sum(1)  # 0 = top-1


def m_(x, mask):
    return 100 * float(x[mask].mean()) if mask.any() else float("nan")


def phi(a, b):
    a, b = a.astype(float), b.astype(float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def stream(st):
    zv, zc, zd, zdc = RunningZ(), RunningZ(), RunningZ(), RunningZ()
    rows = []
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        zc_ = np.load(OUT / CAND / st / f"{k}.npz")
        Lc, y = zc_["logits"], zc_["labels"]
        kn = y >= 0
        lpc = logsm(Lc)
        z1 = np.load(P1 / st / "domains" / k / "samples.npz")
        Ldet = np.load(RUNS / st / "PO_LR_ALL" / k / "outputs.npz")["logits"]
        ec = lse(Lc)
        zf = zv(lse(Ldet)) + zc(ec)
        zfd = zd(lse(z1["logits"])) + zdc(ec)
        arms = {"DOCO": (z1["logits"], z1["native_routing_mask"].astype(bool))}
        for a in ["PO_LR"] + XD:
            o = np.load(RUNS / st / a / k / "outputs.npz")
            if not np.array_equal(o["labels"], y):
                raise RuntimeError(f"label order {st} {a} {k}")
            arms[a] = (o["logits"], o["used"].astype(bool))
        okc = lpc.argmax(1) == y
        rc = rank_of_true(lpc, y)
        ref_used = arms["PO_LR"][1]
        rej, rej_all = kn & ~ref_used, ~ref_used
        r = {"domain": k, "rej_share_known": m_(~ref_used, kn), "rej_unknown_share": m_(~kn, rej_all)}
        pred = {}
        for a, (L, used) in arms.items():
            lp = logsm(L)
            lf = (lp + lpc) / 2
            ok, okf = lp.argmax(1) == y, lf.argmax(1) == y
            pred[a] = (lp, lf, ok, okf, used)
            rb, rf = rank_of_true(lp, y), rank_of_true(lf, y)
            # part 1 on PO_LR-rejected knowns
            r[f"{a}_rej_top1"], r[f"{a}_rej_top5"] = m_(ok, rej), m_(rb < 5, rej)
            r[f"{a}_rej_rank_med"] = float(np.median(rb[rej])) if rej.any() else float("nan")
            r[f"{a}_rej_fused_top1"], r[f"{a}_rej_fused_top5"] = m_(okf, rej), m_(rf < 5, rej)
            r[f"{a}_rej_either"] = m_(ok | okc, rej)
            r[f"{a}_adm_top1"] = m_(ok, kn & ref_used)
            # part 2 / 4 complementarity with DINO on all knowns
            r[f"{a}_acc"], r[f"{a}_fused"] = m_(ok, kn), m_(okf, kn)
            r[f"{a}_both_wrong"] = m_(~ok & ~okc, kn)
            r[f"{a}_err_phi"] = phi(~ok[kn], ~okc[kn])
            r[f"{a}_disagree"] = m_(lp.argmax(1) != lpc.argmax(1), kn)
        r["cand_rej_top1"], r["cand_rej_top5"] = m_(okc, rej), m_(rc < 5, rej)
        r["cand_rej_rank_med"] = float(np.median(rc[rej])) if rej.any() else float("nan")
        # coverage-purity of candidate XD_REJ pools (label = PO_LR-fused argmax)
        lpP, lfP, okP, okfP, _ = pred["PO_LR"]
        agree = lpP.argmax(1) == lpc.argmax(1)
        for t in T_GRID:
            for ag in (False, True):
                pool = rej_all & (zf > t) & (agree if ag else True)
                tag = f"pool_t{t}_{'agree' if ag else 'any'}"
                r[f"{tag}_cover"] = 100 * float((pool & kn).sum() / max(rej.sum(), 1))
                r[f"{tag}_unk"] = m_(~kn, pool)
                r[f"{tag}_labacc"] = m_(okfP, pool & kn)
                r[f"{tag}_per_batch"] = float(pool.sum() / (len(y) / 64))
        # part 2: XD vs PO_LR on identical samples
        for a in XD:
            ok_a, okc_ = pred[a][2], okc
            resc, harm = kn & ~okP & ok_a, kn & okP & ~ok_a
            r[f"{a}_rescue"], r[f"{a}_harm"] = m_(resc, kn), m_(harm, kn)
            r[f"{a}_rescue_dino_right"] = m_(okc_, resc)
            r[f"{a}_harm_dino_wrong"] = m_(~okc_, harm)
            r[f"{a}_resc_on_rej"] = m_(resc, rej) - m_(harm, rej)
            r[f"{a}_resc_on_adm"] = m_(resc, kn & ref_used) - m_(harm, kn & ref_used)
            # part 3: update audit
            f = RUNS / st / a / k / "xd_stats.csv"
            xs = np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2) if f.is_file() else np.zeros((0, 5))
            used_a = pred[a][4]
            sel = used_a & (zf > 0)
            nb = len(y) // 64
            rec = sel[:nb * 64].reshape(nb, 64).sum(1)
            adm = used_a[:nb * 64].reshape(nb, 64).sum(1)
            bi = xs[:, 0].astype(int) if len(xs) else np.zeros(0, int)
            r[f"{a}_steps"] = int(len(xs))
            r[f"{a}_sel_match"] = 100 * float((rec[bi] == xs[:, 2]).mean()) if len(xs) else float("nan")
            r[f"{a}_adm_match"] = 100 * float((adm[bi] == xs[:, 1]).mean()) if len(xs) else float("nan")
            r[f"{a}_sel_per_step"] = float(xs[:, 2].mean()) if len(xs) else float("nan")
            r[f"{a}_flip_logged"] = 100 * float(xs[:, 3].sum() / max(xs[:, 2].sum(), 1)) if len(xs) else float("nan")
            lp_a = pred[a][0]
            yhat = (lp_a + lpc).argmax(1)
            selb = np.zeros(len(y), bool)
            for b in bi:
                selb[b * 64:(b + 1) * 64] = sel[b * 64:(b + 1) * 64]
            r[f"{a}_sel_unknown"] = m_(~kn, selb)
            r[f"{a}_sel_pl_acc_approx"] = m_(yhat == y, selb & kn)
            r[f"{a}_flip_recon"] = m_(yhat != lp_a.argmax(1), selb)
            r[f"{a}_dacc"] = r[f"{a}_acc"] - r["PO_LR_acc"]
        # DOCO detector reference for attribution (fused known share)
        r["doco_zf_known_share"] = m_(zfd > 0, np.ones(len(y), bool))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    S = a.streams
    res = {st: stream(st) for st in S}

    def M(key, sts):
        return float(np.mean([np.nanmean([r[key] for r in res[s]]) for s in sts]))

    arms = ["DOCO", "PO_LR"] + XD
    for st in S + ["DEV"]:
        sts = S if st == "DEV" else [st]
        print(f"\n===== {st} (mean of 15 domains{' x streams' if st == 'DEV' else ''})")
        print(f"[1] PO_LR-rejected knowns: {M('rej_share_known', sts):.1f}% of knowns; unknown share among rejected samples {M('rej_unknown_share', sts):.1f}%")
        print(f"    DINO alone on them: top1 {M('cand_rej_top1', sts):.1f} top5 {M('cand_rej_top5', sts):.1f} median rank {M('cand_rej_rank_med', sts):.1f}")
        for x in arms:
            print(f"    {x:11s} top1 {M(f'{x}_rej_top1', sts):5.1f} top5 {M(f'{x}_rej_top5', sts):5.1f} med rank {M(f'{x}_rej_rank_med', sts):5.1f} |"
                  f" fused top1 {M(f'{x}_rej_fused_top1', sts):5.1f} top5 {M(f'{x}_rej_fused_top5', sts):5.1f} | either {M(f'{x}_rej_either', sts):5.1f} | admitted top1 {M(f'{x}_adm_top1', sts):5.1f}")
        print("    XD_REJ pool coverage-purity (label = PO_LR+DINO fused argmax): t | any: cover unk labacc /batch | agree: cover unk labacc /batch")
        for t in T_GRID:
            q = lambda ag, s_: M(f"pool_t{t}_{ag}_{s_}", sts)  # noqa: E731
            print(f"     z>{t:3.1f} | {q('any', 'cover'):5.1f} {q('any', 'unk'):5.1f} {q('any', 'labacc'):5.1f} {q('any', 'per_batch'):5.1f} |"
                  f" {q('agree', 'cover'):5.1f} {q('agree', 'unk'):5.1f} {q('agree', 'labacc'):5.1f} {q('agree', 'per_batch'):5.1f}")
        print("[2/4] complementarity with DINO on knowns: alone | fused | both-wrong | err phi | disagree")
        for x in arms:
            print(f"    {x:11s} {M(f'{x}_acc', sts):6.2f} | {M(f'{x}_fused', sts):6.2f} | {M(f'{x}_both_wrong', sts):5.2f} | {M(f'{x}_err_phi', sts):.3f} | {M(f'{x}_disagree', sts):5.2f}")
        for x in XD:
            print(f"    {x} vs PO_LR: rescue {M(f'{x}_rescue', sts):.2f}% harm {M(f'{x}_harm', sts):.2f}% of knowns; rescued where DINO already right"
                  f" {M(f'{x}_rescue_dino_right', sts):.1f}%; harmed where DINO wrong {M(f'{x}_harm_dino_wrong', sts):.1f}%;"
                  f" net on rejected {M(f'{x}_resc_on_rej', sts):+.2f} pp, on admitted {M(f'{x}_resc_on_adm', sts):+.2f} pp")
        print("[3] update audit: steps | selected/step | recon match sel%, adm% | flip logged% vs recon% | selected unknown% | pseudo-label acc (approx)")
        for x in XD:
            print(f"    {x} {M(f'{x}_steps', sts):6.1f} | {M(f'{x}_sel_per_step', sts):5.1f} | {M(f'{x}_sel_match', sts):5.1f} {M(f'{x}_adm_match', sts):5.1f} |"
                  f" {M(f'{x}_flip_logged', sts):5.1f} vs {M(f'{x}_flip_recon', sts):5.1f} | {M(f'{x}_sel_unknown', sts):5.1f} | {M(f'{x}_sel_pl_acc_approx', sts):5.1f}")
    for x in XD:
        for st in S:
            d = np.array([r[f"{x}_dacc"] for r in res[st]])
            u = np.array([r[f"{x}_sel_unknown"] for r in res[st]])
            p = np.array([r[f"{x}_sel_pl_acc_approx"] for r in res[st]])
            print(f"  per-domain {x} - PO_LR alone dACC {st}: " + " ".join(f"{v:+.1f}" for v in d)
                  + f" | corr(dACC, sel unknown%) {float(np.corrcoef(d, u)[0, 1]):+.2f}, corr(dACC, PL acc) {float(np.corrcoef(d, p)[0, 1]):+.2f}")
    print("\nLimitations: no gradients/checkpoints stored (gradient conflict not assessable); pseudo-labels approximated from saved"
          " logits (see flip logged vs recon); single seed; dev only; all of this is exploratory except the E3R plan criteria.")
    (OUT / "DB1_E3_DIAG.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

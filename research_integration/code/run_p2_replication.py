"""P2: replicate the E1 NCM admission rule on a SECOND corruption.

Frozen re-use (no tuning, no corruption selection by performance):
  - selection rule (pre-registered): alphabetically first ImageNet-C corruption
    != gaussian_noise available at severity 5 in ImageNet-C, PLACES365-C and
    NINCO_OOD_classes-C  ->  brightness
  - stream cell: instrumented DOCO run, NUM_EX=NUM_OOD=5000, RNG_SEED=1,
    CORRUPTION.TYPE=['brightness'], severity 5 (same split procedure:
    stream position index%5==0 -> cal)
  - panel: same manifests, same 5-shot clean supports, same 885-file
    disjoint novel test identity set (corruption replaced only)
  - rule: E1_ncm_all from run_gate_e_panel_b.py (110 NCM prototypes, no
    training; tau = U-cal q05, accept iff min-L2 < tau) — mirror-identical.

Outputs: results/p2_replication.csv (raw + comp rows with gaussian references).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

RI = Path(r"C:\Users\s2\cl try\DOCO\research_integration")


def l2_dists(x, P):
    x2 = (x * x).sum(1, keepdims=True)
    p2 = (P * P).sum(1)[None, :]
    return np.sqrt(np.maximum(x2 + p2 - 2.0 * x @ P.T, 0.0))


def means(feats, labels, n):
    fn = feats.astype(np.float64)
    m = np.zeros((n, feats.shape[1]), dtype=np.float64)
    for c in range(n):
        sel = labels == c
        if sel.any():
            m[c] = fn[sel].mean(axis=0)
    return m


def acc(pred, y):
    return float((pred == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2_panel", default=str(RI / "cache/p2_panel_features.npz"))
    ap.add_argument("--p2_stream", default=str(RI / "cache/p2_brightness_stream.npz"))
    ap.add_argument("--gauss_panel", default=str(RI / "cache/panelB_features.npz"))
    ap.add_argument("--gauss_stream", default=str(RI / "cache/gateD_stream_cache.npz"))
    ap.add_argument("--gauss_csv", default=str(RI / "results/panelB_ofcl_adapter.csv"))
    ap.add_argument("--k_pool_csv", default=str(RI / "manifests/k_pool.csv"))
    ap.add_argument("--out_csv", default=str(RI / "results/p2_replication.csv"))
    args = ap.parse_args()

    pb = np.load(args.p2_panel, allow_pickle=False)
    cache = np.load(args.p2_stream, allow_pickle=False)
    gb = np.load(args.gauss_panel, allow_pickle=False)
    gcache = np.load(args.gauss_stream, allow_pickle=False)

    novel_classes = json.loads(str(pb["novel_classes"]))
    old_classes = json.loads(str(pb["old_classes"]))
    assert json.loads(str(gb["old_classes"])) == old_classes

    # ---------------- identity checks (rule 4) ----------------
    gsel = gb["groups"] == "novel_test"
    psel = pb["groups"] == "novel_test"
    g_ids = {(Path(p).parent.name, Path(p).name) for p in gb["paths"][gsel]}
    p_ids = {(Path(p).parent.name, Path(p).name) for p in pb["paths"][psel]}
    novel_id_overlap = len(g_ids & p_ids) / len(g_ids | p_ids)
    assert g_ids == p_ids, "novel test identity set changed between corruptions"

    # supports must be identical inputs (raw path is prompt-free; measured
    # cross-run diff ~1e-5 relative = float32 kernel noise, paths equal)
    for gname in ("novel_support", "old_support"):
        gs, ps = gb["groups"] == gname, pb["groups"] == gname
        assert (gb["paths"][gs] == pb["paths"][ps]).all(), f"{gname} paths changed"
        d = np.abs(gb["raw_cls"][gs] - pb["raw_cls"][ps])
        assert d.max() / np.abs(gb["raw_cls"][gs]).max() < 1e-4, \
            f"{gname} raw features changed (rel {d.max()/np.abs(gb['raw_cls'][gs]).max():.2e})"
    comp_support_diff = float(np.abs(gb["comp_cls"][gb["groups"] == "novel_support"]
                                     - pb["comp_cls"][pb["groups"] == "novel_support"]).max())
    print(f"support raw identity: PASS; comp support max|delta| = {comp_support_diff:.4f}")

    def basenames(paths):
        return {Path(str(p)).name for p in paths}

    s_id_overlap = len(basenames(gcache["paths"][gcache["labels"] >= 0])
                       & basenames(cache["paths"][cache["labels"] >= 0])) / \
        len(basenames(gcache["paths"][gcache["labels"] >= 0]))
    u_id_overlap = len(basenames(gcache["paths"][gcache["labels"] == -1])
                       & basenames(cache["paths"][cache["labels"] == -1])) / \
        len(basenames(gcache["paths"][gcache["labels"] == -1]))
    print(f"identity overlap -> novel_test: {novel_id_overlap:.3f} "
          f"({len(p_ids)} ids), S basenames: {s_id_overlap:.3f}, "
          f"U basenames: {u_id_overlap:.3f}")

    # gaussian reference rows (E1 only)
    gref = {}
    for r in csv.DictReader(open(args.gauss_csv, encoding="utf-8")):
        if r["rule"] == "E1_ncm_all":
            gref[r["space"]] = r

    # ---------------- pools (identical procedure to Gate E) ----------------
    krows = list(csv.DictReader(open(args.k_pool_csv, encoding="utf-8")))
    wnid_list = sorted({r["label"] for r in krows})
    assert len(wnid_list) == 1000
    w2i = {w: i for i, w in enumerate(wnid_list)}
    old_idx = np.array([w2i[w] for w in old_classes])

    groups = pb["groups"]
    labels_pb = pb["labels"]
    sel = {g: groups == g for g in ("novel_support", "novel_test", "old_support")}

    labels = cache["labels"]
    is_s = labels >= 0
    pos = np.arange(len(labels))
    is_cal = (pos % 5) == 0
    old_shift_mask = is_s & np.isin(labels, old_idx)
    u_mask = labels == -1

    li = {v: i for i, v in enumerate(old_idx)}
    pools = {
        "old_support": (pb["raw_cls"][sel["old_support"]],
                        pb["comp_cls"][sel["old_support"]],
                        labels_pb[sel["old_support"]], 100),
        "novel_support": (pb["raw_cls"][sel["novel_support"]],
                          pb["comp_cls"][sel["novel_support"]],
                          labels_pb[sel["novel_support"]], 10),
        "novel_test": (pb["raw_cls"][sel["novel_test"]],
                       pb["comp_cls"][sel["novel_test"]],
                       labels_pb[sel["novel_test"]], 10),
        "old_shift_eval": (cache["raw_cls"][old_shift_mask & ~is_cal],
                           cache["comp_cls"][old_shift_mask & ~is_cal],
                           labels[old_shift_mask & ~is_cal], 100),
        "u_cal": (cache["raw_cls"][u_mask & is_cal],
                  cache["comp_cls"][u_mask & is_cal],
                  labels[u_mask & is_cal], -1),
        "u_eval": (cache["raw_cls"][u_mask & ~is_cal],
                   cache["comp_cls"][u_mask & ~is_cal],
                   labels[u_mask & ~is_cal], -1),
    }
    counts = {k: int(v[0].shape[0]) for k, v in pools.items()}
    print("pool counts:", counts)
    assert counts["novel_test"] == 885 and counts["novel_support"] == 50
    old_shift_y = np.array([li[v] for v in pools["old_shift_eval"][2]])

    # ---------------- E1 rule (mirror of run_gate_e_panel_b.py) ----------------
    rows = []
    for space, si in (("raw", 0), ("comp", 1)):
        old_mu = means(pools["old_support"][si], pools["old_support"][2], 100)
        nov_mu = means(pools["novel_support"][si], pools["novel_support"][2], 10)
        proto_all = np.concatenate([old_mu, nov_mu])
        proto_all_y = np.concatenate([np.arange(100), 100 + np.arange(10)])

        ntest_s = pools["novel_test"][si]
        ntest_y = pools["novel_test"][2]
        shift_s = pools["old_shift_eval"][si]
        ucal_s = pools["u_cal"][si]
        ueval_s = pools["u_eval"][si]

        d_shift = l2_dists(shift_s, proto_all)
        pred_shift = proto_all_y[d_shift.argmin(axis=1)]
        d_nt = l2_dists(ntest_s, proto_all)
        pred_nt = proto_all_y[d_nt.argmin(axis=1)]
        d_ucal = l2_dists(ucal_s, proto_all)
        d_uev = l2_dists(ueval_s, proto_all)

        tau1 = float(np.quantile(d_ucal.min(axis=1), 0.05))
        cal_fa = float((d_ucal.min(axis=1) < tau1).mean())
        acc_nt = float(((pred_nt >= 100) & ((pred_nt - 100) == ntest_y)).mean())
        novel_p = d_nt.min(axis=1) < tau1
        shift_p = d_shift.min(axis=1) < tau1
        uev_p = d_uev.min(axis=1) < tau1
        purity = (float((((pred_nt >= 100) & ((pred_nt - 100) == ntest_y))[novel_p]).mean())
                  if novel_p.any() else None)
        caa = float(((((pred_nt >= 100) & ((pred_nt - 100) == ntest_y)) & novel_p).mean()))

        aro_s = float(roc_auc_score(
            np.concatenate([np.ones(len(shift_s)), np.zeros(len(ueval_s))]),
            np.concatenate([-d_shift.min(axis=1), -d_uev.min(axis=1)])))
        aro_n = float(roc_auc_score(
            np.concatenate([np.ones(len(ntest_s)), np.zeros(len(ueval_s))]),
            np.concatenate([-d_nt.min(axis=1), -d_uev.min(axis=1)])))

        shift_acc = acc(pred_shift, old_shift_y)
        novel_accept = float(novel_p.mean())
        shift_accept = float(shift_p.mean())
        u_fa_eval = float(uev_p.mean())
        g = gref[space]

        rows.append({
            "space": space, "rule": "E1_ncm_all",
            "corruption": "brightness", "severity": 5, "seed": 1,
            "calibration": "tau=U-cal q05 (np.quantile), stream-position index%5==0 split, seed 1",
            "n_old_support": counts["old_support"],
            "n_novel_support": counts["novel_support"],
            "n_novel_test": counts["novel_test"],
            "n_old_shift_eval": counts["old_shift_eval"],
            "n_u_cal": counts["u_cal"], "n_u_eval": counts["u_eval"],
            "tau": round(tau1, 4), "u_fa_cal": round(cal_fa, 4),
            "novel_acc": round(acc_nt, 4),
            "novel_accept": round(novel_accept, 4),
            "novel_correct_and_accepted": round(caa, 4),
            "novel_purity": None if purity is None else round(purity, 4),
            "old_shift_acc": round(shift_acc, 4),
            "old_shift_accept": round(shift_accept, 4),
            "u_fa_eval": round(u_fa_eval, 4),
            "auroc_shift_vs_u": round(aro_s, 4),
            "auroc_novel_vs_u": round(aro_n, 4),
            "r1_novel_accept_ge_50": int(novel_accept >= 0.50),
            "r2_shift_accept_ge_80": int(shift_accept >= 0.80),
            "r3_purity_ge_90": int(purity is not None and purity >= 0.90),
            "u_eval_fa_le_5": int(u_fa_eval <= 0.05),
            "joint_R1_R2_R3": int(novel_accept >= 0.50 and shift_accept >= 0.80
                                  and purity is not None and purity >= 0.90
                                  and u_fa_eval <= 0.05),
            "novel_test_identity_overlap_vs_gauss": round(novel_id_overlap, 4),
            "stream_S_id_overlap_vs_gauss": round(s_id_overlap, 4),
            "stream_U_id_overlap_vs_gauss": round(u_id_overlap, 4),
            "gauss_ref_novel_acc": g["novel_acc"],
            "gauss_ref_novel_accept": g["novel_accept"],
            "gauss_ref_novel_acc_given_accept": g["novel_acc_given_accept"],
            "gauss_ref_old_shift_acc": g["old_shift_acc"],
            "gauss_ref_old_shift_accept": g["old_shift_accept"],
            "gauss_ref_u_fa_eval": round(1 - float(g["u_reject_eval"]), 4),
            "delta_novel_accept_vs_gauss": round(novel_accept - float(g["novel_accept"]), 4),
            "delta_shift_accept_vs_gauss": round(shift_accept - float(g["old_shift_accept"]), 4),
            "delta_novel_acc_vs_gauss": round(acc_nt - float(g["novel_acc"]), 4),
        })

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out_csv)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

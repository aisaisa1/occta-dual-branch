"""Gate E Panel B: U->K assimilation in DOCO's representation.

Learners are external adapters (comparison class B): identical feature
sources for every rule; only the decision learner differs.

Pools:
  old_support  (500)  NCM/MOB anchors for the 100 old classes (clean, 5-shot)
  novel_support (50)  anchors for the 10 verified novel classes (clean, 5-shot)
  novel_test   (885)  NINCO-C gaussian_noise/5, disjoint from supports
  old_shift    (~400 eval) stream ImageNet-C samples of the old classes
  u            (4992) stream Places365-C, cal = pos%5==0, eval = rest

Rules:
  E0_oldproto_ncm : prototypes = old supports only; nearest L2; global tau
                    dev-calibrated on u-cal for FA_U <= 5% (accept d < tau)
  E1_ncm_all      : prototypes = old + novel supports (learner isolation:
                    NO training, novel labels enter only as prototypes)
  E3_mob_adapter  : same anchors, OFCL MOB per-class radii rule
                    R_c = quantile_0.1{d(s,a_c) - M : label_s != c},
                    M=1, q=0.1 (engine_open.py:216-222, configs.py:96,97);
                    accept iff d(x, a_nn) < R_nn. Native rule, no tuning.

Feature spaces: raw CLS (primary) and final-prompt-compensated CLS (secondary)
from the verified-equivalent instrumented path.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

RI = Path(r"C:\Users\s2\cl try\DOCO\research_integration")


def l2_dists(x, P):
    # (N,D),(M,D) -> (N,M) L2
    x2 = (x * x).sum(1, keepdims=True)
    p2 = (P * P).sum(1)[None, :]
    d2 = np.maximum(x2 + p2 - 2.0 * x @ P.T, 0.0)
    return np.sqrt(d2)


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
    ap.add_argument("--panelb_features", default=str(RI / "cache/panelB_features.npz"))
    ap.add_argument("--stream_cache", default=str(RI / "cache/gateD_stream_cache.npz"))
    ap.add_argument("--k_pool_csv", default=str(RI / "manifests/k_pool.csv"))
    ap.add_argument("--out_csv", default=str(RI / "results/panelB_ofcl_adapter.csv"))
    ap.add_argument("--failures_out", default=str(RI / "results/panelB_failure_examples.csv"))
    args = ap.parse_args()

    pb = np.load(args.panelb_features, allow_pickle=False)
    cache = np.load(args.stream_cache, allow_pickle=False)
    novel_classes = json.loads(str(pb["novel_classes"]))
    old_classes = json.loads(str(pb["old_classes"]))

    # ---- wnid -> ImageNet val label index (alphabetical, ImageFolder order) ----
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
    print({k: int(v[0].shape[0]) for k, v in pools.items()})

    # map old_shift stream labels (0..999) into old-local ids (0..99)
    li = {v: i for i, v in enumerate(old_idx)}
    old_shift_y = np.array([li[v] for v in pools["old_shift_eval"][2]])

    rows = []
    fail = []

    def add_row(rule, note, space, old_shift_acc, novel_acc, old_shift_accept,
                novel_accept, u_reject_eval, tau=None,
                novel_acc_given_accept=None):
        rows.append({
            "space": space, "rule": rule, "note": note,
            "old_shift_acc": round(old_shift_acc, 4),
            "novel_acc": round(novel_acc, 4),
            "old_shift_accept": round(old_shift_accept, 4),
            "novel_accept": round(novel_accept, 4),
            "u_reject_eval": round(u_reject_eval, 4),
            "novel_acc_given_accept": (None if novel_acc_given_accept is None
                                       else round(novel_acc_given_accept, 4)),
            "tau": None if tau is None else round(tau, 4),
        })
    for space, si in (("raw", 0), ("comp", 1)):
        old_s = pools["old_support"][si]
        old_y = pools["old_support"][2]
        nov_s = pools["novel_support"][si]
        nov_y = pools["novel_support"][2]
        ntest_s = pools["novel_test"][si]
        ntest_y = pools["novel_test"][2]
        shift_s = pools["old_shift_eval"][si]
        ucal_s = pools["u_cal"][si]
        ueval_s = pools["u_eval"][si]

        old_mu = means(old_s, old_y, 100)
        nov_mu = means(nov_s, nov_y, 10)
        proto_all = np.concatenate([old_mu, nov_mu])          # 110 anchors
        proto_all_y = np.concatenate([np.arange(100), 100 + np.arange(10)])

        # ---------- E0: old prototypes only ----------
        d_old = l2_dists(shift_s, old_mu)
        pred_shift = d_old.argmin(axis=1)
        acc_shift = acc(pred_shift, old_shift_y)
        d_nt_old = l2_dists(ntest_s, old_mu)
        pred_nt_old = d_nt_old.argmin(axis=1)          # always wrong class set
        d_ucal_old = l2_dists(ucal_s, old_mu).min(axis=1)
        d_uev_old = l2_dists(ueval_s, old_mu).min(axis=1)
        tau0 = float(np.quantile(d_ucal_old, 0.05))
        add_row("E0_oldproto_ncm",
                f"old-only prototypes (100); tau=U-cal q05 (cal FA="
                f"{float((d_ucal_old < tau0).mean()):.4f})",
                space,
                acc_shift, 0.0,
                float((d_old.min(axis=1) < tau0).mean()),
                float((d_nt_old.min(axis=1) < tau0).mean()),
                float((d_uev_old >= tau0).mean()),
                tau0)

        # ---------- E1: NCM old + novel prototypes ----------
        d_shift = l2_dists(shift_s, proto_all)
        pred_shift = proto_all_y[d_shift.argmin(axis=1)]
        d_nt = l2_dists(ntest_s, proto_all)
        pred_nt = proto_all_y[d_nt.argmin(axis=1)]
        d_ucal = l2_dists(ucal_s, proto_all)
        d_uev = l2_dists(ueval_s, proto_all)
        tau1 = float(np.quantile(d_ucal.min(axis=1), 0.05))
        # novel labels in proto space are 100+c; correct only if predicted
        # into the novel block with matching class
        acc_nt = float(((pred_nt >= 100) & ((pred_nt - 100) == ntest_y)).mean())
        acc_nov_p = d_nt.min(axis=1) < tau1
        novel_cond = (float((((pred_nt >= 100) & ((pred_nt - 100) == ntest_y))[acc_nov_p]).mean())
                      if acc_nov_p.any() else None)
        add_row("E1_ncm_all",
                f"110 prototypes (learner isolation, no training); "
                f"tau=U-cal q05 (cal FA={float((d_ucal.min(axis=1) < tau1).mean()):.4f})",
                space,
                acc(pred_shift, old_shift_y), acc_nt,
                float((d_shift.min(axis=1) < tau1).mean()),
                float(acc_nov_p.mean()),
                float((d_uev.min(axis=1) >= tau1).mean()),
                tau1,
                novel_acc_given_accept=novel_cond)

        # ---------- E3: OFCL MOB radii adapter on the same anchors ----------
        M, Q = 1.0, 0.1
        sup_all = np.concatenate([old_s, nov_s]).astype(np.float64)
        sup_all_y = np.concatenate([old_y, 100 + nov_y])
        d_sa = l2_dists(sup_all, proto_all)             # (550,110)
        R = np.empty(110)
        for c in range(110):
            neg = d_sa[sup_all_y != c, c] - M
            R[c] = np.quantile(neg, Q)

        def mob_decide(x):
            d = l2_dists(x, proto_all)
            nn = d.argmin(axis=1)
            return nn, d[np.arange(len(x)), nn], R[nn]

        nn, dn, rn = mob_decide(shift_s)
        acc_shift_mob = acc(proto_all_y[nn], old_shift_y)
        accept_shift = dn < rn
        nn_n, dn_n, rn_n = mob_decide(ntest_s)
        pred_nt_mob = proto_all_y[nn_n]
        acc_nt_mob = float(((pred_nt_mob >= 100)
                            & ((pred_nt_mob - 100) == ntest_y)).mean())
        accept_nov = dn_n < rn_n
        _, d_u_cal_m, r_u_cal_m = mob_decide(ucal_s)
        _, d_u_ev_m, r_u_ev_m = mob_decide(ueval_s)
        novel_cond_m = (float((((pred_nt_mob >= 100)
                                & ((pred_nt_mob - 100) == ntest_y))[accept_nov]).mean())
                        if accept_nov.any() else None)
        add_row("E3_mob_adapter",
                "same anchors + OFCL per-class radii "
                f"(M={M}, q={Q}; engine_open.py:216-222,244); native rule",
                space,
                acc_shift_mob, acc_nt_mob,
                float(np.mean(accept_shift)),
                float(np.mean(accept_nov)),
                float(np.mean(~(d_u_ev_m < r_u_ev_m))),
                None,
                novel_acc_given_accept=novel_cond_m)
        print(space, "u_FA_cal_E3:",
              round(float((d_u_cal_m < r_u_cal_m).mean()), 4))

        # ---------- failure examples (primary space only) ----------
        if space == "raw":
            nt_paths = pb["paths"][sel["novel_test"]]
            order = np.argsort(d_nt.min(axis=1))[::-1][:10]   # novel most rejected
            for i in order:
                fail.append({"rule": "E1_ncm_all", "failure_type": "novel_rejected",
                             "path": str(nt_paths[i]),
                             "dist": round(float(d_nt.min(axis=1)[i]), 4),
                             "pred": int(pred_nt[i]), "true": int(ntest_y[i])})
            uev_idx = np.where(u_mask & ~is_cal)[0]
            d_u_all = d_uev.min(axis=1)
            pred_u = proto_all_y[d_uev.argmin(axis=1)]
            order = np.argsort(d_u_all)[:10]                  # unknown most accepted
            for i in order:
                fail.append({"rule": "E1_ncm_all", "failure_type": "u_accepted",
                             "path": str(cache["paths"][uev_idx[i]]),
                             "dist": round(float(d_u_all[i]), 4),
                             "pred": int(pred_u[i]), "true": -1})

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(args.failures_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fail[0].keys()))
        w.writeheader()
        w.writerows(fail)

    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

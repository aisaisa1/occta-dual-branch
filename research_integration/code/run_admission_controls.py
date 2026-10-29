"""Experiments P0 + P1: admission-gating gap falsification (CPU, cached features).

P0 — admission calibration controls (all on the FROZEN Panel-B pools, clean
     5-shot novel supports): identical label/calibration budgets unless noted.
  M1_global              global distance threshold            [U-cal only]
  M2a_bucket_quantile    per-class distance quantile from U-cal nearest-class
                         buckets (bucket threshold only if n>=20, else global)
                                                          [U-cal only]
  M2b_scaled_radii       OFCL per-class negative-distance radii with global
                         scale dev-calibrated on U-cal        [supports+U-cal]
  M2b_native             reference: same radii at native scale (unmatched)
  M3_class_norm          distance normalized by per-class support spread
                                                          [supports+U-cal]
  M4_margin              nearest-vs-second-nearest margin     [U-cal only]
  M5_dev_logistic        logistic(distance, margin) fit on dev cal pools
                                            [U-cal + S-cal labels (dev fit)]

P1 — support-to-target shift control: same methods with novel prototypes from
     (a) the 5 clean supports  (b) their 50 corrupted twins (paired base
     identities, filename-disjoint from the novel test set by manifest rule).

All thresholds come from u_cal (order statistics, strict FA<=5% on cal).
u_eval / s_eval / novel_test labels are used ONLY for reporting metrics.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RI = Path(r"C:\Users\s2\cl try\DOCO\research_integration")
NINCO_C_G5 = Path(r"D:\datasets\DOCO\NINCO_OOD_classes-C\gaussian_noise\5\images")


# ---------------------------------------------------------------- thresholds
def thresh_low_tail(cal, target=0.05):
    """accept iff x < t with #(x<t)/n <= target (order statistic, strict)."""
    s = np.sort(np.asarray(cal, dtype=np.float64))
    k = int(np.floor(target * len(s)))
    return float(s[k]) if k < len(s) else float(s[-1] + 1e-9)


def thresh_high_tail(cal, target=0.05):
    """accept iff x >= t with #(x>=t)/n <= target."""
    s = np.sort(np.asarray(cal, dtype=np.float64))
    m = len(s) - int(np.floor(target * len(s)))
    return float(s[m]) if m < len(s) else float(s[-1] + 1e-9)


# ---------------------------------------------------------------- distances
def l2_pair(x, P):
    x2 = (x * x).sum(1, keepdims=True)
    p2 = (P * P).sum(1)[None, :]
    return np.sqrt(np.maximum(x2 + p2 - 2.0 * x @ P.T, 0.0))


def means(feats, labels, n):
    m = np.zeros((n, feats.shape[1]))
    fn = feats.astype(np.float64)
    for c in range(n):
        sel = labels == c
        if sel.any():
            m[c] = fn[sel].mean(axis=0)
    return m


def two_smallest(d, axis=1):
    part = np.partition(d, 1, axis=axis)
    return part[..., 0], part[..., 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panelb", default=str(RI / "cache/panelB_features.npz"))
    ap.add_argument("--stream", default=str(RI / "cache/gateD_stream_cache.npz"))
    ap.add_argument("--twins", default=str(RI / "cache/novel_twin_supports.npz"))
    ap.add_argument("--k_pool", default=str(RI / "manifests/k_pool.csv"))
    ap.add_argument("--old_classes", default=str(RI / "manifests/old_classes.json"))
    ap.add_argument("--out_p0", default=str(RI / "results/admission_calibration_controls.csv"))
    ap.add_argument("--out_p1", default=str(RI / "results/support_shift_controls.csv"))
    args = ap.parse_args()

    pb = np.load(args.panelb, allow_pickle=False)
    cache = np.load(args.stream, allow_pickle=False)
    tw = np.load(args.twins, allow_pickle=False)

    # ---------------------------------------------------- pool masks
    groups = pb["groups"]
    g_sel = {g: groups == g for g in ("novel_support", "novel_test", "old_support")}
    labels = cache["labels"]
    pos = np.arange(len(labels))
    is_cal = (pos % 5) == 0
    is_s, is_u = labels >= 0, labels == -1

    krows = list(csv.DictReader(open(args.k_pool, encoding="utf-8")))
    w2i = {w: i for i, w in enumerate(sorted({r["label"] for r in krows}))}
    old_classes = json.loads(Path(args.old_classes).read_text(encoding="utf-8"))["classes"]
    old_idx = np.array([w2i[w] for w in old_classes])
    li = {v: i for i, v in enumerate(old_idx)}
    old_shift_mask = is_s & np.isin(labels, old_idx) & ~is_cal

    pools_idx = {
        "novel_test": np.where(g_sel["novel_test"])[0],
        "old_shift_eval": np.where(old_shift_mask)[0],
        "u_cal": np.where(is_u & is_cal)[0],
        "u_eval": np.where(is_u & ~is_cal)[0],
        "s_cal": np.where(is_s & is_cal)[0],
    }

    # ---------------------------------------------------- leakage checks (STOP on failure)
    nt_paths = [str(p) for p in pb["paths"][g_sel["novel_test"]]]
    ns_paths = [str(p) for p in pb["paths"][g_sel["novel_support"]]]
    tw_paths = [str(p) for p in tw["paths"]]
    nt_base = {(Path(p).parent.name, Path(p).name) for p in nt_paths}
    ns_base = {(Path(p).parent.name, Path(p).name) for p in ns_paths}
    tw_base = {(Path(p).parent.name, Path(p).name) for p in tw_paths}
    assert not (ns_base & nt_base), "clean supports overlap novel test identities"
    assert not (tw_base & nt_base), "twin supports overlap novel test identities"
    assert not (set(ns_paths) & set(nt_paths)) and not (set(tw_paths) & set(nt_paths))
    assert not (set(pools_idx["u_cal"]) & set(pools_idx["u_eval"])), "u cal/eval overlap"
    assert not (set(pools_idx["s_cal"]) & set(pools_idx["old_shift_eval"])), "s cal/eval overlap"
    assert set(pools_idx["u_cal"]) | set(pools_idx["u_eval"]) == set(np.where(is_u)[0])
    assert len(pools_idx["s_cal"]) + int((is_s & ~is_cal).sum()) == int(is_s.sum())
    print("leakage checks: PASS "
          f"(novel test {len(nt_paths)}, supports clean {len(ns_paths)} / twins {len(tw_paths)}, "
          f"u_cal {len(pools_idx['u_cal'])}, s_cal {len(pools_idx['s_cal'])})")

    n_old, n_novel = 100, 10
    proto_y_all = np.concatenate([np.arange(n_old), n_old + np.arange(n_novel)])

    p0_rows, p1_rows = [], []
    for space, si in (("raw", 0), ("comp", 1)):
        old_s = pb["raw_cls"][g_sel["old_support"]] if si == 0 else pb["comp_cls"][g_sel["old_support"]]
        old_y = pb["labels"][g_sel["old_support"]]
        old_mu = means(old_s, old_y, n_old)

        for variant, nov_feats_npz in (("clean", None), ("corrupted_twin", tw)):
            if variant == "clean":
                nov_s = pb["raw_cls"][g_sel["novel_support"]] if si == 0 else pb["comp_cls"][g_sel["novel_support"]]
                nov_y = pb["labels"][g_sel["novel_support"]]
            else:
                nov_s = nov_feats_npz["raw_cls"] if si == 0 else nov_feats_npz["comp_cls"]
                nov_y = nov_feats_npz["labels"]
            nov_mu = means(nov_s, nov_y, n_novel)
            proto = np.concatenate([old_mu, nov_mu])

            F = {
                "novel_test": (pb["raw_cls"] if si == 0 else pb["comp_cls"])[pools_idx["novel_test"]],
                "old_shift_eval": (cache["raw_cls"] if si == 0 else cache["comp_cls"])[pools_idx["old_shift_eval"]],
                "u_cal": (cache["raw_cls"] if si == 0 else cache["comp_cls"])[pools_idx["u_cal"]],
                "u_eval": (cache["raw_cls"] if si == 0 else cache["comp_cls"])[pools_idx["u_eval"]],
                "s_cal": (cache["raw_cls"] if si == 0 else cache["comp_cls"])[pools_idx["s_cal"]],
            }
            y_nt = pb["labels"][pools_idx["novel_test"]]
            y_sh = np.array([li[v] for v in labels[pools_idx["old_shift_eval"]]])

            # distances to 110 prototypes
            D = {k: l2_pair(v, proto) for k, v in F.items()}
            d1 = {k: two_smallest(v)[0] for k, v in D.items()}
            nn = {k: v.argmin(axis=1) for k, v in D.items()}
            margin = {k: two_smallest(v)[1] - two_smallest(v)[0] for k, v in D.items()}

            # per-class spread from supports (M3)
            sup_all = np.concatenate([old_s, nov_s]).astype(np.float64)
            sup_y = np.concatenate([old_y, n_old + nov_y])
            d_sa = l2_pair(sup_all, proto)
            s_c = np.array([d_sa[sup_y == c, c].mean() for c in range(len(proto_y_all))])
            floor = 0.05 * np.median(s_c)
            s_c = np.maximum(s_c, floor)

            # M2b radii from support negatives (OFCL rule, engine_open.py:216-222)
            R = np.empty(len(proto_y_all))
            for c in range(len(proto_y_all)):
                neg = d_sa[sup_y != c, c] - 1.0
                R[c] = np.quantile(neg, 0.1)

            u_nn = nn["u_cal"]

            # ---- method score/acceptance builders (cal-only thresholds) ----
            methods = {}

            t1 = thresh_low_tail(d1["u_cal"])
            methods["M1_global"] = dict(
                data="U-cal only", desc=f"global tau={t1:.4f} (u_cal order-stat 5%)",
                score={"novel_test": -d1["novel_test"], "old_shift_eval": -d1["old_shift_eval"],
                       "u_eval": -d1["u_eval"]},
                accept=lambda pool: d1[pool] < t1)

            # M2a per-class bucket quantiles from u_cal
            bucket_t = np.full(len(proto_y_all), np.nan)
            counts = np.bincount(u_nn, minlength=len(proto_y_all)).astype(float)
            for c in np.where(counts >= 20)[0]:
                bucket_t[c] = thresh_low_tail(d1["u_cal"][u_nn == c])
            bucket_t[np.isnan(bucket_t)] = t1
            n_bucket = int(np.sum(counts >= 20))
            methods["M2a_bucket_quantile"] = dict(
                data="U-cal only",
                desc=f"per-class q05 from u_cal nearest-class buckets; "
                     f"buckets with n>=20: {n_bucket}/{len(proto_y_all)} (rest global tau)",
                score={p: bucket_t[nn[p]] - d1[p] for p in ("novel_test", "old_shift_eval", "u_eval")},
                accept=lambda pool: d1[pool] < bucket_t[nn[pool]])

            # M2b scaled OFCL radii (dev-calibrated scale alpha on u_cal)
            score_r = lambda p: d1[p] / R[nn[p]]                      # noqa: E731
            alpha = thresh_low_tail(score_r("u_cal"))
            methods["M2b_scaled_radii"] = dict(
                data="supports + U-cal",
                desc=f"accept d < alpha*R_c, alpha={alpha:.4f} (u_cal order-stat 5%)",
                score={p: -score_r(p) for p in ("novel_test", "old_shift_eval", "u_eval")},
                accept=lambda pool: score_r(pool) < alpha)
            methods["M2b_native_ref"] = dict(
                data="supports only (native scale, NOT matched)",
                desc="OFCL native radii (M=1,q=0.1), alpha=1; cal FA shown as-is",
                score={p: -score_r(p) for p in ("novel_test", "old_shift_eval", "u_eval")},
                accept=lambda pool: d1[pool] < R[nn[pool]])

            # M3 class-normalized distance
            score_n = lambda p: d1[p] / s_c[nn[p]]                     # noqa: E731
            t3 = thresh_low_tail(score_n("u_cal"))
            methods["M3_class_norm"] = dict(
                data="supports + U-cal",
                desc=f"accept d/s_c < {t3:.4f} (u_cal order-stat 5%; "
                     f"median s_novel={np.median(s_c[100:]):.2f} vs s_old={np.median(s_c[:100]):.2f})",
                score={p: -score_n(p) for p in ("novel_test", "old_shift_eval", "u_eval")},
                accept=lambda pool: score_n(pool) < t3)

            # M4 margin
            t4 = thresh_high_tail(margin["u_cal"])
            methods["M4_margin"] = dict(
                data="U-cal only",
                desc=f"accept margin >= {t4:.4f} (u_cal order-stat 5%)",
                score={p: margin[p] for p in ("novel_test", "old_shift_eval", "u_eval")},
                accept=lambda pool: margin[pool] >= t4)

            # M5 logistic combination fit on dev cal pools only
            mu_d, sd_d = d1["u_cal"].mean(), d1["u_cal"].std() + 1e-9
            mu_m, sd_m = margin["u_cal"].mean(), margin["u_cal"].std() + 1e-9

            def feat(p):
                return np.stack([(d1[p] - mu_d) / sd_d, (margin[p] - mu_m) / sd_m], axis=1)

            X_dev = np.concatenate([feat("s_cal"), feat("u_cal")])
            y_dev = np.concatenate([np.ones(len(F["s_cal"])), np.zeros(len(F["u_cal"]))])
            clf = LogisticRegression(max_iter=1000).fit(X_dev, y_dev)
            prob = lambda p: clf.predict_proba(feat(p))[:, 1]          # noqa: E731
            t5 = thresh_high_tail(prob("u_cal"))
            methods["M5_dev_logistic"] = dict(
                data="U-cal + S-cal labels (dev fit; needs labeled shifted-known dev)",
                desc=f"logistic(d,margin) fit on s_cal/u_cal; accept p >= {t5:.4f} (u_cal 5%)",
                score={p: prob(p) for p in ("novel_test", "old_shift_eval", "u_eval")},
                accept=lambda pool: prob(pool) >= t5)

            # ---- metrics per method ----
            for mname, m in methods.items():
                a_nt = m["accept"]("novel_test")
                a_sh = m["accept"]("old_shift_eval")
                a_uc = m["accept"]("u_cal")
                a_ue = m["accept"]("u_eval")

                pred_nt = proto_y_all[nn["novel_test"]]
                correct = (pred_nt >= n_old) & ((pred_nt - n_old) == y_nt)
                accept_n = float(a_nt.mean())
                purity = (float(correct[a_nt].mean()) if a_nt.any() else None)
                caa = float((correct & a_nt).mean())
                u_fa_cal = float(a_uc.mean())
                u_fa_eval = float(a_ue.mean())
                if "native_ref" not in mname:
                    assert u_fa_cal <= 0.05 + 1e-9, f"{mname} cal FA {u_fa_cal} > 5%"

                sc = m["score"]
                aro_s = float(roc_auc_score(
                    np.concatenate([np.ones(len(sc["old_shift_eval"])), np.zeros(len(sc["u_eval"]))]),
                    np.concatenate([sc["old_shift_eval"], sc["u_eval"]])))
                aro_n = float(roc_auc_score(
                    np.concatenate([np.ones(len(sc["novel_test"])), np.zeros(len(sc["u_eval"]))]),
                    np.concatenate([sc["novel_test"], sc["u_eval"]])))

                row = {
                    "experiment": "P0" if variant == "clean" else "P1",
                    "support_variant": variant,
                    "space": space,
                    "method": mname,
                    "data_required": m["data"],
                    "threshold_desc": m["desc"],
                    "novel_accept": round(accept_n, 4),
                    "novel_acc": round(float(correct.mean()), 4),
                    "novel_correct_and_accepted": round(caa, 4),
                    "novel_purity": None if purity is None else round(purity, 4),
                    "old_shift_accept": round(float(a_sh.mean()), 4),
                    "old_shift_acc": round(float((proto_y_all[nn["old_shift_eval"]] == y_sh).mean()), 4),
                    "u_fa_cal": round(u_fa_cal, 4),
                    "u_fa_eval": round(u_fa_eval, 4),
                    "auroc_shift_vs_u": round(aro_s, 4),
                    "auroc_novel_vs_u": round(aro_n, 4),
                    "r1_novel_accept_ge_50": int(accept_n >= 0.50),
                    "r2_shift_accept_ge_80": int(float(a_sh.mean()) >= 0.80),
                    "r3_purity_ge_90": int(purity is not None and purity >= 0.90),
                    "u_eval_fa_le_5": int(u_fa_eval <= 0.05),
                    "joint_R1_R2_R3": int(accept_n >= 0.50 and float(a_sh.mean()) >= 0.80
                                          and purity is not None and purity >= 0.90
                                          and u_fa_eval <= 0.05),
                    "novel_med_d_own": round(float(np.median(
                        D["novel_test"][np.arange(len(y_nt)), n_old + y_nt])), 3),
                }
                p0_rows.append(row) if variant == "clean" else None
                p1_rows.append(row)

    def write(path, rows):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path} ({len(rows)} rows)")

    write(args.out_p0, p0_rows)
    write(args.out_p1, p1_rows)
    for r in p0_rows:
        print({k: r[k] for k in ("space", "method", "novel_accept", "novel_acc",
                                 "novel_correct_and_accepted", "novel_purity",
                                 "old_shift_accept", "u_fa_eval",
                                 "auroc_shift_vs_u", "joint_R1_R2_R3")})


if __name__ == "__main__":
    main()

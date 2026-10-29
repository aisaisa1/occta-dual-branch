"""M1 development comparison on cached DOCO raw features.

This is an isolated external adapter. It does not modify DOCO/AnaNC/OFCL.

Methods:
  E1_ncm_global: frozen Gate-E NCM + U-calibrated global distance threshold.
  P0_M4_margin: best feasible raw P0 margin control.
  selective_s_only: established selective logistic baseline using S-cal and U-cal.
  selective_support_augmented: C1; same logistic gate plus labeled 5-shot
      novel supports as positive development examples.

Development cells are the already completed gaussian_noise and brightness
cells. No held-out validation data is accessed or tuned here.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RI = Path(r"C:\Users\s2\cl try\DOCO\research_integration")
BOOT_SEED = 20261017
BOOT_N = 2000


def l2_dists(x, p):
    x2 = (x * x).sum(1, keepdims=True)
    p2 = (p * p).sum(1)[None, :]
    return np.sqrt(np.maximum(x2 + p2 - 2 * x @ p.T, 0.0))


def means(x, y, n):
    return np.array([x[y == c].mean(0) for c in range(n)])


def low_threshold(x, alpha=0.05):
    # Strict order statistic: at most alpha of calibration observations pass.
    s = np.sort(np.asarray(x, dtype=np.float64))
    return float(s[int(np.floor(alpha * len(s)))])


def high_threshold(x, alpha=0.05):
    s = np.sort(np.asarray(x, dtype=np.float64))
    k = int(np.floor(alpha * len(s)))
    idx = len(s) - k
    return float(s[idx]) if idx < len(s) else float(s[-1] + 1e-9)


def ci(values, seed=BOOT_SEED):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(values), size=(BOOT_N, len(values)))
    means_boot = values[samples].mean(axis=1)
    return float(np.quantile(means_boot, 0.025)), float(np.quantile(means_boot, 0.975))


def ci_text(values):
    lo, hi = ci(values)
    return f"{lo:.4f}:{hi:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RI / "results/method_dev_comparison.csv"))
    args = ap.parse_args()

    cells = [
        ("gaussian_noise", RI / "cache/panelB_features.npz", RI / "cache/gateD_stream_cache.npz"),
        ("brightness", RI / "cache/p2_panel_features.npz", RI / "cache/p2_brightness_stream.npz"),
    ]
    krows = list(csv.DictReader(open(RI / "manifests/k_pool.csv", encoding="utf-8")))
    w2i = {w: i for i, w in enumerate(sorted({r["label"] for r in krows}))}
    old_classes = json.loads((RI / "manifests/old_classes.json").read_text(encoding="utf-8"))["classes"]
    old_global = np.array([w2i[w] for w in old_classes])
    old_local = {int(v): i for i, v in enumerate(old_global)}
    rows = []

    for corruption, panel_path, stream_path in cells:
        pb = np.load(panel_path, allow_pickle=False)
        st = np.load(stream_path, allow_pickle=False)
        f = pb["raw_cls"]
        groups = pb["groups"]
        old_sel, novel_sel, test_sel = groups == "old_support", groups == "novel_support", groups == "novel_test"
        old_mu = means(f[old_sel], pb["labels"][old_sel], 100)
        novel_mu = means(f[novel_sel], pb["labels"][novel_sel], 10)
        prototypes = np.concatenate([old_mu, novel_mu])
        proto_y = np.concatenate([np.arange(100), 100 + np.arange(10)])
        novel_y = pb["labels"][test_sel]

        labels = st["labels"]
        pos = np.arange(len(labels))
        cal = (pos % 5) == 0
        u_cal = (labels == -1) & cal
        u_eval = (labels == -1) & ~cal
        s_cal = (labels >= 0) & cal
        s_eval_old = (labels >= 0) & np.isin(labels, old_global) & ~cal
        old_shift_y = np.array([old_local[int(v)] for v in labels[s_eval_old]])

        def distances(x):
            d = l2_dists(x, prototypes)
            q = np.partition(d, 1, axis=1)
            return d, q[:, 0], q[:, 1] - q[:, 0]

        d_nt, d1_nt, margin_nt = distances(f[test_sel])
        d_uc, d1_uc, margin_uc = distances(st["raw_cls"][u_cal])
        d_ue, d1_ue, margin_ue = distances(st["raw_cls"][u_eval])
        d_se, d1_se, margin_se = distances(st["raw_cls"][s_eval_old])
        d_sc, d1_sc, margin_sc = distances(st["raw_cls"][s_cal])
        d_ns, d1_ns, margin_ns = distances(f[novel_sel])

        pred_nt = proto_y[d_nt.argmin(1)]
        pred_se = proto_y[d_se.argmin(1)]
        novel_correct = (pred_nt >= 100) & ((pred_nt - 100) == novel_y)
        shift_correct = pred_se == old_shift_y

        # Fixed two-feature representation for the selective baselines.
        scale_x = np.concatenate([d1_sc, d1_uc])
        scale_m = np.concatenate([margin_sc, margin_uc])
        mu = np.array([scale_x.mean(), scale_m.mean()])
        sd = np.array([scale_x.std() + 1e-9, scale_m.std() + 1e-9])

        def gate_features(d1, margin):
            return np.c_[(d1 - mu[0]) / sd[0], (margin - mu[1]) / sd[1]]

        x_uc = gate_features(d1_uc, margin_uc)
        x_sc = gate_features(d1_sc, margin_sc)
        x_ns = gate_features(d1_ns, margin_ns)
        x_nt = gate_features(d1_nt, margin_nt)
        x_ue = gate_features(d1_ue, margin_ue)
        x_se = gate_features(d1_se, margin_se)

        # The selective baselines use exactly the same S-cal/U-cal data;
        # C1 adds only the labeled novel support examples.
        def fit_selective(add_support):
            positives = np.concatenate([x_sc, x_ns]) if add_support else x_sc
            x_fit = np.concatenate([positives, x_uc])
            y_fit = np.concatenate([np.ones(len(positives)), np.zeros(len(x_uc))])
            clf = LogisticRegression(max_iter=1000, random_state=BOOT_SEED).fit(x_fit, y_fit)
            return clf

        gates = {
            "E1_ncm_global": {
                "family": "NCM/open-set baseline",
                "data": "novel supports + U-cal",
                "score_nt": -d1_nt, "score_se": -d1_se, "score_uc": -d1_uc, "score_ue": -d1_ue,
                "threshold": low_threshold(d1_uc), "direction": "lower",
            },
            "P0_M4_margin": {
                "family": "calibrated margin baseline",
                "data": "U-cal",
                "score_nt": margin_nt, "score_se": margin_se, "score_uc": margin_uc, "score_ue": margin_ue,
                "threshold": high_threshold(margin_uc), "direction": "higher",
            },
        }
        for name, add_support in (("selective_s_only", False), ("selective_support_augmented", True)):
            clf = fit_selective(add_support)
            gates[name] = {
                "family": "selective classification / reject option",
                "data": "S-cal + U-cal" + (" + 5-shot novel supports" if add_support else ""),
                "score_nt": clf.predict_proba(x_nt)[:, 1],
                "score_se": clf.predict_proba(x_se)[:, 1],
                "score_uc": clf.predict_proba(x_uc)[:, 1],
                "score_ue": clf.predict_proba(x_ue)[:, 1],
                "threshold": high_threshold(clf.predict_proba(x_uc)[:, 1]),
                "direction": "higher",
            }

        for method, gate in gates.items():
            if gate["direction"] == "lower":
                accepted = lambda key: (d1_nt < gate["threshold"]) if key == "nt" else ((d1_se < gate["threshold"]) if key == "se" else ((d1_uc < gate["threshold"]) if key == "uc" else (d1_ue < gate["threshold"])))
            else:
                accepted = lambda key: gate["score_nt"] >= gate["threshold"] if key == "nt" else (gate["score_se"] >= gate["threshold"] if key == "se" else (gate["score_uc"] >= gate["threshold"] if key == "uc" else gate["score_ue"] >= gate["threshold"]))
            a_nt, a_se, a_uc, a_ue = accepted("nt"), accepted("se"), accepted("uc"), accepted("ue")
            purity = float(novel_correct[a_nt].mean()) if a_nt.any() else float("nan")
            shift_accept = float(a_se.mean())
            novel_accept = float(a_nt.mean())
            u_fa_cal, u_fa_eval = float(a_uc.mean()), float(a_ue.mean())
            scores_shift = gate["score_se"]
            scores_u = gate["score_ue"]
            auroc_shift = float(roc_auc_score(np.r_[np.ones(len(scores_shift)), np.zeros(len(scores_u))], np.r_[scores_shift, scores_u]))
            auroc_novel = float(roc_auc_score(np.r_[np.ones(len(gate["score_nt"])), np.zeros(len(scores_u))], np.r_[gate["score_nt"], scores_u]))
            row = {
                "cell": corruption, "space": "raw", "method": method,
                "family": gate["family"], "data_required": gate["data"],
                "seed": BOOT_SEED, "n_bootstrap": BOOT_N,
                "n_novel_test": len(novel_y), "n_novel_support": int(novel_sel.sum()),
                "n_old_support": int(old_sel.sum()), "n_s_cal": int(s_cal.sum()),
                "n_u_cal": int(u_cal.sum()), "n_u_eval": int(u_eval.sum()),
                "threshold": round(float(gate["threshold"]), 6),
                "u_fa_cal": round(u_fa_cal, 4), "u_fa_eval": round(u_fa_eval, 4),
                "novel_acc": round(float(novel_correct.mean()), 4),
                "novel_acc_ci95": ci_text(novel_correct),
                "novel_accept": round(novel_accept, 4), "novel_accept_ci95": ci_text(a_nt),
                "novel_correct_and_accepted": round(float((novel_correct & a_nt).mean()), 4),
                "novel_caa_ci95": ci_text(novel_correct & a_nt),
                "novel_purity": round(purity, 4) if np.isfinite(purity) else None,
                "old_shift_acc": round(float(shift_correct.mean()), 4),
                "old_shift_acc_ci95": ci_text(shift_correct),
                "old_shift_accept": round(shift_accept, 4), "old_shift_accept_ci95": ci_text(a_se),
                "auroc_shift_vs_u": round(auroc_shift, 4), "auroc_novel_vs_u": round(auroc_novel, 4),
                "r1_ge_50": int(novel_accept >= 0.50), "r2_ge_80": int(shift_accept >= 0.80),
                "r3_purity_ge_90": int(np.isfinite(purity) and purity >= 0.90),
                "fa_le_5": int(u_fa_eval <= 0.05),
                "joint_targets": int(novel_accept >= 0.50 and shift_accept >= 0.80 and np.isfinite(purity) and purity >= 0.90 and u_fa_eval <= 0.05),
                "novel_per_class": json.dumps({str(c): {"n": int((novel_y == c).sum()), "accept": float(a_nt[novel_y == c].mean()), "purity": (float(novel_correct[novel_y == c][a_nt[novel_y == c]].mean()) if (a_nt & (novel_y == c)).any() else None)} for c in range(10)}, separators=(",", ":")),
                "old_shift_per_class": json.dumps({str(c): {"n": int((old_shift_y == c).sum()), "accept": float(a_se[old_shift_y == c].mean()), "acc": float(shift_correct[old_shift_y == c].mean())} for c in range(100) if (old_shift_y == c).any()}, separators=(",", ":")),
            }
            rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    for row in rows:
        print({k: row[k] for k in ("cell", "method", "novel_accept", "novel_purity", "old_shift_accept", "u_fa_eval", "joint_targets")})


if __name__ == "__main__":
    main()

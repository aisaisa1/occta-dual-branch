"""Gate D: AnaNC-derived resolver diagnostics vs native DOCO scores.

Consumes the single instrumented stream cache (Gate C verified passive) and
the K-pool feature cache. All methods score the *same* S/U samples.

Methods (comparison class per protocol.json):
  D0_energy/msp/ent/mls   native DOCO OOD scores           (A/B)
  D0_routing              DOCO internal routing affinity   (A/B)
  D1_ncm_raw              NCM prototypes on raw CLS        (B, control)
  D1_ananc_raw            AnaNC mechanism on raw CLS        (B)
  D2_ncm_comp             NCM on compensated CLS           (B, control)
  D2_ananc_comp           AnaNC on compensated CLS         (B)
  D3a_delta_routing       compensated-vs-raw prototype     (C, probe)
                          affinity response
  D3b_delta_ananc         AnaNC(comp) - AnaNC(raw)         (C, probe)

AnaNC mechanism = unmodified models/ananc.py (D=5000, reg=1e2, seed=1,
native defaults from run.py:42-43). It executes the original analytic
update/score; only the feature source is DOCO's backbone -> category B.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ANANC_REPO = Path(r"C:\Users\s2\cl try\ANANC\AnaNC")
sys.path.insert(0, str(ANANC_REPO))
from models.ananc import AnaNC  # noqa: E402  (unmodified mechanism)

REPO_IMGNET = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
sys.path.insert(0, str(REPO_IMGNET))


def normalize(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def ncm_score(query, means):
    """Max cosine similarity to normalized class means (higher=known)."""
    q = normalize(query)
    m = normalize(means)
    return (q @ m.T).max(axis=1)


def fit_ncm(feats, labels, n_classes):
    means = np.zeros((n_classes, feats.shape[1]), dtype=np.float64)
    fn = normalize(feats.astype(np.float64))
    for c in range(n_classes):
        m = labels == c
        if m.any():
            means[c] = fn[m].mean(axis=0)
    return means


def dev_calibrated_operating_point(s_scores, u_scores, target_fa=0.05):
    """Threshold from CAL scores only; returns FR_S/FA_U on provided (eval) scores."""
    # largest tau with FA_U_cal <= target  <=> accept score >= tau
    u_sorted = np.sort(u_scores)
    k = int(np.floor((1.0 - target_fa) * len(u_sorted)))
    k = min(max(k, 0), len(u_sorted))
    tau = float(u_sorted[k]) if k < len(u_sorted) else float(u_sorted[-1] + 1e-9)
    # FA_U_cal = mean(u_cal >= tau)
    fa_cal = float((u_scores >= tau).mean())
    fr_eval_s = None
    return tau, fa_cal


def full_sweep_operating_point(s_scores, u_scores, target_fa=0.05, n=2001):
    """AnaNC-native descriptive sweep (trainer.py:323-407 convention)."""
    both = np.concatenate([s_scores, u_scores]).astype(np.float64)
    eps = 1e-9
    taus = np.linspace(both.min() - eps, both.max() + eps, n)
    ss, uu = np.sort(s_scores), np.sort(u_scores)
    fr = np.searchsorted(ss, taus, side="left") / len(ss)
    fa = 1.0 - np.searchsorted(uu, taus, side="left") / len(uu)
    safe = fa <= target_fa
    if safe.any():
        idx = np.where(safe)[0][np.argmin(fr[safe])]
        return float(taus[idx]), float(fr[idx]), float(fa[idx])
    return float(taus[np.argmin(np.abs(fa - target_fa))]), None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_cache", required=True)
    ap.add_argument("--k_features", required=True)
    ap.add_argument("--k_pool_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--scores_out", required=True)
    ap.add_argument("--failures_out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t_start = time.time()
    cache = np.load(args.stream_cache, allow_pickle=False)
    kfeat = np.load(args.k_features, allow_pickle=False)
    krows = list(csv.DictReader(open(args.k_pool_csv, encoding="utf-8")))
    assert [r["path"] for r in krows] == list(kfeat["paths"]), "K pool order mismatch"

    labels = cache["labels"]
    logits = cache["logits"].astype(np.float64)
    raw = cache["raw_cls"].astype(np.float32)
    comp = cache["comp_cls"].astype(np.float32)
    max_cos = cache["max_cos"].astype(np.float64)
    paths = cache["paths"]

    is_s = labels >= 0
    is_u = labels == -1
    pos = np.arange(len(labels))
    is_cal = (pos % 5) == 0

    s_eval, u_eval = is_s & ~is_cal, is_u & ~is_cal
    s_cal, u_cal = is_s & is_cal, is_u & is_cal
    print(f"S total={is_s.sum()} (eval={s_eval.sum()}, cal={s_cal.sum()}); "
          f"U total={is_u.sum()} (eval={u_eval.sum()}, cal={u_cal.sum()})")

    known_acc_s = float((cache["preds"][is_s] == labels[is_s]).mean())

    # ---- K fit / K cal masks aligned to k pool ----
    k_split = np.array([r["split"] for r in krows])
    k_fit, k_cal_mask = k_split == "k_fit", k_split == "k_cal"
    k_lab = kfeat["labels"]
    k_raw, k_comp = kfeat["raw_cls"], kfeat["comp_cls"]
    n_cls = int(k_lab.max()) + 1
    print(f"K fit={k_fit.sum()} cal={k_cal_mask.sum()} classes={n_cls}")

    # ---- head prototypes for D3a ----
    from robustbench.utils import load_model
    from robustbench.model_zoo.enums import ThreatModel
    base = load_model("Standard_VITB", "./ckpt", "imagenet", ThreatModel.corruptions)
    head_w = base.head.weight.detach().float().cpu().numpy().astype(np.float64)

    scores = {}

    # ---- D0: native DOCO scores (higher = known) ----
    def softmax(x):
        m = x.max(axis=1, keepdims=True)
        e = np.exp(x - m)
        return e / e.sum(axis=1, keepdims=True)

    p = softmax(logits)
    ent = (p * np.log(np.maximum(p, 1e-12))).sum(axis=1)  # negative entropy
    scores["D0_energy"] = (np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1))
                           + logits.max(axis=1))
    scores["D0_msp"] = p.max(axis=1)
    scores["D0_ent"] = ent
    scores["D0_mls"] = logits.max(axis=1)
    scores["D0_routing"] = max_cos

    # ---- D1: raw-feature learners ----
    t0 = time.time()
    means_raw = fit_ncm(k_raw[k_fit], k_lab[k_fit], n_cls)
    t_fit = time.time() - t0
    t0 = time.time()
    scores["D1_ncm_raw"] = ncm_score(raw, means_raw)
    t_score = time.time() - t0
    runtime = {"D1_ncm_raw": (t_fit, t_score)}

    t0 = time.time()
    ananc_raw = AnaNC(D=5000, reg=1e2, seed=1, device=torch.device(args.device))
    ananc_raw.update(k_raw[k_fit].astype(np.float32), k_lab[k_fit].astype(np.int64))
    t_fit = time.time() - t0
    t0 = time.time()
    scores["D1_ananc_raw"] = ananc_raw.score(raw.astype(np.float32))
    t_score = time.time() - t0
    runtime["D1_ananc_raw"] = (t_fit, t_score)

    # ---- D2: compensated-feature learners ----
    t0 = time.time()
    means_comp = fit_ncm(k_comp[k_fit], k_lab[k_fit], n_cls)
    t_fit = time.time() - t0
    t0 = time.time()
    scores["D2_ncm_comp"] = ncm_score(comp, means_comp)
    t_score = time.time() - t0
    runtime["D2_ncm_comp"] = (t_fit, t_score)

    t0 = time.time()
    ananc_comp = AnaNC(D=5000, reg=1e2, seed=1, device=torch.device(args.device))
    ananc_comp.update(k_comp[k_fit].astype(np.float32), k_lab[k_fit].astype(np.int64))
    t_fit = time.time() - t0
    t0 = time.time()
    scores["D2_ananc_comp"] = ananc_comp.score(comp.astype(np.float32))
    t_score = time.time() - t0
    runtime["D2_ananc_comp"] = (t_fit, t_score)

    # ---- D3: response-to-compensation probes ----
    cos_raw_head = normalize(raw.astype(np.float64)) @ normalize(head_w).T
    scores["D3a_delta_routing"] = max_cos - cos_raw_head.max(axis=1)
    scores["D3b_delta_ananc"] = scores["D2_ananc_comp"] - scores["D1_ananc_raw"]
    runtime["D3a_delta_routing"] = (0.0, 0.0)
    runtime["D3b_delta_ananc"] = (0.0, 0.0)

    # ---- metrics ----
    from sklearn.metrics import roc_auc_score, roc_curve
    from scipy.interpolate import interp1d

    def fpr95(si, su):
        y = np.concatenate([np.ones(len(si)), np.zeros(len(su))])
        s = np.concatenate([si, su])
        fpr, tpr, _ = roc_curve(y, s)
        if tpr.max() < 0.95:
            return 1.0
        return float(interp1d(tpr, fpr, fill_value="extrapolate")(0.95))

    rows = []
    for name, sc in scores.items():
        se, ue = sc[s_eval], sc[u_eval]
        sc_cal_u, sc_cal_s = sc[u_cal], sc[s_cal]
        tau, fa_cal = dev_calibrated_operating_point(sc_cal_s, sc_cal_u, 0.05)
        fr_eval = float((se < tau).mean())
        fa_eval = float((ue >= tau).mean())
        tau_full, fr_full, fa_full = full_sweep_operating_point(se, ue, 0.05)
        auroc = float(roc_auc_score(
            np.concatenate([np.ones(len(se)), np.zeros(len(ue))]),
            np.concatenate([se, ue])))
        rf = runtime.get(name, (float("nan"), float("nan")))
        rows.append({
            "method": name,
            "auroc_su_eval": round(auroc, 6),
            "fpr95_su_eval": round(fpr95(se, ue), 6),
            "fr_s_at_fa_u5_devcal": round(fr_eval, 6),
            "fa_u_eval_at_devcal": round(fa_eval, 6),
            "devcal_tau": round(float(tau), 6),
            "fr_s_at_fa_u5_fullsweep": None if fr_full is None else round(fr_full, 6),
            "known_acc_s": round(known_acc_s, 6),
            "fit_s": round(rf[0], 2),
            "score_s": round(rf[1], 2),
        })
        print(rows[-1])

    # K-cal sanity: AUROC of each resolver on K-cal (known) vs U-eval
    print("\nK-cal vs U-eval sanity AUROC:")
    sanity = {}
    kcal_scores = {
        "D1_ncm_raw": ncm_score(k_raw[k_cal_mask], means_raw),
        "D1_ananc_raw": ananc_raw.score(k_raw[k_cal_mask].astype(np.float32)),
        "D2_ncm_comp": ncm_score(k_comp[k_cal_mask], means_comp),
        "D2_ananc_comp": ananc_comp.score(k_comp[k_cal_mask].astype(np.float32)),
    }
    for name, kc in kcal_scores.items():
        ue = scores[name][u_eval]
        auroc = float(roc_auc_score(
            np.concatenate([np.ones(len(kc)), np.zeros(len(ue))]),
            np.concatenate([kc, ue])))
        sanity[name] = auroc
        print(f"  {name}: {auroc:.4f}")

    fieldnames = list(rows[0].keys())
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    np.savez_compressed(args.scores_out, **scores,
                        s_eval=s_eval, u_eval=u_eval, s_cal=s_cal, u_cal=u_cal)

    # ---- failure examples for primary methods ----
    if args.failures_out:
        fail_rows = []
        for name in ["D0_energy", "D0_routing", "D1_ananc_raw",
                     "D2_ananc_comp", "D3a_delta_routing", "D3b_delta_ananc"]:
            sc = scores[name]
            se_idx = np.where(s_eval)[0]
            ue_idx = np.where(u_eval)[0]
            order_s = se_idx[np.argsort(sc[se_idx])][:5]
            order_u = ue_idx[np.argsort(-sc[ue_idx])][:5]
            for i in order_s:
                fail_rows.append({
                    "method": name, "failure_type": "shifted_known_low_score",
                    "path": str(paths[i]), "score": round(float(sc[i]), 6),
                    "true_label": int(labels[i]), "pred": int(cache["preds"][i]),
                })
            for i in order_u:
                fail_rows.append({
                    "method": name, "failure_type": "unknown_high_score",
                    "path": str(paths[i]), "score": round(float(sc[i]), 6),
                    "true_label": -1, "pred": int(cache["preds"][i]),
                })
        with open(args.failures_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["method", "failure_type", "path",
                                              "score", "true_label", "pred"])
            w.writeheader()
            w.writerows(fail_rows)

    summary = {
        "known_acc_s": known_acc_s,
        "n_s_eval": int(s_eval.sum()), "n_u_eval": int(u_eval.sum()),
        "n_s_cal": int(s_cal.sum()), "n_u_cal": int(u_cal.sum()),
        "kcal_sanity_auroc": sanity,
        "wall_s": round(time.time() - t_start, 1),
    }
    print(json.dumps(summary, indent=2))
    Path(args.out_csv).with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

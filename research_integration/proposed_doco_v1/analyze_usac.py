"""Analysis for the first frozen M2 (DOCO-USAC) full-cell evaluation.

Metric definitions mirror imagenet/octta_metrics.py:134-228 exactly (same as
doco_component_audit/causal_update_diagnostic/analyze_causal_update.py):
  acc over known samples (label>=0 & label<1000);
  AUROC with positive=known, scores {-entropy, energy=logsumexp};
  H = 2*acc*auc/(acc+auc).

Control = certified M0 cache gateD_stream_cache.npz. M0 prompt trajectory =
CONTROL_replay_gaussian update_trace (certified bitwise-equal to gateD).

Frozen five-gate contract (implementation_and_ablation_plan.md §6), evaluated
in order; brightness/M1/M3 portions are explicitly marked pending because this
task evaluates only the first frozen full cell (gaussian M2).
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(r"C:\Users\s2\cl try\DOCO")
DIAG = REPO / "research_integration" / "doco_component_audit" / "causal_update_diagnostic"
USAC_DIR = REPO / "research_integration" / "proposed_doco_v1"
RUN_DIR = USAC_DIR / "runs" / "M2_gaussian"
GATED_CACHE = REPO / "research_integration" / "cache" / "gateD_stream_cache.npz"
GATED_PROMPTS = REPO / "research_integration" / "cache" / "gateD_final_prompts.npy"
GATED_STATE = REPO / "research_integration" / "logs" / "gateD_full" / "state.json"
M0_TRAJ = DIAG / "runs" / "CONTROL_replay_gaussian" / "update_trace.npz"
M0_STATE = DIAG / "runs" / "CONTROL_replay_gaussian" / "state.json"
NUM_CLASSES = 1000
METRIC_KEYS = ("acc", "auc_energy", "auc_entropy", "h_energy", "h_entropy")
FROZEN = {
    "safety": {"d_acc_min_pt": -1.5, "d_auc_energy_min_pt": -0.5},
    "efficacy_gaussian": {"d_auc_energy_min_pt": 1.0, "d_h_energy_min_pt": 0.5},
    "efficacy_brightness_directional": {"d_auc_energy_min_pt": 0.5},
    "inert_min_departure": 0.05,
    "baseline_beating_min_pt": 0.5,
    "oracle_envelope_gaussian": {"d_auc_energy_pt": 2.53, "d_h_energy_pt": 0.45,
                                 "d_acc_pt": -1.02},
}


def metrics_from_logits(logits, labels):
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    known = (labels >= 0) & (labels < NUM_CLASSES)
    acc = float((logits[known].argmax(1) == labels[known]).mean())
    logp = logits - logits.max(1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(1, keepdims=True))
    p = np.exp(logp)
    ent = -(p * logp).sum(1)
    score_ent = -ent
    energy = np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1)) + logits.max(1)
    y = known.astype(int)
    auc_ent = float(roc_auc_score(y, score_ent))
    auc_en = float(roc_auc_score(y, energy))
    h_en = 2 * acc * auc_en / (acc + auc_en) if (acc + auc_en) > 1e-8 else 0.0
    h_ent = 2 * acc * auc_ent / (acc + auc_ent) if (acc + auc_ent) > 1e-8 else 0.0
    return {"n": int(labels.shape[0]), "n_known": int(known.sum()),
            "acc": acc, "auc_energy": auc_en, "auc_entropy": auc_ent,
            "h_energy": h_en, "h_entropy": h_ent}


def pt(x):
    return round(x * 100, 4)


def main():
    raw = {"integrity": {}, "metrics": {}, "actions": {}, "trajectory": {},
           "mask_divergence": {}, "resources": {}, "gates": {}}

    g = np.load(GATED_CACHE, allow_pickle=True)
    u = np.load(RUN_DIR / "cache.npz", allow_pickle=True)
    s_u = json.loads((RUN_DIR / "state.json").read_text(encoding="utf-8"))
    s_g = json.loads(GATED_STATE.read_text(encoding="utf-8"))
    s_m0 = json.loads(M0_STATE.read_text(encoding="utf-8"))
    tr = np.load(RUN_DIR / "usac_trace.npz", allow_pickle=True)
    mt = np.load(RUN_DIR / "mask_trace.npz", allow_pickle=True)
    fp = np.load(RUN_DIR / "final_prompt.npz", allow_pickle=True)["prompt"]
    traj_m0 = np.load(M0_TRAJ, allow_pickle=True)
    p_m0_final = np.load(GATED_PROMPTS)

    # ---- integrity ----
    integ = {
        "n_samples": [int(len(g["logits"])), int(len(u["logits"]))],
        "labels_exact_vs_gateD": bool((u["labels"] == g["labels"]).all()),
        "paths_exact_vs_gateD": bool((u["paths"] == g["paths"]).all()),
        "train_info_sha_usac": s_u["train_info_sha256"],
        "train_info_sha_m0": s_m0["train_info"]["sha256"],
        "train_info_sha_eq": s_u["train_info_sha256"] == s_m0["train_info"]["sha256"],
        "target_labels_used_by_controller": s_u["target_labels_used_by_controller"],
        "alignment": {
            "n_checks": len(s_u["alignment_checks"]),
            "max_abs_diff": max((a["max_abs_diff"] for a in s_u["alignment_checks"]),
                                default=0.0),
            "all_argmax_equal": all(a["argmax_equal"] for a in s_u["alignment_checks"]),
        },
        "batches": [int(len(g["logits"])) // 64, int(s_u["batches"])],
    }
    assert integ["n_samples"][0] == integ["n_samples"][1] == 9984
    assert integ["labels_exact_vs_gateD"] and integ["paths_exact_vs_gateD"]
    assert integ["train_info_sha_eq"]
    assert not integ["target_labels_used_by_controller"]
    raw["integrity"] = integ

    # ---- metrics and exact deltas vs certified M0 ----
    m_g = metrics_from_logits(g["logits"], g["labels"])
    m_u = metrics_from_logits(u["logits"], u["labels"])
    row_g = {"run": "gateD_M0", **{f"{k}_pct": pt(m_g[k]) for k in METRIC_KEYS},
             "n": m_g["n"], "n_known": m_g["n_known"]}
    row_u = {"run": "M2_USAC", **{f"{k}_pct": pt(m_u[k]) for k in METRIC_KEYS},
             "n": m_u["n"], "n_known": m_u["n_known"],
             **{f"d_{k}_pt": round(pt(m_u[k]) - pt(m_g[k]), 4) for k in METRIC_KEYS},
             "pred_flips_vs_M0": int((u["preds"] != g["preds"]).sum())}
    raw["metrics"] = {"gateD_M0": row_g, "M2_USAC": row_u}

    # ---- controller actions / failure categories / guards ----
    actions = [str(a) for a in tr["action"]]
    reasons = [str(r) for r in tr["reason"]]
    n_ref = len(actions)
    counts = Counter(actions)
    reason_counts = Counter(reasons)
    abstain_reasons = Counter(r for a, r in zip(actions, reasons) if a == "ABSTAIN")
    departure = 1.0 - counts.get("NATIVE_STEP", 0) / max(n_ref, 1)
    raw["actions"] = {
        "n_refine_batches": n_ref,
        "counts": {k: counts.get(k, 0) for k in ("NATIVE_STEP", "STRICT_STEP", "ABSTAIN")},
        "fractions": {k: round(counts.get(k, 0) / max(n_ref, 1), 6)
                      for k in ("NATIVE_STEP", "STRICT_STEP", "ABSTAIN")},
        "departure_rate": round(departure, 6),
        "reason_counts": dict(reason_counts),
        "abstain_reason_counts": dict(abstain_reasons),
        "s1_fired": int(np.asarray(tr["s1_fired"]).sum()),
        "s2_fired": int(np.asarray(tr["s2_fired"]).sum()),
        "agreement_mean": round(float(np.nanmean(tr["agreement"])), 6),
        "agreement_median": round(float(np.nanmedian(tr["agreement"])), 6),
        "transfer_means": {k: round(float(np.nanmean(tr[k])), 6)
                           for k in ("d_nn", "d_ns", "d_ne", "d_ss", "d_sn")},
        "sizes_mean": {k: round(float(np.mean(tr[k])), 3)
                       for k in ("n_strict", "n_native", "n_expanded")},
    }

    # ---- prompt trajectory divergence (USAC vs certified M0 replay) ----
    pre_u, post_u, dl_u = tr["pre_prompt_l2"], tr["post_prompt_l2"], tr["delta_l2"]
    b_u = np.asarray(tr["batches"]).astype(int)
    m0b = np.asarray(traj_m0["batches"]).astype(int)
    sel = np.isin(b_u, m0b)
    pre_m = traj_m0["pre_prompt_l2"][np.searchsorted(m0b, b_u[sel])]
    post_m = traj_m0["post_prompt_l2"][np.searchsorted(m0b, b_u[sel])]
    dl_m = traj_m0["delta_l2"][np.searchsorted(m0b, b_u[sel])]
    dl_u_s = dl_u[sel]
    p_usac = fp.reshape(-1).astype(np.float64)
    p_m0f = p_m0_final.reshape(-1).astype(np.float64)
    cos = float(p_usac @ p_m0f / (np.linalg.norm(p_usac) * np.linalg.norm(p_m0f)))
    raw["trajectory"] = {
        "n_batches_compared": int(sel.sum()),
        "final_prompt_l2": {"M0": round(float(np.linalg.norm(p_m0f)), 4),
                            "USAC": round(float(np.linalg.norm(p_usac)), 4)},
        "final_prompt_rel_dist": round(
            float(np.linalg.norm(p_usac - p_m0f) / np.linalg.norm(p_m0f)), 6),
        "final_prompt_cosine": round(cos, 6),
        "step_norm_mean": {"M0_refine": round(float(dl_m.mean()), 4),
                           "USAC": round(float(dl_u_s.mean()), 4)},
        "step_norm_abs_divergence_mean": round(float(np.abs(dl_u_s - dl_m).mean()), 4),
        "step_norm_corr": round(float(np.corrcoef(dl_u_s, dl_m)[0, 1]), 6),
        "post_l2_final": {"M0": round(float(post_m[-1]), 4),
                          "USAC": round(float(post_u[sel][-1]), 4)},
        "post_l2_max_abs_divergence": round(float(np.abs(post_u[sel] - post_m).max()), 4),
        "note": "M0 trajectory = CONTROL_replay_gaussian (certified bitwise-equal to gateD)",
    }

    # ---- native-mask divergence (descriptive downstream effect, not a gate) ----
    nat_flat = mt["native"].reshape(-1)
    g_flat = np.asarray(g["id_mask"]).astype(bool)
    n = min(len(nat_flat), len(g_flat))
    per_batch = (mt["native"].reshape(mt["native"].shape[0], -1)
                 == g_flat.reshape(156, -1)[: mt["native"].shape[0]]).mean(1) * 100
    raw["mask_divergence"] = {
        "agree_pct": round(float((nat_flat[:n] == g_flat[:n]).mean() * 100), 4),
        "flipped": int((nat_flat[:n] != g_flat[:n]).sum()),
        "per_batch_agree_min_pct": round(float(per_batch.min()), 4),
        "per_batch_agree_median_pct": round(float(np.median(per_batch)), 4),
        "note": "descendant of prompt divergence; routing rule itself unchanged",
    }

    # ---- resources ----
    raw["resources"] = {
        "USAC": {"run_s": round(s_u["run_s"], 2), "build_s": round(s_u["build_s"], 2),
                 "peak_mib": round(s_u["peak_mib"], 2)},
        "M0_gateD": {"run_s": round(s_g["run_s"], 2),
                     "peak_mib": round(s_g["peak_mib"], 2)},
        "runtime_ratio": round(s_u["run_s"] / s_g["run_s"], 4),
        "step_counts": s_u["step_counts"],
    }

    # ---- frozen five-gate contract (gaussian-applicable portion) ----
    d_acc = row_u["d_acc_pt"]
    d_ae = row_u["d_auc_energy_pt"]
    d_he = row_u["d_h_energy_pt"]
    g1 = True  # smoke PASS certified in smoke_test_report.md
    g2 = d_acc >= FROZEN["safety"]["d_acc_min_pt"] and d_ae >= FROZEN["safety"]["d_auc_energy_min_pt"]
    g3 = (d_ae >= FROZEN["efficacy_gaussian"]["d_auc_energy_min_pt"]
          or d_he >= FROZEN["efficacy_gaussian"]["d_h_energy_min_pt"])
    g4 = departure >= FROZEN["inert_min_departure"]
    oracle = FROZEN["oracle_envelope_gaussian"]
    if not g1:
        decision, why = "NO-GO", "smoke gate failed (should be impossible here)"
    elif not g2:
        decision, why = "NO-GO", "safety gate failed on gaussian: M2 harmful"
    elif not g3:
        decision, why = "NO-GO", "efficacy gate failed on gaussian: null result"
    elif not g4:
        decision, why = "INCONCLUSIVE", "inert controller: departure < 5%; metric movement not attributable"
    else:
        decision, why = ("GO", "all gaussian-applicable gates passed; frozen contract "
                        "permits continuation to brightness + M1/M3 (novelty claim still pending)")
    raw["gates"] = {
        "frozen_thresholds": FROZEN,
        "g1_smoke": {"passed": g1},
        "g2_safety_gaussian": {"passed": bool(g2), "d_acc_pt": d_acc, "d_auc_energy_pt": d_ae,
                               "brightness_cell": "pending_not_run_in_this_task"},
        "g3_efficacy_gaussian": {"passed": bool(g3), "d_auc_energy_pt": d_ae,
                                 "d_h_energy_pt": d_he,
                                 "brightness_directional": "pending_not_run_in_this_task",
                                 "oracle_gap_fraction_auc_energy": (
                                     round(d_ae / oracle["d_auc_energy_pt"], 4) if d_ae > 0 else 0.0)},
        "g4_inert_controller": {"passed": bool(g4), "departure_rate": round(departure, 6)},
        "g5_baseline_beating": {"passed": None,
                                "note": "M1/M3 not run in this task; pending"},
        "decision": decision,
        "reason": why,
        "stop_rule": "first failed applicable gate; no brightness/M1/M3/ablations launched here",
    }

    # ---- outputs ----
    with open(USAC_DIR / "usac_gaussian_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in (row_g, row_u) for k in r}))
        w.writeheader()
        w.writerows([row_g, row_u])
    (USAC_DIR / "usac_gaussian_analysis_raw.json").write_text(
        json.dumps(raw, indent=2), encoding="utf-8")
    (USAC_DIR / "usac_gaussian_gates.json").write_text(
        json.dumps(raw["gates"], indent=2), encoding="utf-8")
    print(json.dumps({"metrics": raw["metrics"], "actions": raw["actions"],
                      "trajectory": raw["trajectory"], "resources": raw["resources"],
                      "gates": raw["gates"]}, indent=2))


if __name__ == "__main__":
    main()

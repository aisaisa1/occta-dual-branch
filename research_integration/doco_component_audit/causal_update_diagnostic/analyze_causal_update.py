"""Analysis for the matched causal prompt-update diagnostic (R1 + R2 + gates).

Metric definitions mirror imagenet/octta_metrics.py:134-228 exactly:
  acc over known samples (label>=0 & label<1000);
  AUROC with positive=known, scores {-entropy (as -H), energy=logsumexp};
  H = 2*acc*auc/(acc+auc).

Readouts (frozen in protocol_frozen_v2.json):
  R1  UORACLE vs gateD merged native outputs (total effect).
  R2  fixed probe (625 samples, positions [0,38,77,116,155]) UORACLE vs
      CONTROL replay; validity gate vs gateD via CONTROL replay equivalence.
  R2  pre/post paired true-class margins (immediate vs accumulated).
Decision gates evaluated exactly as frozen; mask divergence descriptive only.

Outputs: causal_update_results.csv, probe_results.csv, margins.csv,
analysis_raw.json.
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

DIAG_DIR = Path(__file__).resolve().parent
REPO = Path(r"C:\Users\s2\cl try\DOCO")
CACHE = REPO / "research_integration" / "cache"
RUNS = DIAG_DIR / "runs"
GATED_STATE = REPO / "research_integration" / "logs" / "gateD_full" / "state.json"
FREEZE = json.loads((DIAG_DIR / "protocol_frozen_v2.json").read_text(encoding="utf-8"))
NUM_CLASSES = 1000
METRIC_KEYS = ("acc", "auc_energy", "auc_entropy", "h_energy", "h_entropy")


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
    return {
        "n": int(labels.shape[0]), "n_known": int(known.sum()),
        "acc": acc, "auc_energy": auc_en, "auc_entropy": auc_ent,
        "h_energy": h_en, "h_entropy": h_ent,
    }


def pt(x):
    return round(x * 100, 4)


def row_for(name, kind, logits, labels, id_mask=None, control=None):
    m = metrics_from_logits(logits, labels)
    row = {
        "run": name, "kind": kind,
        "n": m["n"], "n_known": m["n_known"],
        **{f"{k}_pct": pt(m[k]) for k in METRIC_KEYS},
    }
    if id_mask is not None:
        labels_a = np.asarray(labels)
        idm = np.asarray(id_mask).astype(bool)
        s = labels_a >= 0
        u = ~s
        admitted = int(idm.sum())
        row["admitted_pct"] = round(float(idm.mean() * 100), 4)
        row["purity_pct"] = round(float((idm & s).sum() / max(admitted, 1) * 100), 4)
        row["fr_s_pct"] = round(float((~idm & s).sum() / max(s.sum(), 1) * 100), 4)
        row["fa_u_pct"] = round(float((idm & u).sum() / max(u.sum(), 1) * 100), 4)
    if control is not None:
        for k in METRIC_KEYS:
            row[f"d_{k}_pt"] = round(pt(m[k]) - control[f"{k}_pct"], 4)
    return row


def true_class_margin(logits, labels):
    """Paired mean true-class margin on known samples: logit[y] - max_{j!=y}."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    known = (labels >= 0) & (labels < NUM_CLASSES)
    lg = logits[known]
    y = labels[known]
    m_y = lg[np.arange(len(y)), y]
    lg_other = lg.copy()
    lg_other[np.arange(len(y)), y] = -np.inf
    return float((m_y - lg_other.max(1)).mean()), int(known.sum())


def main():
    raw = {"integrity": {}, "r1": {}, "r2": {}, "margins": {},
           "update_trace": {}, "divergence": {}, "gates": {}}

    # ---- load artifacts ----
    g = np.load(CACHE / "gateD_stream_cache.npz", allow_pickle=True)
    uo = np.load(RUNS / "UORACLE_gaussian" / "cache.npz", allow_pickle=True)
    ctl = np.load(RUNS / "CONTROL_replay_gaussian" / "cache.npz", allow_pickle=True)
    s_uo = json.loads((RUNS / "UORACLE_gaussian" / "state.json").read_text())
    s_ctl = json.loads((RUNS / "CONTROL_replay_gaussian" / "state.json").read_text())
    s_g = json.loads(GATED_STATE.read_text())
    mt_uo = np.load(RUNS / "UORACLE_gaussian" / "mask_trace.npz", allow_pickle=True)
    mt_ctl = np.load(RUNS / "CONTROL_replay_gaussian" / "mask_trace.npz", allow_pickle=True)
    ut_uo = np.load(RUNS / "UORACLE_gaussian" / "update_trace.npz", allow_pickle=True)
    pr_uo = np.load(RUNS / "UORACLE_gaussian" / "probe.npz", allow_pickle=True)
    pr_ctl = np.load(RUNS / "CONTROL_replay_gaussian" / "probe.npz", allow_pickle=True)

    # ---- integrity / control validity ----
    integ = {
        "paths_ctl_eq_gateD": bool((ctl["paths"] == g["paths"]).all()),
        "labels_ctl_eq_gateD": bool((ctl["labels"] == g["labels"]).all()),
        "id_mask_ctl_eq_gateD": bool((ctl["id_mask"] == g["id_mask"]).all()),
        "preds_ctl_eq_gateD": bool((ctl["preds"] == g["preds"]).all()),
        "logits_ctl_vs_gateD_max_abs_diff": float(np.abs(ctl["logits"] - g["logits"]).max()),
        "paths_uo_eq_ctl": bool((uo["paths"] == ctl["paths"]).all()),
        "labels_uo_eq_ctl": bool((uo["labels"] == ctl["labels"]).all()),
        "n_samples": [int(len(g["logits"])), int(len(ctl["logits"])), int(len(uo["logits"]))],
        "train_info_sha_uo": s_uo["train_info"]["sha256"],
        "train_info_sha_ctl": s_ctl["train_info"]["sha256"],
        "train_info_sha_eq": s_uo["train_info"]["sha256"] == s_ctl["train_info"]["sha256"],
        "b0_native_scores_bitwise_eq": bool((mt_uo["scores"][0] == mt_ctl["scores"][0]).all()),
        "b0_native_mask_eq": bool((mt_uo["native"][0] == mt_ctl["native"][0]).all()),
        "b0_native_scores_eq_gateD": None,
        "final_prompt_l2": {
            "gateD": float(s_g["state"]["prompts_l2"]),
            "CONTROL": float(s_ctl["state"]["prompts_l2"]),
            "UORACLE": float(s_uo["state"]["prompts_l2"]),
        },
        "alignment_checks": {
            "uo_n": len(s_uo["alignment_checks"]),
            "uo_max_abs_diff": max(a["max_abs_diff"] for a in s_uo["alignment_checks"]),
            "uo_all_argmax_equal": all(a["argmax_equal"] for a in s_uo["alignment_checks"]),
            "ctl_n": len(s_ctl["alignment_checks"]),
            "ctl_max_abs_diff": max(a["max_abs_diff"] for a in s_ctl["alignment_checks"]),
        },
    }
    integ["final_prompt_l2"]["ctl_rel_delta_vs_gateD"] = (
        abs(integ["final_prompt_l2"]["CONTROL"] - integ["final_prompt_l2"]["gateD"])
        / integ["final_prompt_l2"]["gateD"])
    raw["integrity"] = integ

    # ---- R1: merged native outputs, UORACLE vs gateD ----
    row_g = row_for("gateD", "control_existing", g["logits"], g["labels"], g["id_mask"])
    row_ctl = row_for("CONTROL_replay", "inert_replay", ctl["logits"], ctl["labels"],
                      ctl["id_mask"], control=row_g)
    row_uo = row_for("UORACLE", "oracle_update_set", uo["logits"], uo["labels"],
                     uo["id_mask"], control=row_g)
    row_uo["pred_flips_vs_gateD"] = int((uo["preds"] != g["preds"]).sum())
    row_ctl["pred_flips_vs_gateD"] = int((ctl["preds"] != g["preds"]).sum())
    raw["r1"] = {"gateD": row_g, "CONTROL_replay": row_ctl, "UORACLE": row_uo}

    # ---- descriptive: native-mask divergence (NOT a gate) ----
    native_flat = mt_uo["native"].reshape(-1)
    native_ctl_flat = mt_ctl["native"].reshape(-1)
    n = min(len(native_flat), len(native_ctl_flat))
    per_batch = (mt_uo["native"] == mt_ctl["native"]).mean(1) * 100
    raw["divergence"] = {
        "uo_vs_control_native_agree_pct": round(float((native_flat[:n] == native_ctl_flat[:n]).mean() * 100), 4),
        "uo_vs_control_flipped": int((native_flat[:n] != native_ctl_flat[:n]).sum()),
        "per_batch_agree_pct_min": round(float(per_batch.min()), 4),
        "per_batch_agree_pct_median": round(float(np.median(per_batch)), 4),
        "n_batches_below_99_9": int((per_batch < 99.9).sum()),
        "note": "descendant/mediated effect of the intervention; not an equivalence criterion",
    }

    # ---- update-trace summary (treatment actually delivered) ----
    raw["update_trace"] = {
        "n_batches": int(len(ut_uo["batches"])),
        "n_update_mean": round(float(ut_uo["n_update"].mean()), 3),
        "n_native_mean": round(float(ut_uo["n_native"].mean()), 3),
        "n_both_mean": round(float(ut_uo["n_both"].mean()), 3),
        "n_update_only_mean": round(float(ut_uo["n_update_only"].mean()), 3),
        "n_native_only_mean": round(float(ut_uo["n_native_only"].mean()), 3),
        "pct_batches_n_update_ne_n_native": round(
            float((ut_uo["n_update"] != ut_uo["n_native"]).mean() * 100), 4),
        "loss_raw_mean": round(float(ut_uo["loss_raw"].mean()), 6),
        "loss_adapt_mean": round(float(ut_uo["loss_adapt"].mean()), 6),
        "delta_l2_mean": round(float(ut_uo["delta_l2"].mean()), 6),
        "stat_adapt_mean": round(float(ut_uo["stat_adapt"].mean()), 6),
        "reg_adapt_mean": round(float(ut_uo["reg_adapt"].mean()), 6),
        "final_delta_l2": round(float(ut_uo["delta_l2"][-1]), 6),
    }

    # ---- R2: control-replay equivalence (validity gate) ----
    th = FREEZE["readouts"]["r2_fixed_probe"]
    eq = {
        "paths_exact": integ["paths_ctl_eq_gateD"],
        "labels_exact": integ["labels_ctl_eq_gateD"],
        "pred_agree_pct": round(float((ctl["preds"] == g["preds"]).mean() * 100), 4),
        "metric_abs_deltas_pt": {k: abs(row_ctl[f"d_{k}_pt"]) for k in METRIC_KEYS},
        "final_prompt_l2_rel_delta": integ["final_prompt_l2"]["ctl_rel_delta_vs_gateD"],
    }
    # probe stream identity across arms
    eq["probe_indices_exact"] = bool((pr_uo["probe_indices"] == pr_ctl["probe_indices"]).all())
    eq["probe_labels_exact"] = bool((pr_uo["probe_labels"] == pr_ctl["probe_labels"]).all())
    eq["probe_paths_exact"] = bool((pr_uo["probe_paths"] == pr_ctl["probe_paths"]).all())
    eq["probe_pre_prompt_sha_pos0_eq"] = bool(pr_uo["pre_prompt_sha"][0] == pr_ctl["pre_prompt_sha"][0])
    eq["live_prompt_unmutated_all"] = bool(
        (pr_uo["live_before_sha"] == pr_uo["live_after_sha"]).all()
        and (pr_ctl["live_before_sha"] == pr_ctl["live_after_sha"]).all())
    eq["passed"] = bool(
        eq["paths_exact"] and eq["labels_exact"] and eq["probe_indices_exact"]
        and eq["probe_labels_exact"] and eq["probe_paths_exact"]
        and eq["pred_agree_pct"] >= 99.0
        and all(v <= 0.5 for v in eq["metric_abs_deltas_pt"].values())
        and eq["final_prompt_l2_rel_delta"] <= 0.001
        and eq["probe_pre_prompt_sha_pos0_eq"] and eq["live_prompt_unmutated_all"])
    raw["r2"]["validity"] = eq

    # ---- R2: probe metrics per position ----
    positions = [int(p) for p in pr_uo["positions"]]
    probe_rows = []
    probe_ctl_by_pos, probe_uo_by_pos = {}, {}
    for i, pos in enumerate(positions):
        mu = metrics_from_logits(pr_uo["post_logits"][i], pr_uo["probe_labels"])
        mc = metrics_from_logits(pr_ctl["post_logits"][i], pr_ctl["probe_labels"])
        ru = {f"{k}_pct": pt(mu[k]) for k in METRIC_KEYS}
        rc = {f"{k}_pct": pt(mc[k]) for k in METRIC_KEYS}
        probe_uo_by_pos[pos] = ru
        probe_ctl_by_pos[pos] = rc
        row = {
            "position_after_batch": pos,
            "n_probe": int(len(pr_uo["probe_labels"])), "n_known": mu["n_known"],
            **{f"uo_{k}": ru[f"{k}_pct"] for k in METRIC_KEYS},
            **{f"ctl_{k}": rc[f"{k}_pct"] for k in METRIC_KEYS},
            **{f"d_{k}_pt": round(ru[f"{k}_pct"] - rc[f"{k}_pct"], 4) for k in METRIC_KEYS},
            "uo_post_prompt_l2": float(pr_uo["post_prompt_l2"][i]),
            "ctl_post_prompt_l2": float(pr_ctl["post_prompt_l2"][i]),
            "pred_agree_uo_vs_ctl_pct": round(
                float((pr_uo["post_preds"][i] == pr_ctl["post_preds"][i]).mean() * 100), 4),
        }
        probe_rows.append(row)
    raw["r2"]["probe"] = probe_rows

    # final-position gates (frozen: same signed thresholds, position 155 only)
    fin = probe_rows[-1]
    cross_r2 = fin["d_h_energy_pt"] >= 1.0 or fin["d_auc_energy_pt"] >= 1.0
    neg_r2 = fin["d_h_energy_pt"] <= -1.0 or fin["d_auc_energy_pt"] <= -1.0
    raw["r2"]["final_position"] = {
        "position": fin["position_after_batch"],
        "d_h_energy_pt": fin["d_h_energy_pt"], "d_auc_energy_pt": fin["d_auc_energy_pt"],
        "d_acc_pt": fin["d_acc_pt"],
        "d_h_entropy_pt": fin["d_h_entropy_pt"], "d_auc_entropy_pt": fin["d_auc_entropy_pt"],
        "cross_r2": bool(cross_r2), "neg_r2": bool(neg_r2),
    }

    # ---- R2 margins: pre/post paired true-class margins ----
    margin_rows = []
    for i, pos in enumerate(positions):
        mu_pre, nk = true_class_margin(pr_uo["pre_logits"][i], pr_uo["probe_labels"])
        mu_post, _ = true_class_margin(pr_uo["post_logits"][i], pr_uo["probe_labels"])
        mc_pre, _ = true_class_margin(pr_ctl["pre_logits"][i], pr_ctl["probe_labels"])
        mc_post, _ = true_class_margin(pr_ctl["post_logits"][i], pr_ctl["probe_labels"])
        margin_rows.append({
            "position_after_batch": pos, "n_known": nk,
            "uo_pre_margin": round(mu_pre, 6), "uo_post_margin": round(mu_post, 6),
            "uo_immediate": round(mu_post - mu_pre, 6),
            "ctl_pre_margin": round(mc_pre, 6), "ctl_post_margin": round(mc_post, 6),
            "ctl_immediate": round(mc_post - mc_pre, 6),
            "post_delta_uo_minus_ctl": round(mu_post - mc_post, 6),
            "pre_delta_uo_minus_ctl": round(mu_pre - mc_pre, 6),
        })
    raw["margins"] = {"rows": margin_rows,
                      "uo_pre_sha_pos0": str(pr_uo["pre_prompt_sha"][0]),
                      "ctl_pre_sha_pos0": str(pr_ctl["pre_prompt_sha"][0])}

    # ---- frozen decision gates ----
    d_h = row_uo["d_h_energy_pt"]
    d_ae = row_uo["d_auc_energy_pt"]
    cross_r1 = d_h >= 1.0 or d_ae >= 1.0
    neg_r1 = d_h <= -1.0 or d_ae <= -1.0
    r2_valid = bool(eq["passed"])
    gates = {
        "r1": {"d_h_energy_pt": d_h, "d_auc_energy_pt": d_ae,
               "d_acc_pt": row_uo["d_acc_pt"],
               "d_h_entropy_pt": row_uo["d_h_entropy_pt"],
               "d_auc_entropy_pt": row_uo["d_auc_entropy_pt"],
               "cross_r1": bool(cross_r1), "neg_r1": bool(neg_r1)},
        "r2_valid": r2_valid,
    }
    if cross_r1:
        if not r2_valid:
            verdict = "INCONCLUSIVE"
            reason = "cross_R1 AND R2 invalid"
        elif neg_r2:
            verdict = "INCONCLUSIVE"
            reason = "cross_R1 AND neg_R2"
        else:
            verdict = "SUPPORTS_ADAPTATION_HARM"
            reason = "cross_R1 AND (cross_R2 OR (R2 valid AND NOT neg_R2))"
    else:
        if neg_r1 and cross_r2:
            verdict = "INCONCLUSIVE"
            reason = "neg_R1 AND cross_R2"
        else:
            verdict = "DOES_NOT_SUPPORT"
            reason = "NOT cross_R1" + (
                " (negative deltas = state harm from oracle update set)" if neg_r1 else "")
    gates["verdict"] = verdict
    gates["reason"] = reason
    raw["gates"] = gates

    # ---- write CSVs ----
    result_rows = [row_g, row_ctl, row_uo]
    keys = sorted({k for r in result_rows for k in r},
                  key=lambda k: (["run", "kind", "n", "n_known"].index(k)
                                 if k in ("run", "kind", "n", "n_known") else 100, k))
    with open(DIAG_DIR / "causal_update_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(result_rows)
    with open(DIAG_DIR / "probe_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(probe_rows[0].keys()))
        w.writeheader()
        w.writerows(probe_rows)
    with open(DIAG_DIR / "margins.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(margin_rows[0].keys()))
        w.writeheader()
        w.writerows(margin_rows)

    (DIAG_DIR / "analysis_raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    print(json.dumps({
        "R1_UORACLE_vs_gateD": {k: row_uo[k] for k in (
            "acc_pct", "auc_energy_pct", "auc_entropy_pct", "h_energy_pct", "h_entropy_pct",
            "d_acc_pt", "d_auc_energy_pt", "d_auc_entropy_pt", "d_h_energy_pt", "d_h_entropy_pt",
            "pred_flips_vs_gateD")},
        "R2_final": raw["r2"]["final_position"],
        "R2_valid": r2_valid,
        "divergence": raw["divergence"],
        "gates": gates,
    }, indent=2))


if __name__ == "__main__":
    main()

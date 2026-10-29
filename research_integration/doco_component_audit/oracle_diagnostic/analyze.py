"""Analysis for the oracle-routing diagnostic (Readout A + Readout B + gates).

Metric definitions mirror imagenet/octta_metrics.py:134-228 exactly:
  acc over known samples (label>=0 & label<1000);
  AUROC with positive=known, scores {-entropy (as -H), energy=logsumexp};
  H = 2*acc*auc/(acc+auc).

Outputs (written into the oracle_diagnostic dir):
  oracle_results.csv, branch_independent_probe.csv, analysis_raw.json
Gates are evaluated exactly as frozen in protocol_freeze.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

DIAG_DIR = Path(__file__).resolve().parent
REPO = Path(r"C:\Users\s2\cl try\DOCO")
CACHE = REPO / "research_integration" / "cache"
RUNS = DIAG_DIR / "runs"
FREEZE = json.loads((DIAG_DIR / "protocol_freeze.json").read_text(encoding="utf-8"))
NUM_CLASSES = 1000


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


def routing_stats(labels, id_mask):
    labels = np.asarray(labels)
    idm = np.asarray(id_mask).astype(bool)
    s = labels >= 0
    u = ~s
    admitted = idm.sum()
    return {
        "admitted_pct": float(idm.mean() * 100),
        "purity_pct": float((idm & s).sum() / max(admitted, 1) * 100),
        "fr_s_pct": float((~idm & s).sum() / max(s.sum(), 1) * 100),
        "fa_u_pct": float((idm & u).sum() / max(u.sum(), 1) * 100),
    }


def pt(x):
    return round(x * 100, 4)


def load_run(path: Path):
    z = np.load(path / "cache.npz", allow_pickle=True)
    return z


def row_for(name, cell, arm, kind, logits, labels, id_mask=None, control_metrics=None):
    m = metrics_from_logits(logits, labels)
    r = routing_stats(labels, id_mask) if id_mask is not None else {}
    row = {
        "run": name, "cell": cell, "arm": arm, "kind": kind,
        "n": m["n"], "n_known": m["n_known"],
        "acc_pct": pt(m["acc"]), "auc_energy_pct": pt(m["auc_energy"]),
        "auc_entropy_pct": pt(m["auc_entropy"]),
        "h_energy_pct": pt(m["h_energy"]), "h_entropy_pct": pt(m["h_entropy"]),
    }
    row.update({k: round(v, 4) for k, v in r.items()})
    if control_metrics is not None:
        row["d_acc_pt"] = round(row["acc_pct"] - control_metrics["acc_pct"], 4)
        row["d_auc_energy_pt"] = round(row["auc_energy_pct"] - control_metrics["auc_energy_pct"], 4)
        row["d_auc_entropy_pt"] = round(row["auc_entropy_pct"] - control_metrics["auc_entropy_pct"], 4)
        row["d_h_energy_pt"] = round(row["h_energy_pct"] - control_metrics["h_energy_pct"], 4)
        row["d_h_entropy_pt"] = round(row["h_entropy_pct"] - control_metrics["h_entropy_pct"], 4)
    return row


def probe_rows(run_name, cell, arm, probe_path: Path, control_probe):
    p = np.load(probe_path, allow_pickle=True)
    rows = []
    labels = p["probe_labels"]
    for i, pos in enumerate(p["positions"]):
        m = metrics_from_logits(p["logits"][i], labels)
        row = {
            "run": run_name, "cell": cell, "arm": arm, "position_after_batch": int(pos),
            "n_probe": int(labels.shape[0]), "n_known": int(m["n_known"]),
            "acc_pct": pt(m["acc"]), "auc_energy_pct": pt(m["auc_energy"]),
            "auc_entropy_pct": pt(m["auc_entropy"]), "h_energy_pct": pt(m["h_energy"]),
            "h_entropy_pct": pt(m["h_entropy"]),
            "probe_prompt_sha": str(p["probe_prompt_sha"][i]),
            "probe_prompt_l2": float(p["probe_prompt_l2"][i]),
            "live_prompt_unmutated": bool(p["live_before_sha"][i] == p["live_after_sha"][i]),
        }
        if control_probe is not None and int(pos) in control_probe:
            c = control_probe[int(pos)]
            row["pred_agree_vs_control_pct"] = round(
                float((p["preds"][i] == c["preds"]).mean() * 100), 4)
            row["logit_mae_vs_control"] = float(np.abs(p["logits"][i] - c["logits"]).mean())
            row["d_acc_vs_control_pt"] = round(row["acc_pct"] - c["acc"], 4)
            row["d_auc_energy_vs_control_pt"] = round(row["auc_energy_pct"] - c["auc_energy"], 4)
            row["d_h_energy_vs_control_pt"] = round(row["h_energy_pct"] - c["h_energy"], 4)
        rows.append(row)
    return rows


def load_control_probe(path: Path):
    if not path.exists():
        return None
    p = np.load(path, allow_pickle=True)
    out = {}
    for i, pos in enumerate(p["positions"]):
        m = metrics_from_logits(p["logits"][i], p["probe_labels"])
        out[int(pos)] = {
            "preds": p["preds"][i], "logits": p["logits"][i],
            "acc": pt(m["acc"]), "auc_energy": pt(m["auc_energy"]),
            "auc_entropy": pt(m["auc_entropy"]), "h_energy": pt(m["h_energy"]),
            "h_entropy": pt(m["h_entropy"]),
        }
    return out


def a0_equivalence(replay_dir: Path, control_cache: Path):
    a = np.load(replay_dir / "cache.npz", allow_pickle=True)
    c = np.load(control_cache, allow_pickle=True)
    n = min(len(a["labels"]), len(c["labels"]))
    mc = metrics_from_logits(c["logits"], c["labels"])
    ma = metrics_from_logits(a["logits"], a["labels"])
    cc = {k: pt(mc[k]) for k in ("acc", "auc_energy", "auc_entropy", "h_energy", "h_entropy")}
    ca = {k: pt(ma[k]) for k in ("acc", "auc_energy", "auc_entropy", "h_energy", "h_entropy")}
    th = FREEZE["controls"]["a0_replay_equivalence"]["assertions"]
    eq = {
        "sample_count_equal": bool(len(a["labels"]) == len(c["labels"])),
        "paths_exact": bool((a["paths"] == c["paths"]).all()),
        "labels_exact": bool((a["labels"] == c["labels"]).all()),
        "id_mask_agree_pct": round(float((a["id_mask"] == c["id_mask"]).mean() * 100), 4),
        "pred_agree_pct": round(float((a["preds"] == c["preds"]).mean() * 100), 4),
        "control_metrics": cc, "replay_metrics": ca,
        "metric_abs_deltas_pt": {k: round(ca[k] - cc[k], 4) for k in cc},
        "logits_max_abs_diff": float(np.abs(a["logits"] - c["logits"]).max()),
    }
    sa = json.loads((replay_dir / "state.json").read_text())["state"]
    sc = json.loads(
        (REPO / "research_integration" / "logs" / "gateD_full" / "state.json").read_text()
    )["state"] if control_cache.name.startswith("gateD") else None
    if sc is not None:
        eq["final_prompt_l2_rel_delta"] = abs(sa["prompts_l2"] - sc["prompts_l2"]) / sc["prompts_l2"]
    passed = (
        eq["sample_count_equal"] and eq["paths_exact"] and eq["labels_exact"]
        and eq["id_mask_agree_pct"] >= th["id_mask_agreement_min_pct"]
        and eq["pred_agree_pct"] >= th["pred_agreement_min_pct"]
        and all(abs(v) <= th["metric_abs_delta_max_pt"] for v in eq["metric_abs_deltas_pt"].values())
    )
    if "final_prompt_l2_rel_delta" in eq:
        passed = passed and eq["final_prompt_l2_rel_delta"] <= th["final_prompt_l2_rel_delta_max"]
    eq["passed"] = bool(passed)
    return eq


def main():
    raw = {"runs": {}, "probe": {}, "equivalence": {}, "gates": {}}
    result_rows = []
    probe_all = []

    # ---- controls (Readout A) ----
    g = np.load(CACHE / "gateD_stream_cache.npz", allow_pickle=True)
    ctrl_g = row_for("A0_gateD", "gaussian_noise", "A0", "control_existing", g["logits"], g["labels"], g["id_mask"])
    result_rows.append(ctrl_g)
    raw["runs"]["A0_gateD"] = ctrl_g

    p2 = np.load(CACHE / "p2_brightness_stream.npz", allow_pickle=True)
    ctrl_p = row_for("A0_p2", "brightness", "A0", "control_existing", p2["logits"], p2["labels"], p2["id_mask"])
    result_rows.append(ctrl_p)
    raw["runs"]["A0_p2"] = ctrl_p

    # ---- A0 replay (gaussian) ----
    replay_dir = RUNS / "A0replay_gaussian"
    ctrl_probe_g = load_control_probe(replay_dir / "probe.npz")
    if replay_dir.exists():
        z = load_run(replay_dir)
        row = row_for("A0replay_gaussian", "gaussian_noise", "A0", "native_replay",
                      z["logits"], z["labels"], z["id_mask"], control_metrics=ctrl_g)
        result_rows.append(row)
        raw["runs"]["A0replay_gaussian"] = row
        eq = a0_equivalence(replay_dir, CACHE / "gateD_stream_cache.npz")
        raw["equivalence"]["A0replay_vs_gateD"] = eq
        if (replay_dir / "probe.npz").exists():
            probe_all += probe_rows("A0replay_gaussian", "gaussian_noise", "A0",
                                    replay_dir / "probe.npz", None)

    # ---- oracle runs ----
    oracle_specs = [
        ("A1_gaussian", "gaussian_noise", "A1", ctrl_g),
        ("A2a_gaussian", "gaussian_noise", "A2a", ctrl_g),
        ("A2b_gaussian", "gaussian_noise", "A2b", ctrl_g),
        ("A1p_brightness", "brightness", "A1", ctrl_p),
    ]
    for name, cell, arm, ctrl in oracle_specs:
        d = RUNS / name
        if not d.exists():
            continue
        z = load_run(d)
        row = row_for(name, cell, arm, "oracle", z["logits"], z["labels"], z["id_mask"],
                      control_metrics=ctrl)
        result_rows.append(row)
        raw["runs"][name] = row
        # native-mask stats for oracle arms (what was corrected)
        mt = np.load(d / "mask_trace.npz", allow_pickle=True)
        native_flat = mt["native"].reshape(-1)
        final_flat = mt["final"].reshape(-1)
        true_flat = mt["true_s"].reshape(-1)
        nfb = min(len(native_flat), len(z["labels"]))
        native_stats = routing_stats(z["labels"][:nfb], native_flat[:nfb])
        raw["runs"][name]["native_mask_stats"] = {k: round(v, 4) for k, v in native_stats.items()}
        # prediction changes vs control
        ctrl_preds = g["preds"] if cell == "gaussian_noise" else p2["preds"]
        row["pred_flips_vs_control"] = int((z["preds"] != ctrl_preds).sum())
        row["mask_flips_vs_native_in_run"] = int((final_flat[:nfb] != native_flat[:nfb]).sum())
        if (d / "probe.npz").exists():
            ctrl_probe = ctrl_probe_g if cell == "gaussian_noise" else load_control_probe(RUNS / "A0replay_brightness" / "probe.npz")
            probe_all += probe_rows(name, cell, arm, d / "probe.npz", ctrl_probe)

    # ---- gates (frozen) ----
    gates = {}
    a1 = raw["runs"].get("A1_gaussian")
    if a1:
        d_h = a1["d_h_energy_pt"]
        gates["stage1_delta_h_energy_pt"] = d_h
        if d_h <= 1.0:
            gates["stage1"] = "NO-GO"
        elif d_h >= 2.0:
            gates["stage1"] = "STRONG"
        else:
            gates["stage1"] = "CONTINUE_WEAK"
        gates["stage1_conditions"] = {
            "delta_auc_energy_pt": a1["d_auc_energy_pt"],
            "delta_acc_pt": a1["d_acc_pt"],
        }
    a1p = raw["runs"].get("A1p_brightness")
    if a1 and a1p:
        go = (
            a1["d_h_energy_pt"] >= 2.0
            and a1p["d_h_energy_pt"] >= 1.0
            and (a1["d_auc_energy_pt"] >= 1.0 or a1["d_acc_pt"] >= 3.0)
        )
        gates["go_overall"] = bool(go)
        gates["verdict"] = "GO" if go else "AMBIGUOUS"
        gates["brightness_delta_h_energy_pt"] = a1p["d_h_energy_pt"]
    elif a1 and not a1p:
        gates["verdict"] = "STAGE1_ONLY"
    raw["gates"] = gates

    # ---- write CSVs ----
    if result_rows:
        keys = sorted({k for r in result_rows for k in r}, key=lambda k: (
            ["run", "cell", "arm", "kind", "n", "n_known"].index(k)
            if k in ["run", "cell", "arm", "kind", "n", "n_known"] else 100, k))
        with open(DIAG_DIR / "oracle_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(result_rows)
    if probe_all:
        keys = sorted({k for r in probe_all for k in r}, key=lambda k: (
            ["run", "cell", "arm", "position_after_batch"].index(k)
            if k in ["run", "cell", "arm", "position_after_batch"] else 100, k))
        with open(DIAG_DIR / "branch_independent_probe.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(probe_all)
    raw["probe"] = probe_all

    (DIAG_DIR / "analysis_raw.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    print(json.dumps({"gates": gates,
                      "rows": [{k: r.get(k) for k in ("run", "acc_pct", "auc_energy_pct",
                                                      "auc_entropy_pct", "h_energy_pct",
                                                      "d_h_energy_pt", "d_auc_energy_pt",
                                                      "d_acc_pt", "purity_pct", "fr_s_pct",
                                                      "fa_u_pct")} for r in result_rows]},
                     indent=2))


if __name__ == "__main__":
    main()

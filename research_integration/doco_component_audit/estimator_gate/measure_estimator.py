"""Estimator gate: read-only feature-statistics discrepancy measurement.

Measures, from EXISTING certified caches only (no DOCO inference/training):

  A = all true-known (label >= 0) in batch
  B = true-known admitted by the native mask
  C = all admitted by the native mask (incl. unknown)

in two contemporaneous feature spaces captured at routing time (same forward
pass that produced the mask, run_doco_instrumented.install_capture):

  raw       = forward_raw_features CLS  (input of loss_raw estimator, doco.py:250,126-137)
  prompted  = prompted CLS at routing   (same pre-step saved-prompt space as
              the operative L_stat estimator, doco.py:382-388; for batches >= 1.
              Batch 0 comp is operationally == raw (runner lines 276-282) -> flagged.)

Discrepancies (per batch, L2 over 768 dims):
  selection    = ||mu_B - mu_A||
  contamination= ||mu_C - mu_B||
  total        = ||mu_C - mu_A||  (vector identity: total_vec = sel_vec + cont_vec)
plus per-dim std equivalents, normalization by ||sigma_A|| (within-population
feature scale), sampling nulls, and vector-direction cosines (cancellation).

Decision rule (stated here, before results):
  ref_sampling = 95th pct of null discrepancy from random same-size subsets
  ref_drift    = norm of per-dim std of mu_A across batches (natural drift)
  channel = MEASURABLE      if >=75% batches actual > ref_sampling
                 AND median actual >= ref_drift
            NOT SUBSTANTIAL if <=50% batches actual > ref_sampling
                 OR  median actual < 0.5 * ref_drift
            else BORDERLINE (reported as MEASURABLE-marginal)
  source-reference channel: INCONCLUSIVE if train_info arrays not persisted.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(r"C:\Users\s2\cl try\DOCO")
CACHE = REPO / "research_integration" / "cache"
OUT = REPO / "research_integration" / "doco_component_audit" / "estimator_gate"
K_NULL = 100
SEED = 20261019

CELLS = {
    "gaussian": {
        "npz": CACHE / "gateD_stream_cache.npz",
        "meta": CACHE / "gateD_stream_meta.jsonl",
    },
    "brightness": {
        "npz": CACHE / "p2_brightness_stream.npz",
        "meta": CACHE / "p2_brightness_meta.jsonl",
    },
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(X, ddof=1):
    """mean, std mirroring torch.std_mean (unbiased). n<2 -> std undefined."""
    mu = X.mean(axis=0)
    if X.shape[0] < 2:
        return mu, None
    return mu, X.std(axis=0, ddof=ddof)


def l2(v):
    return float(np.linalg.norm(v))


def r6(x):
    """Round to 6 dp; None/nan -> '' (keeps CSV/aggregate filters safe)."""
    if x is None:
        return ""
    x = float(x)
    if x != x:
        return ""
    return round(x, 6)


def null_selection(A, n_sub, rng):
    """Null: ||mean(random n_sub from A) - mean(A)||."""
    n = A.shape[0]
    if n_sub >= n or n < 2 or n_sub < 2:
        return None, None
    vals = []
    for _ in range(K_NULL):
        idx = rng.choice(n, size=n_sub, replace=False)
        vals.append(l2(A[idx].mean(axis=0) - A.mean(axis=0)))
    return float(np.mean(vals)), float(np.percentile(vals, 95))


def null_contamination(B, pool_excl, m, rng):
    """Null: ||mean(B + m draws from excluded-known pool) - mean(B)||."""
    if m <= 0:
        return 0.0, 0.0
    if pool_excl.shape[0] < 2:
        return None, None
    repl = pool_excl.shape[0] < m
    vals = []
    for _ in range(K_NULL):
        idx = rng.choice(pool_excl.shape[0], size=m, replace=repl)
        vals.append(l2(np.concatenate([B, pool_excl[idx]], 0).mean(axis=0) - B.mean(axis=0)))
    return float(np.mean(vals)), float(np.percentile(vals, 95))


def channel_verdict(fracs_exceed, med_actual, ref_drift):
    if fracs_exceed >= 0.75 and med_actual >= ref_drift:
        return "MEASURABLE"
    if fracs_exceed <= 0.50 or med_actual < 0.5 * ref_drift:
        return "NOT SUBSTANTIAL"
    return "BORDERLINE (marginal)"


def main():
    rows = []
    agg = {}
    integrity = {
        "inputs": {},
        "synchronization_checks": {},
        "reproduced_audit_values": {},
        "feature_space_validity": {},
        "missing_or_invalid_references": {},
        "downstream_harm_evidence": {},
        "execution": "read-only numpy analysis of existing caches; no DOCO inference/training/reruns",
    }

    # --- input hashes ---
    for name, paths in CELLS.items():
        integrity["inputs"][name] = {
            "npz": str(paths["npz"]),
            "npz_sha256": sha256(paths["npz"]),
            "meta": str(paths["meta"]),
            "meta_sha256": sha256(paths["meta"]),
            "npz_bytes": paths["npz"].stat().st_size,
            "meta_bytes": paths["meta"].stat().st_size,
        }

    for cell, paths in CELLS.items():
        z = np.load(paths["npz"])
        meta = [json.loads(l) for l in open(paths["meta"], encoding="utf-8")]
        raw = z["raw_cls"]
        comp = z["comp_cls"]
        labels = z["labels"]
        idm = z["id_mask"].astype(bool)
        paths_np = z["paths"]
        n = len(labels)
        assert n == 9984 and raw.shape == (n, 768) and comp.shape == (n, 768)
        assert len(meta) == n
        meta_lab = np.array([m["label"] for m in meta], dtype=np.int64)
        meta_mask = np.array([m["id_mask"] for m in meta], dtype=np.int64) > 0
        meta_path = np.array([m["path"] for m in meta])
        meta_step = np.array([m["adaptation_step"] for m in meta], dtype=np.int64)
        sync = {
            "labels_equal": bool(np.array_equal(meta_lab, labels)),
            "id_mask_equal": bool(np.array_equal(meta_mask, idm)),
            "paths_equal": bool(np.array_equal(meta_path, paths_np)),
            "adaptation_step_is_batch_index": bool(np.array_equal(meta_step, np.arange(n) // 64)),
            "n_samples": int(n),
            "n_batches": int(n // 64),
            "drop_last_expected_9984": n == 9984,
        }
        assert all(sync[k] for k in sync if isinstance(sync[k], bool))
        known = labels >= 0
        adm = idm
        purity = float((known & adm).sum() / adm.sum() * 100)
        recall = float((known & adm).sum() / known.sum() * 100)
        fr_s = 100.0 - recall
        fa_u = float((adm & ~known).sum() / (~known).sum() * 100)
        integrity["synchronization_checks"][cell] = sync
        integrity["reproduced_audit_values"][cell] = {
            "purity_pct": round(purity, 4),
            "id_recall_pct": round(recall, 4),
            "fr_s_pct": round(fr_s, 4),
            "fa_u_pct": round(fa_u, 4),
            "n_known": int(known.sum()),
            "n_unknown": int((~known).sum()),
            "admitted_share_pct": float(round(adm.sum() / n * 100, 4)),
            "loss_adapt_lt_loss_raw_batches": int((z["losses_adapt"] < z["losses_raw"]).sum()),
            "losses_length": int(len(z["losses_adapt"])),
        }

        for space, X in (("raw", raw), ("prompted", comp)):
            muA_all, muB_all, muC_all = [], [], []
            for t in range(156):
                sl = slice(t * 64, (t + 1) * 64)
                lab, msk = labels[sl], idm[sl]
                A_idx = np.where(lab >= 0)[0]
                B_idx = np.where((lab >= 0) & msk)[0]
                C_idx = np.where(msk)[0]
                Xb = X[sl]
                Xa, Xb_rows, Xc = Xb[A_idx], Xb[B_idx], Xb[C_idx]
                nA, nB, nC = len(A_idx), len(B_idx), len(C_idx)
                flags = []
                if nA < 2:
                    flags.append("nA<2")
                if nB < 2:
                    flags.append("nB<2")
                if nC < 2:
                    flags.append("nC<2")
                muA, sdA = stats(Xa)
                muB, sdB = stats(Xb_rows)
                muC, sdC = stats(Xc)
                muA_all.append(muA)
                muB_all.append(muB)
                muC_all.append(muC)

                sel_vec, con_vec = muB - muA, muC - muB
                tot_vec = muC - muA
                sel, con, tot = l2(sel_vec), l2(con_vec), l2(tot_vec)
                # exact vector identity check
                assert l2(tot_vec - (sel_vec + con_vec)) < 1e-3, "vector identity broken"
                if sel > 0 and con > 0:
                    cos_sc = float(sel_vec @ con_vec / (sel * con))
                else:
                    cos_sc = float("nan")
                cancel_pct = float((1.0 - tot / (sel + con)) * 100) if (sel + con) > 0 else float("nan")

                # std discrepancies (unbiased where n>=2)
                if sdA is not None and sdB is not None:
                    sel_sd, flags_sd = l2(sdB - sdA), []
                else:
                    sel_sd, flags_sd = float("nan"), ["sdB undefined"]
                if sdB is not None and sdC is not None:
                    con_sd = l2(sdc := (sdC - sdB))
                else:
                    con_sd = float("nan")
                    flags_sd.append("sdC undefined")
                if sdA is not None and sdC is not None:
                    tot_sd = l2(sdC - sdA)
                else:
                    tot_sd = float("nan")
                    flags_sd.append("sdA undefined")
                flags += flags_sd

                scale_sigma = l2(sdA) if sdA is not None else float("nan")
                seA = l2(sdA / np.sqrt(nA)) if sdA is not None else float("nan")

                rng = np.random.default_rng(SEED + 1000 * (0 if cell == "gaussian" else 1) + t)
                if nB == nA and nA >= 2:
                    sel_null_mean, sel_null_p95 = 0.0, 0.0
                elif nB >= 2 and nA >= 2 and nB < nA:
                    sel_null_mean, sel_null_p95 = null_selection(Xa, nB, rng)
                else:
                    sel_null_mean = sel_null_p95 = None
                    flags.append("sel_null undefined")
                Bset = set(B_idx.tolist())
                excl_rows = np.array([i for i in A_idx if i not in Bset], dtype=int)
                X_excl = Xb[excl_rows] if len(excl_rows) else np.zeros((0, 768))
                m_extra = nC - nB
                if m_extra > 0 and len(X_excl) >= 2 and nB >= 2:
                    con_null_mean, con_null_p95 = null_contamination(
                        Xb_rows, X_excl, m_extra, rng)
                elif m_extra == 0:
                    con_null_mean, con_null_p95 = 0.0, 0.0
                else:
                    con_null_mean = con_null_p95 = None
                    flags.append("con_null undefined")

                cls_A = len(np.unique(lab[A_idx]))
                cls_B = len(np.unique(lab[B_idx]))
                miss_B = len(set(np.unique(lab[A_idx]).tolist()) - set(np.unique(lab[B_idx]).tolist()))
                rows.append({
                    "cell": cell,
                    "space": space,
                    "batch": t,
                    "n_batch": 64,
                    "n_A": nA, "n_B": nB, "n_C": nC,
                    "n_admitted_unknown": m_extra,
                    "n_known_excluded": nA - nB,
                    "purity_pct": round(nB / nC * 100, 3) if nC else "",
                    "id_recall_pct": round(nB / nA * 100, 3) if nA else "",
                    "n_classes_A": cls_A, "n_classes_B": cls_B,
                    "n_classes_missing_in_B": miss_B,
                    "sel_norm": r6(sel),
                    "cont_norm": r6(con),
                    "tot_norm": r6(tot),
                    "sel_norm_over_sigmaA": r6(sel / scale_sigma) if scale_sigma == scale_sigma else "",
                    "cont_norm_over_sigmaA": r6(con / scale_sigma) if scale_sigma == scale_sigma else "",
                    "tot_norm_over_sigmaA": r6(tot / scale_sigma) if scale_sigma == scale_sigma else "",
                    "sel_std_norm": r6(sel_sd),
                    "cont_std_norm": r6(con_sd),
                    "tot_std_norm": r6(tot_sd),
                    "sel_cont_cosine": r6(cos_sc),
                    "cancellation_pct": r6(cancel_pct),
                    "seA_norm": r6(seA),
                    "sel_null_mean": r6(sel_null_mean),
                    "sel_null_p95": r6(sel_null_p95),
                    "cont_null_mean": r6(con_null_mean),
                    "cont_null_p95": r6(con_null_p95),
                    "flags": ";".join(flags) if flags else "ok",
                    "comp_operational_batch0": bool(space == "prompted" and t == 0),
                })

            MU = np.stack(muA_all)  # (156,768)
            MB = np.stack(muB_all)
            MC = np.stack(muC_all)
            drift_A = l2(MU.std(axis=0, ddof=1))
            agg_sel_vec = (MB - MU).mean(axis=0)
            agg_con_vec = (MC - MB).mean(axis=0)
            sel_stats = [r for r in rows if r["cell"] == cell and r["space"] == space]
            filt = [r for r in sel_stats if r["batch"] != 0] if space == "prompted" else sel_stats

            def arr(key):
                return np.array([r[key] for r in filt if r[key] != ""], dtype=float)

            def frac_gt(actual_key, null_key):
                pairs = [(r[actual_key], r[null_key]) for r in filt
                         if r[actual_key] != "" and r[null_key] != ""]
                if not pairs:
                    return float("nan")
                return float(sum(a > b for a, b in pairs) / len(pairs))

            sel_v, con_v, tot_v = arr("sel_norm"), arr("cont_norm"), arr("tot_norm")
            nulls = arr("sel_null_p95")
            exceed_sel = frac_gt("sel_norm", "sel_null_p95")
            exceed_con_arr = arr("cont_null_p95")
            exceed_con = frac_gt("cont_norm", "cont_null_p95")
            med_sel, med_con, med_tot = float(np.median(sel_v)), float(np.median(con_v)), float(np.median(tot_v))
            scale_ref = float(np.median(arr("sel_norm_over_sigmaA"))), float(np.median(arr("cont_norm_over_sigmaA"))), float(np.median(arr("tot_norm_over_sigmaA")))
            v_sel = channel_verdict(exceed_sel, med_sel, drift_A)
            v_con = channel_verdict(exceed_con, med_con, drift_A)
            agg[cell + "/" + space] = {
                "n_batches_used": len(filt),
                "batch0_excluded": space == "prompted",
                "sel_norm": _dist(sel_v),
                "cont_norm": _dist(con_v),
                "tot_norm": _dist(tot_v),
                "sel_norm_over_sigmaA_median": scale_ref[0],
                "cont_norm_over_sigmaA_median": scale_ref[1],
                "tot_norm_over_sigmaA_median": scale_ref[2],
                "sel_std_norm_median": float(np.median(arr("sel_std_norm"))) if len(arr("sel_std_norm")) else None,
                "cont_std_norm_median": float(np.median(arr("cont_std_norm"))) if len(arr("cont_std_norm")) else None,
                "tot_std_norm_median": float(np.median(arr("tot_std_norm"))) if len(arr("tot_std_norm")) else None,
                "sel_null_p95_median": float(np.median(nulls)),
                "cont_null_p95_median": float(np.median(exceed_con_arr)),
                "frac_batches_sel_gt_nullp95": exceed_sel,
                "frac_batches_cont_gt_nullp95": exceed_con,
                "drift_A_across_batches_norm": drift_A,
                "median_cancellation_pct": float(np.median(arr("cancellation_pct"))),
                "median_sel_cont_cosine": float(np.median(arr("sel_cont_cosine"))),
                "verdict_selection": v_sel,
                "verdict_contamination": v_con,
                "aggregate_sel_vec_norm": l2(agg_sel_vec),
                "aggregate_cont_vec_norm": l2(agg_con_vec),
                "aggregate_sel_cont_cosine": float(agg_sel_vec @ agg_con_vec / (l2(agg_sel_vec) * l2(agg_con_vec))),
                "aggregate_cancellation_pct": float((1 - l2(agg_sel_vec + agg_con_vec) / (l2(agg_sel_vec) + l2(agg_con_vec))) * 100),
                "nA_lt2": int(sum(1 for r in sel_stats if "nA<2" in r["flags"])),
                "nB_lt2": int(sum(1 for r in sel_stats if "nB<2" in r["flags"])),
                "nC_lt2": int(sum(1 for r in sel_stats if "nC<2" in r["flags"])),
            }

        # stream-level class composition (raw space representative)
        known_lab = labels[known]
        sel_lab = labels[known & adm]
        classes_A = set(np.unique(known_lab).tolist())
        classes_B = set(np.unique(sel_lab).tolist())
        ca = np.bincount(known_lab, minlength=1000)
        cb = np.bincount(sel_lab, minlength=1000)
        present = ca > 0
        rec = cb[present] / ca[present]
        integrity.setdefault("class_composition", {})[cell] = {
            "known_samples": int(known.sum()),
            "selected_known": int((known & adm).sum()),
            "classes_in_A": int(present.sum()),
            "classes_in_B": int((cb > 0).sum()),
            "classes_missing_in_B": int((present & (cb == 0)).sum()),
            "per_class_selection_recall_min": float(rec.min()),
            "per_class_selection_recall_p10": float(np.percentile(rec, 10)),
            "per_class_selection_recall_median": float(np.median(rec)),
        }

    # --- source-reference channel: persistence check ---
    train_info_files = [
        str(p) for pat in ("*train_info*", "*src_stat*")
        for p in (REPO / "research_integration").rglob(pat)
        if p.suffix in (".npy", ".npz", ".pt", ".pth", ".json")
    ]
    gateD_state = json.load(open(REPO / "research_integration" / "logs" / "gateD_full" / "state.json"))
    p2_state = json.load(open(REPO / "research_integration" / "logs" / "p2_brightness_full" / "state.json"))
    integrity["missing_or_invalid_references"] = {
        "train_info_array_persisted": bool(train_info_files),
        "train_info_files_found": train_info_files,
        "gateD_state_keys": sorted(gateD_state.keys()),
        "p2_state_keys": sorted(p2_state.keys()),
        "train_info_in_state": "train_info" in gateD_state or "train_info" in p2_state,
        "state_contains_only_prompt_fingerprint": True,
        "k_features_note": (
            "cache/gateD_k_features.npz: 5000 source-train raw+comp features WITH labels "
            "(provenance: reports/gate_d_ananc_diagnostics.md - comp uses FINAL stream prompt "
            "= documented temporal mismatch). Not the entropy-filtered 300-sample train_info "
            "population; per task rules NOT used as population ground truth; comp excluded as "
            "non-contemporaneous. Raw pool available but source-reference channel is defined "
            "against train_info (the actual loss target), which is not persisted."
        ),
        "final_prompts_excluded": (
            "cache/gateD_final_prompts.npy and p2_brightness_prompts.npy are end-of-stream "
            "prompt states; comparing them to online raw features is temporally invalid "
            "(gate_e_assimilation.md documented mismatch). Excluded."
        ),
        "source_reference_channel_verdict": "INCONCLUSIVE (target arrays not persisted; no valid comparable artifact)",
    }
    integrity["feature_space_validity"] = {
        "raw": "VALID all 156 batches: routing-time capture in same forward as mask (install_capture); equals input of loss_raw estimator (doco.py:117,126-137).",
        "prompted": "VALID batches 1-155: routing-time prompted CLS with pre-step saved prompt (doco.py:79-82), same space as operative L_stat estimator (doco.py:382-388). Batch 0 flagged: comp operationally == raw (runner lines 276-282), prompted estimator space not captured for batch 0.",
        "excluded": [
            "final prompt features vs online raw (non-contemporaneous)",
            "k_features comp (final-prompt temporal mismatch)",
            "any reconstruction of train_info (arrays absent; inference forbidden)",
        ],
    }
    integrity["downstream_harm_evidence"] = {
        "losses_available": "per-batch losses_raw / losses_adapt (156)",
        "loss_adapt_lt_loss_raw": "156/156 both cells (already in failure_evidence_matrix)",
        "valid_harm_evidence": False,
        "reason": (
            "loss_adapt < loss_raw is in-sample fit of the same admitted set (no counterfactual, "
            "no excluded-set evaluation); merged logits mix pre-step ID and post-step OOD branches "
            "with documented temporal mismatch (gate_e_assimilation.md). Neither yields a valid "
            "causal claim about downstream prompt-update harm."
        ),
        "verdict": "INCONCLUSIVE for downstream harm - requires the contracted causal update test",
    }

    # write CSV
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(OUT / "estimator_discrepancy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    integrity["aggregate_results"] = agg
    integrity["decision_rule"] = {
        "ref_sampling": "95th pct null from K=100 same-size random subsets (seed 20261019+)",
        "ref_drift": "norm of per-dim std of mu_A across 156 batches",
        "MEASURABLE": ">=75% batches actual > null p95 AND median actual >= drift",
        "NOT_SUBSTANTIAL": "<=50% batches actual > null p95 OR median actual < 0.5*drift",
        "otherwise": "BORDERLINE (marginal)",
        "prompted_aggregates_exclude_batch0": True,
    }
    print(json.dumps({"aggregate": agg}, indent=1))
    return integrity


def _dist(v):
    return {
        "mean": round(float(v.mean()), 6),
        "median": round(float(np.median(v)), 6),
        "p25": round(float(np.percentile(v, 25)), 6),
        "p75": round(float(np.percentile(v, 75)), 6),
        "p95": round(float(np.percentile(v, 95)), 6),
        "max": round(float(v.max()), 6),
        "min": round(float(v.min()), 6),
    }


if __name__ == "__main__":
    INT = main()
    (OUT / "_integrity_partial.json").write_text(json.dumps(INT, indent=1), encoding="utf-8")
    print("wrote CSV + _integrity_partial.json")

"""E4-D1: class-relational ID/OOD separability diagnostic (CPU only, no GPU).

Context (why E4-D1 exists):
  C2 (research_integration/clustering_c2/C2_REPORT.md) returned NO-GO for
  threshold/assignment changes: native parity was exact (126/126 domains) and the
  oracle threshold headroom on the native max-cosine score was only +0.57 pp, so
  the binding constraint is the *ranking* of the score (routing AUROC 0.6915
  over the full S3 streams). E4-D1 therefore examines ranking-side score
  families computed from matched PRE-UPDATE routed features against the frozen
  1000-class head, respecting each batch's native prompt state
  (routing_feature_source = raw on batch 0, prompted afterwards).

  There is no "doco-imporved" directory in this repository (checked before
  start): this diagnostic supports the improved-DOCO direction and writes only
  under research_integration/semantic_e4d1/.

Scope rules enforced by this script:
  * Phase `audit` runs FIRST and inventories every capture directory; no claim
    of full S3 feature coverage is made (the audit quantifies actual coverage).
  * Phase `pilot` runs a labeled limited pilot on the contract-complete capture
    (PR3-verified preupdate_smoke_007) because the unique captured sample union
    is a single 3-batch domain.
  * Only routed_cls (routing-time, pre-update) and the frozen head_weight are
    used for scores. Cache/post-update logits are never loaded: the fields
    pre_raw_logits / pre_routed_logits / raw_tokens / prompted_tokens are
    ignored on purpose (PR3 reads them for other diagnostics).
  * Scores are fixed a priori below. No test-label tuning: labels are used only
    for evaluation metrics and evaluation-time matched operating points
    (same role as FPR@TPR), never to fit, select, or calibrate a score.
  * No learned fusion in this deliverable: ranking diagnostics are descriptive;
    any future fusion must be separately pre-registered with held-out tuning.
  * New artifacts only under research_integration/semantic_e4d1/. Native code,
    baselines, and S3 artifacts are read-only.

Score families (all oriented so higher = more OOD; fixed before running):
  max_cosine        (1 - cos1) * 100                 native, parity-gated
  margin_top1_top2  (cos2 - cos1) * 100              top1-top2 margin
  conc_top3         (mean_1000 - top3_mean) * 100    top-k similarity concentration
  conc_top5         (mean_1000 - top5_mean) * 100    top-k similarity concentration
  class_relative_z  (mean_1000 - cos1) / std_1000    class-relative (pre-registered primary)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
SCORING_RESULTS = REPO / "research_integration" / "scoring_ablation" / "results"
DEFAULT_CAPTURE = SCORING_RESULTS / "preupdate_smoke_007" / "capture"
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "e4d1_001"
DEFAULT_S3_ROOT = Path(r"D:\DOCO_CONTINUAL_ROUTING_AUDIT")
TF_INDEX_PATH = (REPO / "research_integration" / "dino_pr" / "artifacts"
                 / "imagenet_class_index.tensorflow.json")

# Fields required for a capture directory to be pilot-eligible (PR3 contract).
REQUIRED_FIELDS = (
    "batch_number", "stream_id_scalar", "domain_id_scalar",
    "routing_feature_source", "fifo_before", "fifo_after",
    "fifo_before_sha256", "fifo_after_sha256", "head_weight", "routed_cls",
    "raw_routing_cls", "max_cos", "ood_score", "id_mask", "labels",
    "sample_indices", "sample_paths",
)

SCORE_ORDER = ("max_cosine", "margin_top1_top2", "conc_top3", "conc_top5",
               "class_relative_z")
PRIMARY_ARM = "class_relative_z"       # pre-registered E4-D1 primary candidate
REFERENCE_ARM = "max_cosine"
PAUC_MAX_FPR = 0.10                    # standardized partial AUROC at FPR <= 0.10
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 0

# Pre-registered gate (written before any result existed). GO requires every
# validity + coverage + numeric check; any failure yields NO-GO.
GATE = {
    # validity of the harness itself
    "max_cos_parity_max_diff": 1e-5,
    "ood_parity_max_diff": 1e-4,
    "mask_replay_parity_min": 1.0,
    "sample_id_label_mismatch_max": 0,
    # coverage: GO is impossible on a single 3-batch domain
    "coverage_streams_min": 12,
    "coverage_domains_min": 60,
    "coverage_samples_min": 38400,
    # ranking improvement of the primary candidate vs the native score
    "auroc_delta_min": 0.03,
    "pauc_fpr01_delta_min": 0.02,
    "fr_at_matched_fa_reduction_min": 0.03,
    "fa_at_matched_fr_increase_max": 0.01,
    "recovery_precision_min": 0.50,
    "recovery_recall_min": 0.05,
    "positive_domain_frac_min": 0.50,
}


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha_float32(arr):
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(arr, dtype=np.float32)).tobytes()
    ).hexdigest()


# ---------------------------------------------------------------------------
# Phase: audit (coverage first; no labels needed)
# ---------------------------------------------------------------------------
def s3_scope(s3_root):
    """S3 stream/domain scope for coverage fractions (read-only, guarded)."""
    if not (s3_root / "runs").is_dir():
        return {"available": False, "reason": "runs/ not found under %s" % s3_root}
    runs = sorted(p for p in (s3_root / "runs").iterdir() if p.is_dir())
    n_domains = 0
    streams = []
    for run in runs:
        meta = run / "stream_complete.json"
        if not meta.exists():
            continue                 # ignore non-stream dirs (e.g. _attempts)
        streams.append(run.name)
        try:
            n_domains += len(json.loads(meta.read_text(
                encoding="utf-8")).get("domains", []))
        except Exception:
            pass
    return {"available": True, "root": str(s3_root), "n_streams": len(streams),
            "n_domains": n_domains, "streams": streams}


def audit_inventory(s3_root):
    dirs = sorted(p for p in SCORING_RESULTS.glob("preupdate_smoke_*")
                  if (p / "capture").is_dir())
    entries, union_ids = [], set()
    all_ids_by_dir, all_paths_by_dir = {}, {}
    for d in dirs:
        files = sorted((d / "capture").glob("batch_*.npz"))
        per_batch, missing_any, fields_union = [], set(), set()
        ids, paths = set(), []
        for p in files:
            with np.load(p, allow_pickle=False) as z:
                keys = set(z.files)
                fields_union |= keys
                missing_any |= (set(REQUIRED_FIELDS) - keys)
                info = {
                    "file": p.name,
                    "n": int(len(z["labels"])),
                    "batch_number": (int(z["batch_number"])
                                     if "batch_number" in keys else None),
                    "stream": (str(z["stream_id_scalar"])
                               if "stream_id_scalar" in keys else None),
                    "domain": (str(z["domain_id_scalar"])
                               if "domain_id_scalar" in keys else None),
                    "routing_feature_source": (
                        str(z["routing_feature_source"])
                        if "routing_feature_source" in keys else None),
                    "known": int((z["labels"] >= 0).sum()),
                    "unknown": int((z["labels"] < 0).sum()),
                    "missing_required": sorted(set(REQUIRED_FIELDS) - keys),
                }
                per_batch.append(info)
                ids.update(int(x) for x in z["sample_indices"])
                paths.extend(str(x) for x in z["sample_paths"])
        union_ids |= ids
        all_ids_by_dir[d.name] = ids
        all_paths_by_dir[d.name] = paths
        eligible = not missing_any and len(files) > 0
        entries.append({
            "dir": d.name, "n_batches": len(files), "n_samples": int(
                sum(b["n"] for b in per_batch)),
            "streams": sorted({b["stream"] for b in per_batch
                               if b["stream"] is not None}),
            "domains": sorted({b["domain"] for b in per_batch
                               if b["domain"] is not None}),
            "routing_feature_source_by_batch": [
                b["routing_feature_source"] for b in per_batch],
            "fields_present": sorted(fields_union),
            "missing_required": sorted(missing_any),
            "pilot_eligible": eligible,
            "batches": per_batch,
        })

    # duplicate analysis: is every dir the same 192 samples?
    ref = entries[-1]["dir"] if entries else None
    duplicates = {}
    if ref:
        for name, ids in all_ids_by_dir.items():
            duplicates[name] = {
                "same_sample_ids_as": ref,
                "identical": ids == all_ids_by_dir[ref],
                "identical_path_order": (all_paths_by_dir[name]
                                         == all_paths_by_dir[ref]),
            }

    # cross-run determinism control between the two most complete captures
    determinism = {"compared": None, "identical": None}
    cands = [e["dir"] for e in entries if "routing_feature_source"
             in e["fields_present"]]
    if len(cands) >= 2:
        a, b = cands[-2], cands[-1]
        try:
            same = True
            for p in sorted((SCORING_RESULTS / a / "capture").glob(
                    "batch_*.npz")):
                q = SCORING_RESULTS / b / "capture" / p.name
                za = np.load(p, allow_pickle=False)
                zb = np.load(q, allow_pickle=False)
                same &= bool(np.array_equal(za["routed_cls"],
                                            zb["routed_cls"]))
                same &= bool(np.array_equal(za["max_cos"], zb["max_cos"]))
                same &= bool(np.array_equal(za["id_mask"], zb["id_mask"]))
                za.close(); zb.close()
            determinism = {"compared": "%s vs %s" % (a, b), "identical": same}
        except Exception as exc:
            determinism = {"compared": "%s vs %s" % (a, b),
                           "identical": None, "error": str(exc)}

    scope = s3_scope(s3_root)
    streams_cov = sorted({s for e in entries for s in e["streams"]})
    domains_cov = sorted({(s, d) for e in entries
                          for s in e["streams"] for d in e["domains"]})
    audit = {
        "phase": "audit",
        "capture_root": str(SCORING_RESULTS),
        "n_capture_dirs": len(entries),
        "capture_dirs": entries,
        "duplicate_analysis": duplicates,
        "cross_run_determinism": determinism,
        "unique_sample_ids_union": len(union_ids),
        "unique_stream_domain_pairs": len(domains_cov),
        "coverage": {
            "streams": streams_cov, "n_streams": len(streams_cov),
            "n_domains": len(domains_cov),
            "n_unique_samples": len(union_ids),
            "s3_scope": scope,
            "frac_streams_vs_s3": (
                round(len(streams_cov) / scope["n_streams"], 4)
                if scope.get("n_streams") else None),
            "frac_domains_vs_s3": (
                round(len(domains_cov) / scope["n_domains"], 4)
                if scope.get("n_domains") else None),
            "full_s3_feature_coverage_claimed": False,
        },
        "conclusion": (
            "All capture dirs are duplicate 3-batch re-runs of ONE "
            "stream/domain (%d unique samples). Full S3 feature coverage does "
            "NOT exist. A labeled limited pilot is required; any GO verdict "
            "additionally requires the pre-registered coverage gate."
            % len(union_ids)),
    }
    return audit


# ---------------------------------------------------------------------------
# Loading the eligible capture (pilot)
# ---------------------------------------------------------------------------
def load_capture(capture_dir):
    batches = []
    for p in sorted(Path(capture_dir).glob("batch_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            b = {k: z[k] for k in
                 ("batch_number", "stream_id_scalar", "domain_id_scalar",
                  "routing_feature_source", "fifo_before", "fifo_after",
                  "fifo_before_sha256", "fifo_after_sha256", "head_weight",
                  "routed_cls", "raw_routing_cls", "max_cos", "ood_score",
                  "id_mask", "labels", "sample_indices", "sample_paths")}
            b["file"] = p.name
            batches.append(b)
    if not batches:
        raise RuntimeError("no batch_*.npz in %s" % capture_dir)
    return batches


def reconstruct_cosine(batches):
    """Exact native arithmetic: F.cosine_similarity(routed, head, dim=2).

    Returns torch float32 tensors so downstream ood_score = (1-cos)*100 stays
    in native float32 arithmetic (doco.py:112) for parity and mask replay.
    """
    per_batch = []
    for b in batches:
        f = torch.from_numpy(np.asarray(b["routed_cls"]))
        h = torch.from_numpy(np.asarray(b["head_weight"]))
        per_batch.append(F.cosine_similarity(f.unsqueeze(1), h, dim=2))
    return per_batch


def score_families(cos_all):
    """All score families from one (n, 1000) float32 cosine matrix."""
    c = cos_all.astype(np.float64)
    order = np.sort(c, axis=1)[:, ::-1]            # descending
    cos1, cos2 = order[:, 0], order[:, 1]
    mean_all = c.mean(axis=1)
    std_all = c.std(axis=1)
    out = {
        "max_cosine": (1.0 - cos1) * 100.0,
        "margin_top1_top2": (cos2 - cos1) * 100.0,
        "conc_top3": (mean_all - order[:, :3].mean(axis=1)) * 100.0,
        "conc_top5": (mean_all - order[:, :5].mean(axis=1)) * 100.0,
        "class_relative_z": (mean_all - cos1) / np.maximum(std_all, 1e-12),
    }
    return out


# ---------------------------------------------------------------------------
# Evaluation (labels: metrics and evaluation-time operating points only)
# ---------------------------------------------------------------------------
def ranking_metrics(y_unk, score):
    """y_unk: 1 = unknown. Higher score = more OOD."""
    auroc = float(roc_auc_score(y_unk, score))
    pauc = float(roc_auc_score(y_unk, score, max_fpr=PAUC_MAX_FPR))
    return auroc, pauc


def threshold_at_fa(unk_scores, fa_target):
    """Evaluation-time threshold giving FA_U ~= fa_target on the unknowns."""
    s = np.sort(np.asarray(unk_scores, dtype=np.float64))
    k = int(round(fa_target * s.size))
    k = min(max(k, 1), s.size)
    return float(s[k - 1])


def threshold_at_fr(known_scores, fr_target):
    """Threshold giving FR_S ~= fr_target on the knowns (admit if s <= t)."""
    s = np.sort(np.asarray(known_scores, dtype=np.float64))
    k = int(round((1.0 - fr_target) * s.size))
    k = min(max(k, 1), s.size)
    return float(s[k - 1])


def decision_metrics(labels, admit):
    true_id = labels >= 0
    ood = ~true_id
    fr = float(np.mean(~admit[true_id])) if true_id.any() else float("nan")
    fa = float(np.mean(admit[ood])) if ood.any() else float("nan")
    return fr, fa, float(np.mean(admit))


def recovery_vs_native(labels, admit, native_admit):
    true_id = labels >= 0
    native_fn = true_id & ~native_admit
    recovered = int(np.sum(true_id & ~native_admit & admit))
    new_unknown = int(np.sum(~true_id & ~native_admit & admit))
    native_fn_n = int(np.sum(native_fn))
    denom = recovered + new_unknown
    return {
        "recovered_known": recovered,
        "new_unknown_admitted": new_unknown,
        "native_fn_n": native_fn_n,
        "recovery_precision": (recovered / denom) if denom else 0.0,
        "recovery_recall": (recovered / native_fn_n) if native_fn_n else 0.0,
    }


def bootstrap_auroc(y_unk, score_by_name, n_draws, seed):
    """Stratified paired bootstrap: AUROC CIs and delta vs the reference."""
    rng = np.random.default_rng(seed)
    unk_idx = np.flatnonzero(y_unk == 1)
    kn_idx = np.flatnonzero(y_unk == 0)
    names = list(score_by_name)
    draws = {name: np.empty(n_draws) for name in names}
    for i in range(n_draws):
        sel = np.concatenate([
            rng.choice(unk_idx, unk_idx.size, replace=True),
            rng.choice(kn_idx, kn_idx.size, replace=True)])
        y = y_unk[sel]
        for name in names:
            draws[name][i] = roc_auc_score(y, score_by_name[name][sel])
    ref = draws[REFERENCE_ARM]
    out = {}
    for name in names:
        d = draws[name]
        row = {
            "auroc_boot_mean": float(d.mean()),
            "auroc_ci95_lo": float(np.percentile(d, 2.5)),
            "auroc_ci95_hi": float(np.percentile(d, 97.5)),
        }
        if name != REFERENCE_ARM:
            delta = d - ref
            row.update({
                "delta_boot_mean": float(delta.mean()),
                "delta_ci95_lo": float(np.percentile(delta, 2.5)),
                "delta_ci95_hi": float(np.percentile(delta, 97.5)),
                "delta_boot_std": float(delta.std(ddof=1)),
                "p_delta_gt_0": float(np.mean(delta > 0)),
            })
        out[name] = row
    return out


# ---------------------------------------------------------------------------
# Phase: pilot
# ---------------------------------------------------------------------------
def run_pilot(batches, capture_dir, out_dir, s3_root):
    t0 = time.perf_counter()
    validation = {"capture_dir": str(capture_dir)}

    # -- contract / prompt-state lineage -----------------------------------
    validation["batches"] = [{
        "file": b["file"], "batch_number": int(b["batch_number"]),
        "stream": str(b["stream_id_scalar"]),
        "domain": str(b["domain_id_scalar"]),
        "routing_feature_source": str(b["routing_feature_source"]),
        "n": int(len(b["labels"])),
        "routed_equals_raw": bool(np.array_equal(b["routed_cls"],
                                                 b["raw_routing_cls"])),
    } for b in batches]
    lineage_ok = all(
        (str(b["routing_feature_source"]) == "raw")
        == bool(np.array_equal(b["routed_cls"], b["raw_routing_cls"]))
        for b in batches)
    heads = [b["head_weight"] for b in batches]
    validation["head_frozen_across_batches"] = bool(
        all(np.array_equal(heads[0], h) for h in heads[1:]))
    validation["prompt_lineage_consistent"] = bool(lineage_ok)

    # -- FIFO digest chain (PR3 contract: sha256 over float32 bytes) --------
    chain = {"batch0_fifo_before_is_empty_sha": None, "chain_ok": True}
    prev_after = None
    for i, b in enumerate(batches):
        if sha_float32(b["fifo_before"]) != str(b["fifo_before_sha256"]) or \
                sha_float32(b["fifo_after"]) != str(b["fifo_after_sha256"]):
            chain["chain_ok"] = False
        if i == 0:
            chain["batch0_fifo_before_is_empty_sha"] = (
                str(b["fifo_before_sha256"])
                == hashlib.sha256(b"").hexdigest())
        if prev_after is not None and \
                str(b["fifo_before_sha256"]) != prev_after:
            chain["chain_ok"] = False
        prev_after = str(b["fifo_after_sha256"])
    validation["fifo_digest_chain"] = chain

    # -- reconstruction parity ---------------------------------------------
    cos_t_batches = reconstruct_cosine(batches)
    max_cos_diff = 0.0
    ood_diff = 0.0
    cos_batches, recon_ood_batches = [], []
    for b, cos_t in zip(batches, cos_t_batches):
        cos = cos_t.numpy()
        mc = cos.max(axis=1)
        # native float32 ood arithmetic: (1 - max_cos) * 100 (doco.py:112)
        ood_t = (1 - cos_t.max(dim=1).values) * 100
        ood = ood_t.numpy()
        max_cos_diff = max(max_cos_diff, float(np.max(np.abs(
            mc - b["max_cos"].astype(np.float32)))))
        ood_diff = max(ood_diff, float(np.max(np.abs(
            ood - b["ood_score"].astype(np.float32)))))
        cos_batches.append(cos)
        recon_ood_batches.append(ood)
    validation["reconstruction_parity"] = {
        "method": "torch.nn.functional.cosine_similarity(routed_cls, "
                  "head_weight, dim=2), float32, mirroring "
                  "imagenet/method/doco.py:86-91",
        "max_cos_max_abs_diff": max_cos_diff,
        "ood_score_max_abs_diff": ood_diff,
    }

    # -- native mask replay from the reconstructed score (3 batches) --------
    pool = []
    replay_ok = True
    for b, ood in zip(batches, recon_ood_batches):
        pool.extend(np.asarray(ood, dtype=np.float32))
        values = np.asarray(pool).reshape(-1, 1)
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(values)
        pred = km.predict(np.asarray(ood, dtype=np.float32).reshape(-1, 1))
        if km.cluster_centers_[0, 0] > km.cluster_centers_[1, 0]:
            pred = 1 - pred
        replay_ok &= bool(np.array_equal(pred == 0,
                                         b["id_mask"].astype(bool)))
    validation["mask_replay_parity_exact"] = bool(replay_ok)

    # -- sample ID validation ----------------------------------------------
    labels = np.concatenate([b["labels"] for b in batches])
    s_idx = np.concatenate([b["sample_indices"] for b in batches])
    paths = [str(p) for b in batches for p in b["sample_paths"]]
    id_checks = {
        "n_samples": int(labels.size),
        "sample_indices_unique": len(set(int(x) for x in s_idx)) == labels.size,
        "paths_unique": len(set(paths)) == labels.size,
        "duplicate_paths": [p for p in set(paths) if paths.count(p) > 1][:10],
    }
    tf_index = None
    if TF_INDEX_PATH.exists():
        tf_index = json.loads(TF_INDEX_PATH.read_text(encoding="utf-8"))
    mismatches, unknown_path_ok, unknown_path_bad = 0, 0, 0
    if tf_index is not None:
        wnid2idx = {v[0]: int(k) for k, v in tf_index.items()}
        for p, l in zip(paths, labels):
            norm = p.replace("\\", "/")
            if l >= 0:
                wnid = norm.split("/")[-2]
                if wnid2idx.get(wnid) != int(l):
                    mismatches += 1
            else:
                if "places365" in norm.lower() or "PLACES365" in norm:
                    unknown_path_ok += 1
                else:
                    unknown_path_bad += 1
    id_checks.update({
        "tf_index_available": tf_index is not None,
        "known_label_mapping_checked": int((labels >= 0).sum()),
        "known_label_mismatches": mismatches,
        "unknown_paths_places_checked": int((labels < 0).sum()),
        "unknown_paths_places_ok": unknown_path_ok,
        "unknown_paths_bad": unknown_path_bad,
        "known_label_mapping_method": (
            "wnid folder in sample_paths -> imagenet_class_index.tensorflow.json "
            "-> index, compared to captured labels (independent of the capture)"),
    })
    validation["sample_ids"] = id_checks

    # -- external consistency: S3 full-domain native AUROC ------------------
    s3_ref = {"available": False}
    rpath = s3_root / "routing_results.csv"
    if rpath.exists():
        with open(rpath, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if (row["benchmark"] == "imagenet_c"
                        and row["ood_dataset"] == "places365"
                        and row["corruption"] == "gaussian_noise"
                        and row["severity"] == "5"):
                    s3_ref = {
                        "available": True,
                        "domain_id": row["domain_id"],
                        "n_total": int(row["n_total"]),
                        "routing_auroc_full_domain": float(
                            row["routing_auroc"]),
                        "fr_s_full_domain": float(row["fr_s"]) / int(row["n_id"]),
                        "fa_u_full_domain": float(row["fa_u"]) / int(row["n_ood"]),
                        "note": "informational consistency anchor only "
                                "(different samples: full domain vs 3-batch pilot)",
                    }
                    break
    validation["s3_cross_reference"] = s3_ref

    # -- scores -------------------------------------------------------------
    cos_all = np.concatenate(cos_batches, axis=0)
    scores = score_families(cos_all)
    native_admit = np.concatenate(
        [b["id_mask"].astype(bool) for b in batches])
    known = labels >= 0
    y_unk = (~known).astype(np.int8)

    # -- evaluation ---------------------------------------------------------
    fa_native = float(np.mean(native_admit[~known]))
    fr_native = float(np.mean(~native_admit[known]))
    admission_native = float(np.mean(native_admit))

    per_domain_rows, op_rows, rec_rows, stats_rows = [], [], [], []
    score_arrays_for_boot = {}
    for name in SCORE_ORDER:
        s = np.asarray(scores[name], dtype=np.float64)
        score_arrays_for_boot[name] = s
        auroc, pauc = ranking_metrics(y_unk, s)

        t_fa = threshold_at_fa(s[~known], fa_native)
        admit_fa = s <= t_fa
        fr_at_fa, fa_at_fa_realized, adm_at_fa = decision_metrics(
            labels, admit_fa)
        t_fr = threshold_at_fr(s[known], fr_native)
        admit_fr = s <= t_fr
        fr_at_fr_realized, fa_at_fr, adm_at_fr = decision_metrics(
            labels, admit_fr)

        rec_fa = recovery_vs_native(labels, admit_fa, native_admit)
        rec_fr = recovery_vs_native(labels, admit_fr, native_admit)

        per_domain_rows.append({
            "domain": "gaussian_noise__sev5",
            "stream": str(batches[0]["stream_id_scalar"]),
            "benchmark": "imagenet_c",
            "ood_dataset": "places365",
            "corruption": "gaussian_noise", "severity": 5,
            "score": name,
            "is_primary": name == PRIMARY_ARM,
            "n_samples": int(labels.size),
            "n_known": int(known.sum()), "n_unknown": int((~known).sum()),
            "auroc": auroc,
            "pauc_fpr%02d" % int(PAUC_MAX_FPR * 100): pauc,
            "fr_s_at_matched_fa_u": fr_at_fa,
            "fa_u_realized_at_matched_fa": fa_at_fa_realized,
            "fa_u_at_matched_fr_s": fa_at_fr,
            "fr_s_realized_at_matched_fr": fr_at_fr_realized,
            "native_fr_s_anchor": fr_native,
            "native_fa_u_anchor": fa_native,
            "recovered_known_at_fa_match": rec_fa["recovered_known"],
            "new_unknown_at_fa_match": rec_fa["new_unknown_admitted"],
            "recovery_precision_at_fa_match": rec_fa["recovery_precision"],
            "recovery_recall_at_fa_match": rec_fa["recovery_recall"],
        })
        for point, thr, admit, realized_fr, realized_fa, rec in (
                ("matched_fa_u", t_fa, admit_fa, fr_at_fa, fa_at_fa_realized,
                 rec_fa),
                ("matched_fr_s", t_fr, admit_fr, fr_at_fr_realized, fa_at_fr,
                 rec_fr)):
            op_rows.append({
                "domain": "gaussian_noise__sev5", "score": name,
                "point": point, "threshold": thr,
                "realized_fr_s": realized_fr, "realized_fa_u": realized_fa,
                "realized_admission_rate": float(np.mean(admit)),
                "recovered_known": rec["recovered_known"],
                "new_unknown_admitted": rec["new_unknown_admitted"],
                "recovery_precision": rec["recovery_precision"],
                "recovery_recall": rec["recovery_recall"],
            })
        stats_rows.append({
            "score": name,
            "known_mean": float(s[known].mean()),
            "known_std": float(s[known].std()),
            "unknown_mean": float(s[~known].mean()),
            "unknown_std": float(s[~known].std()),
            "cohens_d_unknown_minus_known": float(
                (s[~known].mean() - s[known].mean())
                / np.sqrt(0.5 * (s[known].var() + s[~known].var()))),
        })

    # reference (native mask) operating-point row
    op_rows.insert(0, {
        "domain": "gaussian_noise__sev5", "score": "native_mask_reference",
        "point": "native_operating_point", "threshold": "",
        "realized_fr_s": fr_native, "realized_fa_u": fa_native,
        "realized_admission_rate": admission_native,
        "recovered_known": "", "new_unknown_admitted": "",
        "recovery_precision": "", "recovery_recall": "",
    })

    # descriptive correlations (no labels involved)
    corr_rows = []
    for i, a in enumerate(SCORE_ORDER):
        for bname in SCORE_ORDER[i + 1:]:
            x, y = score_arrays_for_boot[a], score_arrays_for_boot[bname]
            pearson = float(np.corrcoef(x, y)[0, 1])
            rx = np.argsort(np.argsort(x)).astype(np.float64)
            ry = np.argsort(np.argsort(y)).astype(np.float64)
            spearman = float(np.corrcoef(rx, ry)[0, 1])
            corr_rows.append({"score_a": a, "score_b": bname,
                              "pearson": pearson, "spearman": spearman})

    boot = bootstrap_auroc(y_unk, score_arrays_for_boot, BOOTSTRAP_N,
                           BOOTSTRAP_SEED)

    # native AUROC from the pilot for the S3 anchor comparison
    auroc_native_pilot, _ = ranking_metrics(
        y_unk, np.asarray(scores["max_cosine"]))
    if s3_ref.get("available"):
        s3_ref["pilot_native_auroc"] = auroc_native_pilot
        s3_ref["pilot_minus_full_auroc"] = (
            auroc_native_pilot - s3_ref["routing_auroc_full_domain"])

    # -- gate evaluation ----------------------------------------------------
    primary_row = next(r for r in per_domain_rows
                       if r["score"] == PRIMARY_ARM)
    ref_row = next(r for r in per_domain_rows
                   if r["score"] == REFERENCE_ARM)
    auroc_delta = primary_row["auroc"] - ref_row["auroc"]
    pauc_col = "pauc_fpr%02d" % int(PAUC_MAX_FPR * 100)
    pauc_delta = primary_row[pauc_col] - ref_row[pauc_col]
    fr_reduction = (ref_row["fr_s_at_matched_fa_u"]
                    - primary_row["fr_s_at_matched_fa_u"])
    fa_increase = (primary_row["fa_u_at_matched_fr_s"]
                   - ref_row["fa_u_at_matched_fr_s"])
    coverage = audit_inventory(s3_root)["coverage"]
    n_domains_cov = coverage["n_domains"]
    n_samples_cov = coverage["n_unique_samples"]

    checks = {
        "max_cos_parity": {
            "value": max_cos_diff,
            "required": "<= %g" % GATE["max_cos_parity_max_diff"],
            "pass": max_cos_diff <= GATE["max_cos_parity_max_diff"]},
        "ood_parity": {
            "value": ood_diff,
            "required": "<= %g" % GATE["ood_parity_max_diff"],
            "pass": ood_diff <= GATE["ood_parity_max_diff"]},
        "mask_replay_parity": {
            "value": bool(replay_ok),
            "required": "exact True",
            "pass": bool(replay_ok)},
        "sample_id_label_mismatch": {
            "value": mismatches if tf_index is not None else None,
            "required": "<= %d (tf_index available)"
                        % GATE["sample_id_label_mismatch_max"],
            "pass": (tf_index is not None
                     and mismatches <= GATE["sample_id_label_mismatch_max"])},
        "coverage_streams": {
            "value": coverage["n_streams"],
            "required": ">= %d" % GATE["coverage_streams_min"],
            "pass": coverage["n_streams"] >= GATE["coverage_streams_min"]},
        "coverage_domains": {
            "value": n_domains_cov,
            "required": ">= %d" % GATE["coverage_domains_min"],
            "pass": n_domains_cov >= GATE["coverage_domains_min"]},
        "coverage_samples": {
            "value": n_samples_cov,
            "required": ">= %d" % GATE["coverage_samples_min"],
            "pass": n_samples_cov >= GATE["coverage_samples_min"]},
        "auroc_delta": {
            "value": auroc_delta,
            "required": ">= %g" % GATE["auroc_delta_min"],
            "pass": auroc_delta >= GATE["auroc_delta_min"]},
        "pauc_delta": {
            "value": pauc_delta,
            "required": ">= %g" % GATE["pauc_fpr01_delta_min"],
            "pass": pauc_delta >= GATE["pauc_fpr01_delta_min"]},
        "fr_at_matched_fa_reduction": {
            "value": fr_reduction,
            "required": ">= %g" % GATE["fr_at_matched_fa_reduction_min"],
            "pass": fr_reduction >= GATE["fr_at_matched_fa_reduction_min"]},
        "fa_at_matched_fr_increase": {
            "value": fa_increase,
            "required": "<= %g" % GATE["fa_at_matched_fr_increase_max"],
            "pass": fa_increase <= GATE["fa_at_matched_fr_increase_max"]},
        "recovery_precision": {
            "value": primary_row["recovery_precision_at_fa_match"],
            "required": ">= %g" % GATE["recovery_precision_min"],
            "pass": (primary_row["recovery_precision_at_fa_match"]
                     >= GATE["recovery_precision_min"])},
        "recovery_recall": {
            "value": primary_row["recovery_recall_at_fa_match"],
            "required": ">= %g" % GATE["recovery_recall_min"],
            "pass": (primary_row["recovery_recall_at_fa_match"]
                     >= GATE["recovery_recall_min"])},
        "positive_domain_frac": {
            "value": 1.0 if auroc_delta > 0 else 0.0,
            "required": ">= %g" % GATE["positive_domain_frac_min"],
            "pass": (1.0 if auroc_delta > 0 else 0.0)
                    >= GATE["positive_domain_frac_min"]},
    }
    verdict = "GO" if all(c["pass"] for c in checks.values()) else "NO-GO"
    validity_ok = all(checks[k]["pass"] for k in
                      ("max_cos_parity", "ood_parity", "mask_replay_parity",
                       "sample_id_label_mismatch"))
    coverage_ok = all(checks[k]["pass"] for k in
                      ("coverage_streams", "coverage_domains",
                       "coverage_samples"))
    numeric_keys = ("auroc_delta", "pauc_delta", "fr_at_matched_fa_reduction",
                    "fa_at_matched_fr_increase", "recovery_precision",
                    "recovery_recall", "positive_domain_frac")
    numeric_ok = all(checks[k]["pass"] for k in numeric_keys)

    # -- write outputs ------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "per_domain_metrics.csv", per_domain_rows)
    write_csv(out_dir / "benchmark_metrics.csv", [
        {**r, "level": "benchmark", "n_domains": 1}
        for r in per_domain_rows])
    write_csv(out_dir / "operating_points.csv", op_rows)
    write_csv(out_dir / "score_stats.csv", stats_rows)
    write_csv(out_dir / "score_correlations.csv", corr_rows)
    write_csv(out_dir / "recovery.csv", [
        {"score": r["score"], "point": r["point"],
         "recovered_known": r["recovered_known"],
         "new_unknown_admitted": r["new_unknown_admitted"],
         "recovery_precision": r["recovery_precision"],
         "recovery_recall": r["recovery_recall"]}
        for r in op_rows])
    (out_dir / "validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8")
    boot_rows = []
    for name in SCORE_ORDER:
        row = {"score": name, "is_primary": name == PRIMARY_ARM}
        row.update({k: v for k, v in boot[name].items()})
        if name == REFERENCE_ARM:
            row.update({"delta_boot_mean": "", "delta_ci95_lo": "",
                        "delta_ci95_hi": "", "delta_boot_std": "",
                        "p_delta_gt_0": ""})
        boot_rows.append(row)
    write_csv(out_dir / "bootstrap.csv", boot_rows)
    np.savez_compressed(
        out_dir / "per_sample_scores.npz",
        labels=labels, sample_indices=s_idx,
        native_id_mask=native_admit.astype(np.int8),
        **{("score_" + k): np.asarray(v, dtype=np.float64)
           for k, v in scores.items()})

    summary = {
        "phase": "pilot",
        "elapsed_s": time.perf_counter() - t0,
        "env": {"python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__, "torch": torch.__version__,
                "sklearn": __import__("sklearn").__version__,
                "cuda_used": False},
        "capture_dir": str(capture_dir),
        "capture_note": "labeled limited pilot: single 3-batch domain "
                        "(192 unique samples) from preupdate_smoke_007; all "
                        "other capture dirs are duplicate re-runs of the same "
                        "samples (see coverage_audit.json). No full S3 "
                        "feature coverage is claimed.",
        "scores_fixed_a_priori": list(SCORE_ORDER),
        "primary_arm": PRIMARY_ARM,
        "primary_arm_rationale": "pre-registered class-relational score "
                                 "(top-1 cosine standardized against the "
                                 "1000-class head background)",
        "no_post_update_logits": True,
        "no_learned_fusion": True,
        "no_test_label_tuning": True,
        "labels_role": "evaluation metrics and evaluation-time matched "
                       "operating points only; never fit/select/calibrate",
        "gate_constants": GATE,
        "gate_checks": checks,
        "gate_groups": {"validity": validity_ok, "coverage": coverage_ok,
                        "numeric": numeric_ok},
        "verdict": verdict,
        "native_anchors": {"fr_s": fr_native, "fa_u": fa_native,
                           "admission_rate": admission_native},
        "primary_vs_reference": {
            "auroc_primary": primary_row["auroc"],
            "auroc_reference": ref_row["auroc"],
            "auroc_delta": auroc_delta,
            "pauc_delta": pauc_delta,
            "fr_at_matched_fa_reduction": fr_reduction,
            "fa_at_matched_fr_increase": fa_increase,
            "bootstrap": {"n_draws": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED,
                          "delta_auroc_primary_vs_native": boot[PRIMARY_ARM]},
        },
        "s3_cross_reference": s3_ref,
        "runtime_note": "CPU only; no model loaded; no GPU; no native code, "
                        "baseline, or S3 artifact modified",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("audit", "pilot"),
                        default="audit")
    parser.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--s3-root", type=Path, default=DEFAULT_S3_ROOT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "audit":
        audit = audit_inventory(args.s3_root)
        (args.out_dir / "coverage_audit.json").write_text(
            json.dumps(audit, indent=2), encoding="utf-8")
        print(json.dumps({k: audit[k] for k in
                          ("n_capture_dirs", "unique_sample_ids_union",
                           "unique_stream_domain_pairs", "coverage",
                           "conclusion")}, indent=2))
        return

    # pilot: prefer the contract-complete capture; refuse ineligible ones
    capture_dir = args.capture_dir
    if not (capture_dir.is_dir() and list(capture_dir.glob("batch_*.npz"))):
        print(json.dumps({"error": "capture dir missing or empty",
                          "capture_dir": str(capture_dir)}))
        raise SystemExit(2)
    with np.load(next(iter(sorted(capture_dir.glob("batch_*.npz")))),
                 allow_pickle=False) as z:
        missing = sorted(set(REQUIRED_FIELDS) - set(z.files))
    if missing:
        print(json.dumps({"error": "capture contract incomplete",
                          "missing_required": missing,
                          "capture_dir": str(capture_dir)}))
        raise SystemExit(2)

    batches = load_capture(capture_dir)
    summary = run_pilot(batches, capture_dir, args.out_dir, args.s3_root)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

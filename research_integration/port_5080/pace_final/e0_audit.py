"""PACE final suite E0 (PACE_FINAL_SPEC.md B; PART5_5080_PROMPT.md 1-3), CPU, read-only on all existing data.

Writes $VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/00_protocol/{dataset_manifest.csv, source_reference_manifest.csv,
environment.json, e0_checks.json} and mirrors them to research_integration/port_5080/PACE_FINAL/00_protocol/.
  - dataset manifest: every stored domain sample list (IN-C 6 streams x 15, LAION-C 6 x 6, closed IN-C 15, closed
    IN-A/R/Sketch 1 and IN-L 6): N, known/unknown, batches, unique / duplicate sample IDs, label range, sample-id hash.
  - E0.1 K2 position: rank of the ViT head W, logit -> feature -> logit reconstruction error on stored fp32 (P1 cache)
    and fp16 (harness outputs) logits, and the effect of fp16 storage on K2 (ACC / AUROC of K2(fp32) vs K2(fp16)).
  - E0.7 metric unit tests on synthetic data (ACC known-only, AUROC higher = known, ties, H, per-domain-first).
  python -B -m research_integration.port_5080.pace_final.e0_audit
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK

REPO = Path(__file__).resolve().parents[3]
E = os.environ
ROOT = Path(E["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS" / "00_protocol"
MIRROR = REPO / "research_integration/port_5080/PACE_FINAL/00_protocol"
P1 = Path(E["VRDD_P1_ROOT"]); WORK = Path(E["VRDD_WORK_ROOT"]); B5 = Path(E["VRDD_5080_ROOT"])
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]


def sha(p, n=None):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ids_hash(paths):
    return hashlib.sha256("\n".join(map(str, paths)).encode()).hexdigest()


def manifest_rows():
    sets = [("imagenet_c", st, P1 / st / "domains") for st in ST]
    sets += [("laion_c", st, B5 / "LAION_P1/P1" / st / "domains") for st in ST]
    sets += [("closed_imagenet_c", "-", WORK / "P1CLOSED/P1/places365/domains")]
    sets += [(f"closed_{ds}", "-", B5 / f"work_closed_p3/P1CLOSED_{ds}/P1/places365/domains")
             for ds in ("imagenet_a", "imagenet_r", "imagenet_sketch", "imagenet_l")]
    rows = []
    for bench, st, root in sets:
        if not root.is_dir():
            rows.append({"benchmark": bench, "stream": st, "domain": "MISSING", "source": str(root)}); continue
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            with np.load(d / "samples.npz", allow_pickle=False) as z:
                paths, y, bi = z["paths"], z["labels"], z["batch_idx"]
            kn = y >= 0
            u = len(set(paths.tolist()))
            rows.append({"benchmark": bench, "stream": st, "domain_index": int(d.name[:2]), "domain": d.name[3:],
                         "n": int(len(y)), "n_known": int(kn.sum()), "n_unknown": int((~kn).sum()), "batches": int(bi.max()) + 1,
                         "unique_ids": u, "duplicate_ids": int(len(y) - u), "label_min_known": int(y[kn].min()),
                         "label_max_known": int(y[kn].max()), "n_classes_known": int(len(np.unique(y[kn]))),
                         "known_ids_sha256": ids_hash(paths[kn]), "unknown_ids_sha256": ids_hash(paths[~kn]) if (~kn).any() else "",
                         "sample_ids_sha256": ids_hash(paths), "source": str(d / "samples.npz")})
    return rows


def k2_checks():
    W, b = FK.W, FK.B
    out = {"head": "strong_method/diag/head_vitb_augreg2_wb.npz", "head_sha256": sha(REPO / "research_integration/strong_method/diag/head_vitb_augreg2_wb.npz"),
           "W_shape": list(W.shape), "W_rank": int(np.linalg.matrix_rank(W)), "W_cond": float(np.linalg.cond(W))}
    z = np.load(P1 / "places365/domains/00_gaussian_noise/samples.npz")
    L32 = z["logits"].astype(np.float64); y = z["labels"]; kn = y >= 0
    rec = ((L32 - b) @ FK.PINV.T) @ W.T + b
    out["recon_fp32_max_abs"] = float(np.abs(rec - L32).max())
    L16 = z["logits"].astype(np.float16)
    out["fp16_storage_max_abs_logit_err"] = float(np.abs(L16.astype(np.float64) - L32).max())
    f32, f16 = (L32 - b) @ FK.PINV.T, (L16.astype(np.float64) - b) @ FK.PINV.T
    out["fp16_feature_err_rel_fro"] = float(np.linalg.norm(f16 - f32) / np.linalg.norm(f32))
    K32, K16 = FK.K2()(L32), FK.K2()(L16)
    m = lambda K: (100 * float((logsm(K).argmax(1)[kn] == y[kn]).mean()), 100 * float(roc_auc_score(kn, lse(K))))  # noqa: E731
    out["k2_fp32_acc_auroc"], out["k2_fp16_acc_auroc"] = m(K32), m(K16)
    out["k2_fp16_vs_fp32_pred_agree"] = float((K32.argmax(1) == K16.argmax(1)).mean())
    out["domain"] = "imagenet_c places365 00_gaussian_noise, A0 seed 1 (P1 cache, fp32 logits)"
    return out


def metric_tests():
    res = {}
    y = np.array([3, 1, -1, 2, -1, 0]); pred = np.array([3, 0, 5, 2, 7, 0]); kn = y >= 0
    res["acc_known_only"] = float((pred[kn] == y[kn]).mean()) == 0.75
    s = np.array([5., 4., 1., 3., 2., 6.])  # higher = known; known {5,4,3,6} > unknown {1,2}
    res["auroc_perfect"] = roc_auc_score(kn, s) == 1.0
    res["auroc_reversed"] = roc_auc_score(kn, -s) == 0.0
    res["auroc_ties_half"] = roc_auc_score(kn, np.ones(6)) == 0.5
    rng = np.random.default_rng(0); sk, su = rng.normal(1, 1, 300), rng.normal(0, 1, 200)
    mw = (np.sum(sk[:, None] > su[None]) + 0.5 * np.sum(sk[:, None] == su[None])) / (300 * 200)
    res["auroc_equals_mann_whitney"] = abs(roc_auc_score(np.r_[np.ones(300), np.zeros(200)], np.r_[sk, su]) - mw) < 1e-12
    res["h_formula"] = abs(hm(0.6, 0.9) - 2 * 0.6 * 0.9 / 1.5) < 1e-15 and hm(0.0, 0.0) == 0.0
    a, u = np.array([0.9, 0.1]), np.array([0.5, 0.9])
    per_domain = float(np.mean([hm(x, z) for x, z in zip(a, u)])); pooled = hm(a.mean(), u.mean())
    res["h_per_domain_first_differs_from_pooled"] = per_domain != pooled
    res["h_per_domain_first_value"] = round(per_domain, 6)
    res["all_pass"] = all(v for k, v in res.items() if isinstance(v, (bool, np.bool_)))
    return {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in res.items()}


def environment():
    import scipy, sklearn, timm, torch  # noqa: E401
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()  # noqa: E731
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "timm": timm.__version__, "gpu": smi, "git_commit": git("rev-parse", "HEAD"),
            "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"), "roots": {"VRDD_5080_ROOT": str(B5), "VRDD_P1_ROOT": str(P1),
            "VRDD_WORK_ROOT": str(WORK), "VRDD_DATA_ROOT": E.get("VRDD_DATA_ROOT"), "DB0_OUT": E.get("DB0_OUT")},
            "deterministic": "CUBLAS_WORKSPACE_CONFIG=:4096:8, cudnn.deterministic, use_deterministic_algorithms (harness)",
            "hosts_note": "GPU shared with another user's job for accuracy runs (user decision 2026-11-25); timing only on an idle GPU"}


def source_rows():
    import torch
    from research_integration.port_5080 import build_p1 as B
    from research_integration.port_5080 import linux_paths as LP
    st = torch.load(LP.SOURCE_STATS, map_location="cpu", weights_only=False)
    hub = Path.home() / ".cache/torch/hub/checkpoints"
    rows = [{"item": "DOCO train_info (source std/mean, CLS ViT-B/16 without prompt)", "file": str(LP.SOURCE_STATS),
             "sha256": sha(LP.SOURCE_STATS), "detail": f"std {tuple(st['std'].shape)}, mean {tuple(st['mean'].shape)}; 300 ImageNet-train "
             "images drawn by DOCO.obtain_src_stat on the 3060 (amendment A1: torch 2.11 DataLoader permutation differs)",
             "n_samples": 300},
            {"item": "ViT-B/16 checkpoint (timm vit_base_patch16_224.augreg2_in21k_ft_in1k)", "file": str(B.CHECKPOINT),
             "sha256": sha(B.CHECKPOINT), "detail": f"pinned {B.CHECKPOINT_SHA256}", "n_samples": ""},
            {"item": "ViT head W,b (K2 reconstruction)", "file": "research_integration/strong_method/diag/head_vitb_augreg2_wb.npz",
             "sha256": sha(REPO / "research_integration/strong_method/diag/head_vitb_augreg2_wb.npz"), "detail": "W 1000x768, b 1000", "n_samples": ""}]
    for f in ("dinov2_vitl14_pretrain.pth", "dinov2_vitl14_linear4_head.pth"):
        rows.append({"item": f"DINOv2 {f}", "file": str(hub / f), "sha256": sha(hub / f), "n_samples": "",
                     "detail": "official Meta torch hub dinov2_vitl14_lc (backbone + linear-4 head, 1000 classes), frozen"})
    return rows


def write_csv(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="", lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    ROOT.mkdir(parents=True, exist_ok=True); MIRROR.mkdir(parents=True, exist_ok=True)
    rows = manifest_rows()
    write_csv(ROOT / "dataset_manifest.csv", rows)
    write_csv(ROOT / "source_reference_manifest.csv", source_rows())
    (ROOT / "environment.json").write_text(json.dumps(environment(), indent=1) + "\n")
    ok = [r for r in rows if r.get("domain") != "MISSING"]
    summ = {}
    for r in ok:
        s = summ.setdefault(r["benchmark"], {"domains": 0, "n": set(), "known": set(), "unknown": set(), "batches": set(), "dup": 0})
        s["domains"] += 1; s["n"].add(r["n"]); s["known"].add(r["n_known"]); s["unknown"].add(r["n_unknown"]); s["batches"].add(r["batches"])
        s["dup"] += r["duplicate_ids"]
    summ = {k: {kk: (sorted(vv) if isinstance(vv, set) else vv) for kk, vv in v.items()} for k, v in summ.items()}
    # known set identical across the 6 streams for each IN-C / LAION domain (same ID data, only the OOD source differs)
    same_known = {}
    for bench in ("imagenet_c", "laion_c"):
        by = {}
        for r in ok:
            if r["benchmark"] == bench:
                by.setdefault(r["domain_index"], set()).add(r["known_ids_sha256"])
        same_known[bench] = all(len(v) == 1 for v in by.values())
    checks = {"dataset_summary": summ, "missing": [r for r in rows if r.get("domain") == "MISSING"],
              "known_ids_identical_across_streams": same_known, "k2": k2_checks(), "metric_tests": metric_tests()}
    (ROOT / "e0_checks.json").write_text(json.dumps(checks, indent=1, default=float) + "\n")
    for f in ("dataset_manifest.csv", "source_reference_manifest.csv", "environment.json", "e0_checks.json"):
        shutil.copy2(ROOT / f, MIRROR / f)
    print(json.dumps({k: checks[k] for k in ("dataset_summary", "known_ids_identical_across_streams", "k2", "metric_tests")}, indent=1, default=float))


if __name__ == "__main__":
    main()

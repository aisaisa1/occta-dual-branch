"""Gate B: build the leakage-safe shared protocol manifests and run checks.

Read-only with respect to all datasets and source repos.
Outputs:
  research_integration/manifests/protocol.json
  research_integration/manifests/k_pool.csv
  research_integration/manifests/novel_classes.json
  research_integration/manifests/old_classes.json
  research_integration/reports/protocol_checks.md
"""
import csv
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

REPO_IMGNET = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
sys.path.insert(0, str(REPO_IMGNET))

DATA = Path(r"D:\datasets\DOCO")
RI = Path(r"C:\Users\s2\cl try\DOCO\research_integration")
MANIFESTS = RI / "manifests"
REPORTS = RI / "reports"

STREAM_SEED = 1          # matches certified baseline runs (RNG_SEED 1)
PARTITION_SEED = 2       # protocol partitions (K pool, novel/old class draws)
CORRUPTION = "gaussian_noise"
SEVERITY = 5
K_FIT_PER_CLASS = 4
K_CAL_PER_CLASS = 1
N_NOVEL = 10
N_OLD = 100
SHOTS = 5

checks = []


def check(name, ok, detail):
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("PASS" if ok else "FAIL"), name, "-", detail)


def main():
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Places365-C: does trustworthy novel-class identity exist?
    # ------------------------------------------------------------------
    places_root = DATA / "PLACES365-C" / CORRUPTION / str(SEVERITY) / "val_256"
    place_files = sorted(p for p in places_root.iterdir() if p.is_file())
    place_dirs = [p for p in places_root.iterdir() if p.is_dir()]
    meta_candidates = list(DATA.glob("PLACES365*/*.txt")) + list(
        DATA.glob("PLACES365*/*.json")
    ) + list(places_root.glob("*.txt"))
    check(
        "places365_no_class_subfolders",
        len(place_dirs) == 0,
        f"{places_root}: dirs={len(place_dirs)}, files={len(place_files)}",
    )
    check(
        " places365_no_metadata_files",
        len(meta_candidates) == 0,
        f"metadata candidates found: {[str(p) for p in meta_candidates]}",
    )
    places_label_status = (
        "BLOCKED: Places365-C gaussian_noise/5/val_256 is a flat image dump "
        "(no class subfolders, no devkit/val.txt/json metadata anywhere under "
        "D:\\datasets\\DOCO\\PLACES365*). Filenames are sequential "
        "(Places365_val_%08d.jpg); class identity would require the official "
        "Places365 devkit which is NOT present and downloads are forbidden. "
        "U->K assimilation on Places365 would require synthesizing labels -> "
        "NOT PERMITTED."
    )

    # ------------------------------------------------------------------
    # 2. Alternative with verified identities: NINCO OOD classes
    # ------------------------------------------------------------------
    ninco_clean = DATA / "NINCO" / "NINCO_OOD_classes"
    ninco_corrupt = DATA / "NINCO_OOD_classes-C" / CORRUPTION / str(SEVERITY) / "images"
    clean_classes = sorted([p.name for p in ninco_clean.iterdir() if p.is_dir()])
    corrupt_classes = sorted([p.name for p in ninco_corrupt.iterdir() if p.is_dir()])
    check(
        "ninco_clean_corrupt_class_match",
        clean_classes == corrupt_classes and len(clean_classes) == 64,
        f"clean={len(clean_classes)} corrupt={len(corrupt_classes)} "
        f"identical={clean_classes == corrupt_classes}",
    )

    rng = np.random.RandomState(PARTITION_SEED)
    novel_idx = rng.choice(len(clean_classes), size=N_NOVEL, replace=False)
    novel_classes = [clean_classes[i] for i in sorted(novel_idx)]

    supports, test_paths_ok = {}, True
    disjoint_ok = True
    per_class_counts = {}
    for cls in novel_classes:
        cfiles = sorted(os.listdir(ninco_clean / cls))
        crfiles = sorted(os.listdir(ninco_corrupt / cls))
        check(
            f"ninco_name_1to1[{cls}]",
            cfiles == crfiles,
            f"clean={len(cfiles)} corrupt={len(crfiles)}",
        )
        sidx = np.random.RandomState(
            PARTITION_SEED * 100 + zlib.crc32(cls.encode("utf-8")) % 100000
        ).choice(len(cfiles), size=SHOTS, replace=False)
        sfiles = [cfiles[i] for i in sorted(sidx)]
        supports[cls] = [str(ninco_clean / cls / f) for f in sfiles]
        tfiles = [f for f in crfiles if f not in set(sfiles)]
        test_ok = len(set(sfiles) & set(tfiles)) == 0 and len(tfiles) > 0
        test_paths_ok = test_paths_ok and test_ok
        disjoint_ok = disjoint_ok and (set(sfiles) <= set(cfiles)) and test_ok
        per_class_counts[cls] = {"supports": SHOTS, "test": len(tfiles)}
    check("ninco_support_test_disjoint", disjoint_ok and test_paths_ok,
          f"classes={len(novel_classes)} per-class={per_class_counts}")

    novel_manifest = {
        "source": "NINCO_OOD_classes (clean supports) + NINCO_OOD_classes-C "
                  f"{CORRUPTION} sev{SEVERITY} (test)",
        "identity_basis": "verified class-folder names; NINCO classes are "
                          "non-ImageNet-1K categories by construction",
        "classes": novel_classes,
        "shots": SHOTS,
        "supports": supports,
        "test_rule": (
            "all corrupted images of the class except the corrupted twins "
            "of support files (matched by filename)"
        ),
        "per_class_counts": per_class_counts,
        "partition_seed": PARTITION_SEED,
    }
    (MANIFESTS / "novel_classes.json").write_text(
        json.dumps(novel_manifest, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 3. K pool from clean ImageNet train (valid labeled source split)
    # ------------------------------------------------------------------
    train_root = DATA / "ImageNet" / "train"
    train_classes = sorted([p.name for p in train_root.iterdir() if p.is_dir()])
    check("imagenet_train_1000_classes", len(train_classes) == 1000,
          f"classes={len(train_classes)}")
    old_rng = np.random.RandomState(PARTITION_SEED + 1)
    old_idx = old_rng.choice(len(train_classes), size=N_OLD, replace=False)
    old_classes_wnids = [train_classes[i] for i in sorted(old_idx)]

    k_rows = []
    k_ok = True
    for cls in train_classes:
        files = sorted(os.listdir(train_root / cls))
        total_needed = K_FIT_PER_CLASS + K_CAL_PER_CLASS
        if len(files) < total_needed:
            k_ok = False
            break
        idx = np.random.RandomState(
            PARTITION_SEED * 1000 + int(cls[1:7])
        ).choice(len(files), size=total_needed, replace=False)
        idx = sorted(idx)
        for j, i in enumerate(idx):
            k_rows.append({
                "path": str(train_root / cls / files[i]),
                "label": cls,
                "split": "k_fit" if j < K_FIT_PER_CLASS else "k_cal",
                "is_old_panel_class": cls in set(old_classes_wnids),
            })
    check("k_pool_built", k_ok and len(k_rows) == 1000 * (K_FIT_PER_CLASS + K_CAL_PER_CLASS),
          f"rows={len(k_rows)}")
    with open(MANIFESTS / "k_pool.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "split", "is_old_panel_class"])
        w.writeheader()
        w.writerows(k_rows)

    # old-panel supports (5-shot per old class from clean train, disjoint from k_pool via different draw offset)
    old_supports = {}
    for cls in old_classes_wnids:
        files = sorted(os.listdir(train_root / cls))
        idx = np.random.RandomState(PARTITION_SEED * 7 + int(cls[1:7])).choice(
            len(files), size=SHOTS, replace=False
        )
        old_supports[cls] = [str(train_root / cls / files[i]) for i in sorted(idx)]
    k_set = {r["path"] for r in k_rows}
    overlap = sum(1 for v in old_supports.values() for p in v if p in k_set)
    check("old_supports_disjoint_from_k_pool", overlap == 0, f"overlap={overlap}")

    old_manifest = {
        "source": "ImageNet train WNIDs (clean) as old/known classes; "
                  "shifted-known test = ImageNet-C stream samples with these labels",
        "classes": old_classes_wnids,
        "supports": old_supports,
        "shots": SHOTS,
        "partition_seed": PARTITION_SEED + 1,
    }
    (MANIFESTS / "old_classes.json").write_text(
        json.dumps(old_manifest, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 4. Stream / S-U partition rule (defined on instrumented stream order)
    # ------------------------------------------------------------------
    su_rule = {
        "S": "ImageNet-C gaussian_noise sev5, first NUM_EX=5000 in "
             "CustomImageFolder order (certified-baseline convention)",
        "U": "PLACES365-C gaussian_noise sev5 val_256, 5000-sample subset via "
             "np.random.RandomState(RNG_SEED=1) over OODImageFolder glob order",
        "cal_test_split": "by position in the delivered stream order: "
                          "index % 5 == 0 -> calibration half-position pool, "
                          "else evaluation pool (applied separately to S and U)",
        "calibration_use": (
            "cal pool labels used only for dev-calibrated operating points "
            "(threshold selected to FA_U<=5% on cal); all headline metrics "
            "reported on the eval pool; full-set metrics reported as "
            "descriptive statistics only"
        ),
        "seed": STREAM_SEED,
        "batch_size": 64,
        "num_ex": 5000,
        "num_ood": 5000,
    }
    (MANIFESTS / "su_partition.json").write_text(
        json.dumps(su_rule, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 5. Global disjointness (path-level)
    # ------------------------------------------------------------------
    all_k = [r["path"] for r in k_rows]
    all_old_sup = [p for v in old_supports.values() for p in v]
    all_novel_sup = [p for v in supports.values() for p in v]
    stream_id_root = str(DATA / "ImageNet-C" / CORRUPTION / str(SEVERITY))
    stream_ood_root = str(DATA / "PLACES365-C" / CORRUPTION / str(SEVERITY))
    check("k_and_supports_outside_stream_roots",
          all(p.startswith(str(train_root)) for p in all_k + all_old_sup),
          "K pool + old supports live under ImageNet/train only")
    check("novel_supports_outside_stream_roots",
          all(p.startswith(str(ninco_clean)) for p in all_novel_sup),
          "novel supports live under clean NINCO only")
    check("stream_roots_distinct",
          stream_id_root != stream_ood_root
          and not stream_id_root.startswith(str(train_root))
          and not stream_ood_root.startswith(str(ninco_clean)),
          f"id={stream_id_root} ood={stream_ood_root}")

    # ------------------------------------------------------------------
    # 6. protocol.json
    # ------------------------------------------------------------------
    protocol = {
        "name": "doco_ananc_ofcl_shared_protocol_v1",
        "cell": {
            "id_dataset": "ImageNet-C",
            "ood_dataset": "PLACES365-C",
            "corruption": CORRUPTION,
            "severity": SEVERITY,
            "seed": STREAM_SEED,
            "num_ex": 5000,
            "num_ood": 5000,
            "batch_size": 64,
            "note": "matches certified Table-1 ratio-50 cell except NUM_EX/OOD "
                    "may be reduced for smoke runs (recorded per run)",
        },
        "sets": {
            "K": {
                "definition": "clean labeled ImageNet train samples "
                              "(k_fit for fitting, k_cal for calibration checks)",
                "manifest": "manifests/k_pool.csv",
                "n_fit": 1000 * K_FIT_PER_CLASS,
                "n_cal": 1000 * K_CAL_PER_CLASS,
                "labels_visible": True,
                "role": "labeled source-domain fitting data (AnaNC.update / "
                        "NCM prototypes); identical for every method",
            },
            "S": {
                "definition": "ImageNet-C shifted-known stream samples "
                              "(true labels 0..999, evaluation only)",
                "labels_visible": False,
                "role": "known-side evaluation; cal/eval split by stream "
                        "position per manifests/su_partition.json",
            },
            "U": {
                "definition": "PLACES365-C stream samples (labels -1, no "
                              "class identity on disk)",
                "labels_visible": False,
                "role": "unknown-side evaluation only",
            },
            "novel": {
                "definition": "NINCO classes (verified folder identities)",
                "manifest": "manifests/novel_classes.json",
                "role": "U->K assimilation panel (Gate E, DOCO-representation "
                        "panel); 5-shot clean supports + corrupted held-out test",
            },
            "old_panel": {
                "definition": "100 ImageNet WNIDs with 5-shot clean supports",
                "manifest": "manifests/old_classes.json",
                "role": "old-class retention panel (Gate E)",
            },
        },
        "blockers": {
            "places365_novel_identity": places_label_status,
            "alternative_chosen": (
                "NINCO_OOD_classes: smallest already-prepared dataset with "
                "defensible class labels (verified folder identities, "
                "non-ImageNet classes), present locally in clean + corrupted "
                "form with 1:1 filename correspondence. Required because "
                "Places365-C carries no verifiable class identity and label "
                "synthesis is forbidden."
            ),
        },
        "invariants": [
            "no test-label leakage: S/U labels never enter fitting; cal labels "
            "only set dev-calibrated thresholds",
            "matched streams: every method consumes the same instrumented "
            "cache (identical sample order, IDs, seed)",
            "no DOCO state reset between corruptions in multi-corruption runs "
            "(single-cell runs only here)",
            "original repos untouched; all code under research_integration/",
        ],
        "comparison_classes": {
            "D0": "A/B: native DOCO scores from instrumented native run",
            "D1_D2": "B: AnaNC analytic mechanism (unmodified models/ananc.py) "
                     "on DOCO frozen raw / compensated features",
            "D3": "C: response-to-compensation diagnostic probe",
            "E0_E1": "B: NCM/no-assimilation learners on fixed representation",
            "E2": "A/B: OFCL native T1 assimilation on its native miniImageNet "
                  "protocol from verified T0 checkpoint",
            "E3": "C: OFCL MOB geometry (classfier/open_classfier + radius "
                  "rule) applied to DOCO features via external adapter",
        },
    }
    (MANIFESTS / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # report
    # ------------------------------------------------------------------
    lines = ["# Gate B — Protocol Checks", ""]
    lines.append(f"Stream seed: {STREAM_SEED}; partition seed: {PARTITION_SEED}; "
                 f"corruption: {CORRUPTION}; severity: {SEVERITY}.")
    lines.append("")
    lines.append("## Check results")
    lines.append("")
    lines.append("| check | result | detail |")
    lines.append("|---|---|---|")
    for c in checks:
        lines.append(f"| {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {c['detail']} |")
    lines.append("")
    lines.append("## Label-identity blocker (Places365) and alternative")
    lines.append("")
    lines.append(places_label_status)
    lines.append("")
    lines.append("Alternative chosen: **NINCO_OOD_classes** "
                 "(see manifests/novel_classes.json) — verified class-folder "
                 "identities, already prepared locally in clean and "
                 f"{CORRUPTION}-sev{SEVERITY} form with 1:1 filename "
                 "correspondence, disjoint from all ImageNet label space. "
                 "No labels were synthesized.")
    lines.append("")
    lines.append("## Leakage analysis")
    lines.append("")
    lines.append("- K pool and all labeled supports live under "
                 "`ImageNet/train` and clean `NINCO_OOD_classes` — never "
                 "under any stream root.")
    lines.append("- S/U stream labels are evaluation-only; the model never "
                 "receives them (native DOCO path verified in Gate A).")
    lines.append("- Calibration thresholds may use the S/U *cal* pools only; "
                 "headline metrics are computed on disjoint *eval* pools.")
    lines.append("- Novel supports are clean images; their corrupted twins "
                 "are excluded from the novel test set by filename.")
    lines.append("")
    n_fail = sum(1 for c in checks if not c["ok"])
    lines.append(f"**Verdict:** {'PROCEED' if n_fail == 0 else 'STOP'} "
                 f"({len(checks) - n_fail}/{len(checks)} checks passed).")
    (REPORTS / "protocol_checks.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{n_fail} failures out of {len(checks)} checks")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

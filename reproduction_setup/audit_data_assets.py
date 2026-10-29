"""Read-only audit of real benchmark assets; no acquisition, generation or evaluation."""
import argparse
from collections import Counter
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

SETUP = Path(__file__).resolve().parent
REPO = SETUP.parent
sys.path.insert(0, str(REPO / "imagenet"))
from conf import cfg
from octta_data import _resolve_eval_layout, IMAGENETC_OOD_DATASET_CONFIG
from PIL import Image
from torchvision.datasets.imagenet import ARCHIVE_META, load_meta_file

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
args = parser.parse_args()
root = Path(args.data_root).expanduser().resolve() if args.data_root else None
assert Path(sys.prefix).resolve() == (SETUP / ".runtime" / "mamba" / "envs" / "doco").resolve()
node = cfg.clone()
node.merge_from_file(str(REPO / "imagenet" / "cfgs" / "ood_doco.yaml"))
node.RNG_SEED = 1
if root:
    node.DATA_DIR = str(root)
order = list(node.CORRUPTION.TYPE)
assert len(order) == 15

def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()

map_path = REPO / "imagenet" / "robustbench" / "data" / "imagenet_class_to_id_map.json"
ids_path = map_path.with_name("imagenet_test_image_ids.txt")
ids5k_path = map_path.with_name("imagenet_test_image_ids_5k.txt")
mapping = json.loads(map_path.read_text())
ids = ids_path.read_text().splitlines()
ids5k = ids5k_path.read_text().splitlines()
assert len(mapping) == 1000 and set(mapping.values()) == set(range(1000))
assert all(path.split("/")[0] in mapping for path in ids)
counts_per_class = Counter(path.split("/")[0] for path in ids)
official_subset = ids[:5000]
official_class_counts = Counter(path.split("/")[0] for path in official_subset)
aux = {"map_count": len(mapping), "map_sha256": digest(map_path),
       "evaluator_list_count": len(ids), "evaluator_unique_paths": len(set(ids)),
       "evaluator_list_sha256": digest(ids_path), "evaluator_list_class_count": len(counts_per_class),
       "evaluator_list_samples_per_class": dict(Counter(counts_per_class.values())),
       "laion_5k_list_count": len(ids5k), "laion_5k_list_sha256": digest(ids5k_path),
       "lists_identical_in_order": ids == ids5k,
       "official_first_5000_class_count": len(official_class_counts),
       "official_first_5000_samples_per_class": dict(Counter(official_class_counts.values())),
       "official_first_5000_overlap_with_laion_5k": len(set(official_subset) & set(ids5k)),
       "smoke_first_64_class_count": len({p.split("/")[0] for p in ids[:64]})}
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
rows = []
checkpoint_record_path = SETUP / "checkpoint_offline_validation.json"
if checkpoint_record_path.is_file():
    checkpoint_record = json.loads(checkpoint_record_path.read_text(encoding="utf-8"))
    checkpoint_file = Path(checkpoint_record["checkpoint_path"])
    rows.append({"asset": "Exact ViT checkpoint (verified separately)",
                 "expected_path": str(checkpoint_file), "found": checkpoint_file.is_file(),
                 "structure_valid": checkpoint_record["status"] == "PASS" and checkpoint_file.is_file(),
                 "counts": f"{checkpoint_record['checkpoint_bytes']} bytes; {checkpoint_record['parameter_count']} parameters; 1000 outputs",
                 "blocking_issue": "" if checkpoint_file.is_file() else "Recorded checkpoint file no longer exists",
                 "evidence": "checkpoint_offline_validation.json"})
for asset, path, count in [("Bundled ImageNet class mapping", map_path, len(mapping)),
                            ("Bundled evaluator image list", ids_path, len(ids)),
                            ("Bundled LAION 5k image list (not this evaluator's input)", ids5k_path, len(ids5k))]:
    rows.append({"asset": asset, "expected_path": str(path), "found": True,
                 "structure_valid": True, "counts": f"{count} entries", "blocking_issue": ""})
def path_for(relative):
    return root / relative if root else None
def add(asset, relative, found=False, valid=False, counts="Not available", blocker="DATA_ROOT is unset; dataset location unconfigured", **extra):
    rows.append({"asset": asset, "expected_path": str(path_for(relative)) if root else "<DATA_ROOT>/" + relative,
                 "found": found, "structure_valid": valid, "counts": counts,
                 "blocking_issue": blocker, **extra})
def scan_images(path, recursive=True):
    iterator = path.rglob("*") if recursive else path.iterdir()
    return [p for p in iterator if p.is_file() and p.suffix.lower() in extensions]
def decode_files(paths):
    issues = []
    sizes = Counter()
    for path in paths:
        try:
            with Image.open(path) as image:
                image.convert("RGB").load()
                sizes[image.size] += 1
        except (OSError, ValueError) as error:
            issues.append({"path": str(path), "error": str(error)})
    return {"checked": len(paths), "image_sizes": {str(size): count for size, count in sizes.items()}, "errors": issues}

for asset, relative, canonical_count in [("ImageNet train (DOCO source)", "ImageNet/train", 1281167),
                                          ("ImageNet val (preparation/reference)", "ImageNet/val", 50000)]:
    path = path_for(relative)
    if path and path.is_dir():
        classes = {p.name for p in path.iterdir() if p.is_dir()}
        images = scan_images(path)
        aligned = classes == set(mapping)
        decoded = decode_files(images[:16])
        valid = aligned and len(images) == canonical_count and not decoded["errors"]
        add(asset, relative, True, valid, f"{len(classes)} class directories, {len(images)} images",
            "" if valid else "Class alignment, original split completeness or representative decode check failed",
            canonical_reference_count=canonical_count, missing_synsets=sorted(set(mapping) - classes),
            extra_directories=sorted(classes - set(mapping)), representative_decode=decoded)
    else:
        add(asset, relative, blocker="Missing original split" if root else "DATA_ROOT unset; original split not located")

meta = path_for("ImageNet/meta.bin")
devkit = path_for("ImageNet/ILSVRC2012_devkit_t12.tar.gz")
meta_valid = False
devkit_valid = False
if meta and meta.is_file():
    classes, val_wnids = load_meta_file(str(meta.parent))
    meta_valid = set(classes) == set(mapping) and len(val_wnids) == 50000
    add("ImageNet metadata", "ImageNet/meta.bin", True, meta_valid,
        f"{len(classes)} synsets, {len(val_wnids)} validation synsets",
        "" if meta_valid else "Metadata synsets/counts do not match original 1000-class ImageNet")
else:
    add("ImageNet metadata", "ImageNet/meta.bin", blocker="Absent; original devkit can generate it" if root else "DATA_ROOT unset; meta.bin not located")
if devkit and devkit.is_file():
    md5 = digest(devkit, "md5")
    devkit_valid = md5 == ARCHIVE_META["devkit"][1]
    add("ImageNet devkit (alternative to meta.bin)", "ImageNet/ILSVRC2012_devkit_t12.tar.gz", True, devkit_valid,
        f"{devkit.stat().st_size} bytes; MD5 {md5}", "" if devkit_valid else "Original torchvision devkit checksum mismatch")
else:
    add("ImageNet devkit (alternative to meta.bin)", "ImageNet/ILSVRC2012_devkit_t12.tar.gz",
        blocker="Missing; needed only when valid meta.bin is absent")

places = path_for("PLACES365/val_256")
if places and places.is_dir():
    images = scan_images(places, recursive=False)
    nested = scan_images(places)
    decoded = decode_files(images[:16])
    valid = len(images) >= 5000 and len(nested) == len(images) and not decoded["errors"]
    add("Places365 original validation", "PLACES365/val_256", True, valid,
        f"{len(images)} immediate images; {len(nested)} recursive images",
        "" if valid else "Requires flat original val_256 images and complete documented generation source",
        representative_decode=decoded, canonical_reference_count=36500)
else:
    add("Places365 original validation", "PLACES365/val_256", blocker="Missing original val_256.tar extraction for Places365-C generation")

corruptions = []
for corruption in order:
    relative_id = f"ImageNet-C/{corruption}/5"
    relative_ood = f"PLACES365-C/{corruption}/5/val_256"
    entry = {"corruption": corruption, "severity": 5, "smoke_files_ready": False, "official_files_ready": False}
    id_path, ood_path = path_for(relative_id), path_for(relative_ood)
    if root:
        _, resolved_id, configs, severity = _resolve_eval_layout(node, 5, corruption)
        assert resolved_id == id_path
        ood_config = configs["places365"]
        assert root / ood_config["path_component"] / corruption / severity / ood_config["sub_path"] == ood_path
    if id_path and id_path.is_dir():
        classes = {p.name for p in id_path.iterdir() if p.is_dir()}
        listed = [id_path / value for value in ids]
        missing = [str(path) for path in listed if not path.is_file()]
        selected = listed[:64]
        decode = decode_files([path for path in selected if path.is_file()])
        smoke_id = len(ids) >= 64 and all(p.is_file() for p in selected) and not decode["errors"]
        missing_official = [str(id_path / value) for value in official_subset if not (id_path / value).is_file()]
        official_id = len(official_subset) == 5000 and not missing_official and {p.split("/")[0] for p in official_subset}.issubset(classes)
        add("ImageNet-C " + corruption, relative_id, True, official_id,
            f"{len(classes)} synsets; {5000-len(missing_official)}/5000 selected paths; {len(ids)-len(missing)}/{len(ids)} full-list paths; {len(scan_images(id_path))} total images",
            "" if official_id else "Missing selected first-5000 paths or synset alignment; arbitrary images cannot replace list entries",
            missing_prescribed_examples=missing[:10], missing_selected_5000_examples=missing_official[:10], smoke_decode=decode)
    else:
        smoke_id = official_id = False
        add("ImageNet-C " + corruption, relative_id, blocker="Missing official corruption/severity directory")
    if ood_path and ood_path.is_dir():
        images = scan_images(ood_path, recursive=False)
        import numpy as np
        indices = np.arange(len(images))
        np.random.RandomState(1).shuffle(indices)
        decode = decode_files([images[int(i)] for i in indices[:64]])
        smoke_ood = len(images) >= 64 and not decode["errors"]
        official_ood = len(images) >= 5000
        add("Places365-C " + corruption, relative_ood, True, official_ood,
            f"{len(images)} flat images", "" if official_ood else "Fewer than 5000 flat benchmark images",
            smoke_decode=decode, provenance_verified=False,
            provenance_note="Layout/decoding alone cannot verify corruption-generation provenance; retain generator logs/source inventory")
    else:
        smoke_ood = official_ood = False
        add("Places365-C " + corruption, relative_ood, blocker="Missing matched severity-5 corrupted OOD images in flat val_256")
    entry.update(smoke_files_ready=smoke_id and smoke_ood, official_files_ready=official_id and official_ood)
    corruptions.append(entry)

candidates = [REPO / "datasets", REPO.parent / "datasets", Path.home() / "datasets",
              Path("C:/datasets"), Path("D:/datasets"), Path("D:/datasets/DOCO"),
              Path("D:/stamp_lib/datasets"), Path("/mnt/d/stamp_lib/datasets").resolve()]
candidate_evidence = [{"path": str(path), "exists": path.exists(), "is_directory": path.is_dir()} for path in candidates]
source_row = next(row for row in rows if row["asset"].startswith("ImageNet train"))
checkpoint = SETUP / "checkpoint_offline_validation.json"
checkpoint_ready = (checkpoint.is_file() and json.loads(checkpoint.read_text())["status"] == "PASS"
                    and Path(json.loads(checkpoint.read_text())["checkpoint_path"]).is_file())
source_ready = source_row["structure_valid"] and (meta_valid or devkit_valid)
verdict = "READY_FOR_REAL_SMOKE" if root and source_ready and corruptions[0]["smoke_files_ready"] and checkpoint_ready else "BLOCKED"
evidence = {"timestamp": datetime.datetime.now().astimezone().isoformat(), "verdict": verdict,
            "configured_data_root": str(root) if root else None, "data_root_process_value": os.environ.get("DATA_ROOT"),
            "scope": "Configured root and explicit standard candidate locations only; no full-drive/other-repository search",
            "candidate_locations": candidate_evidence, "bundled_auxiliary_assets": aux,
            "corruption_order": order, "source_ready": source_ready,
            "checkpoint_validation_ready": checkpoint_ready, "assets": rows, "corruptions": corruptions}
(SETUP / "data_asset_audit.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
text = ["# ImageNet-C / Places365-C data asset audit", "", "Current reproduction verdict: **" + verdict + "**.", "",
        "Configured DATA_ROOT: `" + (str(root) if root else "UNSET") + "`. No dataset acquisition, generation, smoke, or benchmark was executed.", "",
        "| Asset | Expected path | Found? | Structure valid? | Counts | Blocking issue |",
        "|---|---|---|---|---|---|"]
for row in rows:
    text.append(f"| {row['asset']} | `{row['expected_path']}` | {'Yes' if row['found'] else 'No at audited locations'} | {'Yes' if row['structure_valid'] else 'BLOCKED / not established'} | {row['counts']} | {row['blocking_issue'] or 'None'} |")
text += ["", "## Found bundled assets", "", "```json", json.dumps(aux, indent=2), "```", "",
         "The ImageNet-C evaluator reads the 50,000-entry imagenet_test_image_ids.txt, then Subset(np.arange(NUM_EX)) selects its first 5,000 entries for the official condition (first 64 for a short diagnostic). It does not read the separately named LAION 5k list. Mapping indices cover 0–999.", "",
         "## Explicit locations checked", "", "```json", json.dumps(candidate_evidence, indent=2), "```", "",
         "No automatic DATA_ROOT choice was made. Results do not assert that every directory on C: or other research repositories was searched.", "",
         "## Original evaluation sequence", "", " -> ".join(order), "",
         "## Exact missing-asset actions", "",
         "1. Select an actual root and set `$env:DATA_ROOT` in the current PowerShell session. `D:\\datasets\\DOCO` is an example, not an existing dataset.",
         "2. Obtain original ILSVRC2012 training images and devkit from the official ImageNet sources in README.md (lines 66–70). Extract per-synset training images into `<DATA_ROOT>/ImageNet/train/<wnid>/`. Keep the original devkit archive under ImageNet unless correct meta.bin already exists.",
         "3. Clean ImageNet val is documented for preparation/reference, but is not read by this target's DOCO source-statistics or ImageNet-C evaluation path. Obtain/organize it when doing clean-val checks or dataset generation that actually requires it.",
         "4. Obtain official ImageNet-C from https://zenodo.org/records/2235448 and retain all 15 corruption folders and severity 5 synset/file names. Use the checkout's prescribed image list; do not replace missing entries with other images.",
         "5. Obtain Places365 `val_256.tar` from the README source https://aistudio.baidu.com/datasetdetail/219760 and extract the flat val_256 directory into `<DATA_ROOT>/PLACES365/val_256`. Original Places365 is a preparation prerequisite; if genuine complete Places365-C already exists, evaluation does not read the clean directory.",
         "6. Generate Places365-C only with the existing `generate_one_dataset('places365')` procedure shown in next_steps.md. It preserves all 15 original functions, severity 5, Resize((224,224)), filename-relative hierarchy and default parameters. No generation was started.",
         "7. After real assets exist: `micromamba run -n doco --cwd imagenet python ../reproduction_setup/audit_data_assets.py --data-root \"$env:DATA_ROOT\"`. Resolve all relevant asset/provenance checks before Phase D.", "",
         "Counts and successful decoding alone cannot prove original dataset/corruption provenance. No source entropy-filter completion or real mixed-loader/model/metric check has been performed at this boundary.", "",
         "No runnable smoke command is issued while the verdict is BLOCKED. Exact commands and evidence for the checkpoint already completed are in installation_log.md and checkpoint_validation.json.", ""]
(SETUP / "data_asset_audit.md").write_text("\n".join(text), encoding="utf-8")
print(json.dumps(evidence, indent=2))
print("Audit completed. Verdict:", verdict)

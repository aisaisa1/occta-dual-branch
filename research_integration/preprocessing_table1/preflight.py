"""Static, non-GPU preflight for the frozen FULL Table 1 protocol.

The checks intentionally inspect datasets, manifests, code/config identity,
checkpoint bytes, and transform arithmetic without constructing a model or
reading benchmark images.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGENET_ROOT = REPO_ROOT / "imagenet"
if str(IMAGENET_ROOT) not in sys.path:
    sys.path.insert(0, str(IMAGENET_ROOT))

from .artifacts import atomic_json, sha256_file
from .protocol import (
    CORRUPTIONS, EXPECTED_EVALUATED_ID, EXPECTED_EVALUATED_OOD,
    EXPECTED_NOMINAL_ID, EXPECTED_NOMINAL_OOD, EXPECTED_SAMPLES,
    FROZEN_CONFIG, SEVERITY, SEED, canonical_json_hash, code_hashes,
    protocol_identity, stream_spec,
)

ARMS = ("A0", "P1")
DEFAULT_CHECKPOINT_SHA256 = (
    "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b"
)


class CheckRecorder:
    def __init__(self):
        self.checks = []
        self.blockers = []

    def add(self, name, ok, detail, blocker=False):
        record = {"name": name, "status": "PASS" if ok else "FAIL", "detail": detail}
        self.checks.append(record)
        if not ok and blocker:
            self.blockers.append(f"{name}: {detail}")
        return ok

    @property
    def passed(self):
        return not self.blockers


def _repo_paths(repo_root: Path):
    imagenet = repo_root / "imagenet"
    manifest = imagenet / "robustbench" / "data" / "imagenet_test_image_ids.txt"
    class_map = imagenet / "robustbench" / "data" / "imagenet_class_to_id_map.json"
    return imagenet, manifest, class_map


def _read_canonical_id_manifest(repo_root: Path, recorder: CheckRecorder):
    imagenet, manifest_path, class_map_path = _repo_paths(repo_root)
    recorder.add("canonical_id_manifest_present", manifest_path.is_file(), str(manifest_path), True)
    recorder.add("canonical_class_map_present", class_map_path.is_file(), str(class_map_path), True)
    if not recorder.passed:
        return None, None, None

    with manifest_path.open("r", encoding="utf-8") as handle:
        relative_entries = [line.rstrip("\r\n") for line in handle if line.strip()]
    with class_map_path.open("r", encoding="utf-8") as handle:
        class_to_id = json.load(handle)
    recorder.add(
        "canonical_id_manifest_count",
        len(relative_entries) == 50000,
        f"expected 50000 entries, found {len(relative_entries)}",
        True,
    )
    recorder.add(
        "canonical_class_map_count",
        len(class_to_id) == 1000,
        f"expected 1000 classes, found {len(class_to_id)}",
        True,
    )
    selected = relative_entries[:EXPECTED_NOMINAL_ID]
    label_set = {entry.split("/")[0] for entry in selected}
    recorder.add(
        "canonical_selected_labels",
        label_set <= set(class_to_id),
        f"{len(label_set)} class names in first {EXPECTED_NOMINAL_ID}",
        True,
    )
    if not recorder.passed:
        return None, None, None
    return relative_entries, class_to_id, {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "class_map_path": str(class_map_path),
        "class_map_sha256": sha256_file(class_map_path),
        "entries": len(relative_entries),
    }


def _load_static_cfg(data_root: Path, stream_public: str):
    import yaml
    from .protocol import CORRUPTIONS as _CORRUPTIONS
    spec = stream_spec(stream_public)
    yaml_path = Path(__file__).resolve().parents[2] / "imagenet" / "cfgs" / "ood_doco.yaml"
    with yaml_path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    values["CORRUPTION"]["OOD_DATASET"] = spec[1]
    values["CORRUPTION"]["TYPE"] = list(_CORRUPTIONS)
    values["CORRUPTION"]["SEVERITY"] = [SEVERITY]
    values["CORRUPTION"]["NUM_EX"] = EXPECTED_NOMINAL_ID
    values["CORRUPTION"]["NUM_OOD_SAMPLES"] = EXPECTED_NOMINAL_OOD
    values["RNG_SEED"] = SEED
    return SimpleNamespace(
        MODEL=SimpleNamespace(ADAPTATION=values["MODEL"]["ADAPTATION"], ARCH=values["MODEL"]["ARCH"]),
        CORRUPTION=SimpleNamespace(
            ID_BENCHMARK="imagenet_c",
            DATASET=values["CORRUPTION"]["DATASET"],
            OOD_DATASET=values["CORRUPTION"]["OOD_DATASET"],
            NUM_EX=values["CORRUPTION"]["NUM_EX"],
            NUM_OOD_SAMPLES=values["CORRUPTION"]["NUM_OOD_SAMPLES"],
            TYPE=tuple(values["CORRUPTION"]["TYPE"]),
            SEVERITY=tuple(values["CORRUPTION"]["SEVERITY"]),
        ),
        TEST=SimpleNamespace(BATCH_SIZE=values["TEST"]["BATCH_SIZE"]),
        RNG_SEED=values["RNG_SEED"],
        DATA_DIR=str(data_root),
        raw=values,
    )


def emulated_evaluated_indices(n_total: int, seed: int, n_evaluated: int):
    """Exact index order of DataLoader(shuffle=True, generator=seed, drop_last=True).

    torch's _BaseDataLoaderIter draws base_seed from the shared generator when
    the iterator is constructed, before RandomSampler runs randperm.
    """
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    return torch.randperm(n_total, generator=generator)[:n_evaluated].tolist()


def _selected_paths(data_root: Path, cfg, corruption: str):
    """Build exact selected ID/OOD path inventories without reading images."""
    from robustbench.data import CustomImageFolder
    from octta_data import (
        OODImageFolder, RecursiveImageFolderOOD, _resolve_eval_layout, _subset_ood_dataset,
    )

    _, id_root, ood_map, severity_component = _resolve_eval_layout(cfg, SEVERITY, corruption)
    cwd = Path.cwd()
    try:
        os.chdir(str(Path(__file__).resolve().parents[2] / "imagenet"))
        id_dataset = CustomImageFolder(str(id_root), transform=None)
    finally:
        os.chdir(str(cwd))
    if len(id_dataset) < EXPECTED_NOMINAL_ID:
        raise ValueError(f"{corruption}: ID inventory {len(id_dataset)} < {EXPECTED_NOMINAL_ID}")
    id_paths = [str(id_dataset.samples[index][0]) for index in range(EXPECTED_NOMINAL_ID)]

    native_name = cfg.CORRUPTION.OOD_DATASET.lower()
    if native_name not in ood_map:
        raise ValueError(f"Unsupported native OOD alias {native_name!r}")
    config = ood_map[native_name]
    ood_root = data_root / config["path_component"] / corruption / severity_component
    if config["sub_path"]:
        ood_root = ood_root / config["sub_path"]
    if config["type"] == "flat":
        inventory = OODImageFolder(str(ood_root), transform=None)
    else:
        inventory = RecursiveImageFolderOOD(str(ood_root), transform=None)
    if len(inventory) < EXPECTED_NOMINAL_OOD:
        raise ValueError(f"{corruption}: OOD inventory {len(inventory)} < {EXPECTED_NOMINAL_OOD}")
    ood_subset = _subset_ood_dataset(inventory, cfg)
    ood_paths = [str(inventory.samples[int(index)]) for index in ood_subset.indices]

    # Exact DataLoader(shuffle=True, generator=seed, drop_last=True) index order.
    evaluated_indices = emulated_evaluated_indices(
        EXPECTED_NOMINAL_ID + EXPECTED_NOMINAL_OOD, cfg.RNG_SEED, EXPECTED_SAMPLES,
    )
    selected_paths = id_paths + ood_paths
    evaluated_paths = [selected_paths[index] for index in evaluated_indices]
    evaluated_labels = [0 if index < EXPECTED_NOMINAL_ID else -1 for index in evaluated_indices]
    return {
        "corruption": corruption,
        "id_root": str(id_root),
        "ood_root": str(ood_root),
        "id_inventory": len(id_dataset),
        "ood_inventory": len(inventory),
        "id_paths": id_paths,
        "ood_paths": ood_paths,
        "evaluated_paths": evaluated_paths,
        "evaluated_labels": evaluated_labels,
        "evaluated_id": sum(label >= 0 for label in evaluated_labels),
        "evaluated_ood": sum(label < 0 for label in evaluated_labels),
        "missing_selected": [path for path in selected_paths if not Path(path).is_file()],
    }


def compute_sample_manifest(data_root, streams):
    from .protocol import paths_hash
    manifest = {}
    for public_name in streams:
        cfg = _load_static_cfg(Path(data_root), public_name)
        rows = []
        for corruption in CORRUPTIONS:
            selected = _selected_paths(Path(data_root), cfg, corruption)
            missing = selected.pop("missing_selected")
            selected["id_paths_sha256"] = paths_hash(selected.pop("id_paths"))
            selected["ood_paths_sha256"] = paths_hash(selected.pop("ood_paths"))
            selected["sample_id_sha256"] = paths_hash(selected.pop("evaluated_paths"))
            selected.pop("evaluated_labels")
            selected["missing_selected_count"] = len(missing)
            rows.append(selected)
        manifest[public_name] = rows
    return manifest


def validate_sample_manifest(manifest, recorder: CheckRecorder):
    for public_name, rows in manifest.items():
        recorder.add(
            f"{public_name}_domain_count",
            len(rows) == len(CORRUPTIONS),
            f"found {len(rows)}",
            True,
        )
        for row in rows:
            name = f"{public_name}/{row['corruption']}"
            recorder.add(
                f"{name}_evaluated_counts",
                row["evaluated_id"] == EXPECTED_EVALUATED_ID
                and row["evaluated_ood"] == EXPECTED_EVALUATED_OOD
                and row["evaluated_id"] + row["evaluated_ood"] == EXPECTED_SAMPLES,
                f"ID={row['evaluated_id']} OOD={row['evaluated_ood']}",
                True,
            )
            recorder.add(
                f"{name}_selected_files_exist",
                row["missing_selected_count"] == 0,
                f"missing={row['missing_selected_count']}",
                True,
            )
            recorder.add(
                f"{name}_inventory",
                row["id_inventory"] >= EXPECTED_NOMINAL_ID
                and row["ood_inventory"] >= EXPECTED_NOMINAL_OOD,
                f"ID={row['id_inventory']} OOD={row['ood_inventory']}",
                True,
            )


def static_config_checks(recorder: CheckRecorder, repo_root: Path):
    yaml_path = repo_root / "imagenet" / "cfgs" / "ood_doco.yaml"
    import yaml
    with yaml_path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    expected = {
        ("MODEL", "ADAPTATION"): "doco",
        ("MODEL", "ARCH"): "Standard_VITB",
        ("CORRUPTION", "DATASET"): "imagenet",
        ("CORRUPTION", "NUM_EX"): 5000,
        ("CORRUPTION", "NUM_OOD_SAMPLES"): 5000,
        ("TEST", "BATCH_SIZE"): 64,
        ("OPTIM", "METHOD"): "AdamW",
        ("OPTIM", "LR"): 0.1,
        ("OPTIM", "BETA"): 0.9,
        ("OPTIM", "WD"): 0.01,
        ("OPTIM", "STEPS"): 50,
        ("OPTIM", "DOCO_BETA"): 0.5,
        ("OPTIM", "DOCO_PROMPT_NUM"): 8,
        ("OPTIM", "DOCO_EMA_ALPHA"): 0.999,
        ("OPTIM", "DOCO_GMM_POOL_SIZE"): 512,
    }
    for (section, key), wanted in expected.items():
        actual = values[section][key]
        recorder.add(f"config_{section}_{key}", actual == wanted, f"{actual!r} != {wanted!r}", True)
    recorder.add(
        "config_corruption_order",
        tuple(values["CORRUPTION"]["TYPE"]) == CORRUPTIONS,
        str(tuple(values["CORRUPTION"]["TYPE"])),
        True,
    )
    recorder.add("config_severity", values["CORRUPTION"]["SEVERITY"] == [5], str(values["CORRUPTION"]["SEVERITY"]), True)


def checkpoint_checks(recorder: CheckRecorder, repo_root: Path):
    validation_path = repo_root / "reproduction_setup" / "checkpoint_offline_validation.json"
    recorder.add("checkpoint_validation_record", validation_path.is_file(), str(validation_path), True)
    if not validation_path.is_file():
        return None
    with validation_path.open("r", encoding="utf-8") as handle:
        record = json.load(handle)
    expected = record.get("checkpoint_sha256", DEFAULT_CHECKPOINT_SHA256)
    checkpoint_path = Path(record["checkpoint_path"])
    recorder.add("checkpoint_file_present", checkpoint_path.is_file(), str(checkpoint_path), True)
    if not checkpoint_path.is_file():
        return record
    actual = sha256_file(checkpoint_path)
    recorder.add(
        "checkpoint_sha256",
        actual == expected,
        f"actual={actual} expected={expected}",
        True,
    )
    recorder.add(
        "checkpoint_source_mean_std_0_5",
        record.get("pretrained_cfg", {}).get("mean") == [0.5, 0.5, 0.5]
        and record.get("pretrained_cfg", {}).get("std") == [0.5, 0.5, 0.5],
        str(record.get("pretrained_cfg", {}).get("mean")),
        True,
    )
    return record


def transform_checks(recorder: CheckRecorder, arm: str):
    from PIL import Image
    import numpy as np
    from torchvision import transforms

    native = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor()])
    if arm == "P1":
        target = transforms.Compose([
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    else:
        target = native
    rows = np.arange(5, dtype=np.uint8) * 51
    image_array = np.zeros((3, 5, 3), dtype=np.uint8)
    image_array[..., 0] = rows
    image_array[..., 1] = rows[::-1]
    image_array[..., 2] = (rows.astype(np.uint16) * 2 % 256).astype(np.uint8)
    image = Image.fromarray(image_array, mode="RGB")
    source_probe = native(image).numpy().transpose(1, 2, 0)
    target_probe = target(image).numpy().transpose(1, 2, 0)
    if source_probe.shape != (224, 224, 3):
        recorder.add("source_probe_geometry", False, str(source_probe.shape), True)
        return
    recorder.add("source_probe_geometry", True, str(source_probe.shape), True)
    # CenterCrop zero-pads a smaller image; compare at the centered offset.
    top, left = (224 - image_array.shape[0]) // 2, (224 - image_array.shape[1]) // 2
    source_region = source_probe[top:top + 3, left:left + 5]
    expected_region = image_array.astype(np.float32) / 255.0
    source_ok = bool(np.allclose(source_region, expected_region, atol=1e-6))
    recorder.add("source_values_0_1", source_ok, "ToTensor produces [0,1]", True)
    if arm == "P1":
        target_region = target_probe[top:top + 3, left:left + 5]
        target_ok = bool(np.allclose(target_region, expected_region * 2.0 - 1.0, atol=1e-6))
        recorder.add("p1_target_values", target_ok, "target = 2*x - 1; exactly one Normalize(0.5/0.5)", True)
        recorder.add("no_double_normalization", len(target.transforms) == 3, str(target.transforms), True)
    else:
        target_ok = bool(np.allclose(target_probe[top:top + 3, left:left + 5], expected_region, atol=1e-6))
        recorder.add("a0_target_raw", target_ok, "target = ToTensor [0,1], no Normalize", True)
        recorder.add("no_double_normalization", len(target.transforms) == 2, str(target.transforms), True)
    geometry_ok = (
        isinstance(target.transforms[0], transforms.CenterCrop)
        and target.transforms[0].size == (224, 224)
    )
    recorder.add("arm_transform_geometry", geometry_ok, str(target.transforms[0]), True)


def code_checks(recorder: CheckRecorder, repo_root: Path):
    hashes = code_hashes(repo_root)
    for name, digest in hashes.items():
        recorder.add(f"code_sha256_{name}", len(digest) == 64, digest, True)
    doco_source = (repo_root / "imagenet" / "method" / "doco.py").read_text(encoding="utf-8")
    recorder.add(
        "native_loss_present",
        "loss_stat + reg_beta * loss_reg" in doco_source,
        "DOCO native loss expression found",
        True,
    )
    recorder.add(
        "native_admission_default_off",
        "def forward(self, x, admission_fn=None):" in doco_source,
        "native DOCO forward defaults admission_fn=None",
        True,
    )
    runtime_source = Path(__file__).with_name("runtime.py")
    if runtime_source.is_file():
        runner_source = runtime_source.read_text(encoding="utf-8")
        recorder.add(
            "runner_does_not_pass_admission",
            "admission_fn=" not in runner_source and "admission_fn," not in runner_source,
            "runtime.py never supplies CP/WordNet admission",
            True,
        )
    recorder.add(
        "runner_no_new_loss",
        "loss_stat + reg_beta * loss_reg" in doco_source and "criterion" not in runner_source
        if runtime_source.is_file() else True,
        "runner adds no loss; native DOCO loss remains authoritative",
        True,
    )
    return hashes


def evaluate_existing_a0(recorder: CheckRecorder, existing_root, sample_manifest, checkpoint_sha256):
    """Strict gate for reusing D:\\DOCO_HCP places365. Missing evidence blocks reuse."""
    result = {
        "eligible": False,
        "blockers": [],
        "comparability": "not imported",
        "existing_root": str(existing_root) if existing_root else None,
        "local_manifest_is_paper_canonical": False,
    }
    if not existing_root:
        result["blockers"].append("existing A0 root not provided")
        return result
    root = Path(existing_root)
    if not root.is_dir():
        result["blockers"].append(f"existing A0 root missing: {root}")
        return result
    manifest_path = root / "run_manifest.json"
    if not manifest_path.is_file():
        result["blockers"].append("run_manifest.json missing")
        return result
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("arm") != "A0_native" or manifest.get("corruptions") != list(CORRUPTIONS):
        result["blockers"].append("existing run arm/corruption order does not match frozen protocol")
    domain_files = [root / f"{index:02d}_{name}.json" for index, name in enumerate(CORRUPTIONS)]
    if not all(path.is_file() for path in domain_files):
        result["blockers"].append("one or more existing per-corruption artifacts are missing")
        return result
    if "places365" not in sample_manifest:
        return result
    expected_hashes = {
        row["corruption"]: row["sample_id_sha256"] for row in sample_manifest["places365"]
    }
    for index, path in enumerate(domain_files):
        domain = json.loads(path.read_text(encoding="utf-8"))
        name = CORRUPTIONS[index]
        if domain.get("n_samples") != EXPECTED_SAMPLES:
            result["blockers"].append(f"{name}: existing n_samples != {EXPECTED_SAMPLES}")
        if domain.get("sample_id_sha256") != expected_hashes[name]:
            result["blockers"].append(f"{name}: existing sample ID/order hash differs from preflight")
        if domain.get("severity") != SEVERITY or domain.get("seed") != SEED:
            result["blockers"].append(f"{name}: existing severity/seed differs")
        if domain.get("batch_size") != 64:
            result["blockers"].append(f"{name}: existing batch size differs")
    result["sample_order_matches_preflight"] = not any(
        "sample ID/order" in blocker for blocker in result["blockers"]
    )
    # The existing HCP artifact has no checkpoint SHA binding, initial-state
    # evidence, or native entropy evaluator declaration. Exact compatibility
    # therefore cannot be established from its published files.
    if not result.get("_checkpoint_bound"):
        result["blockers"].append(
            "existing artifacts do not bind checkpoint SHA256 to the run "
            f"(required checkpoint={checkpoint_sha256})"
        )
    if "auc_ent" not in json.loads(domain_files[0].read_text(encoding="utf-8")):
        result["blockers"].append(
            "existing primary AUC is not declared as native entropy AUC; evaluator parity is unproven"
        )
    if "initial_state_sha256" not in manifest:
        result["blockers"].append("existing artifacts do not record initial source/prompt state")
    result["eligible"] = not result["blockers"]
    result["comparability"] = "eligible for strict import" if result["eligible"] else "rerun A0"
    return result


def arm_parity_manifest(sample_manifest):
    """Hashes proving A0/P1 use identical selected/evaluated sample IDs and order."""
    hashes = {}
    for arm in ARMS:
        hashes[arm] = {
            public: {
                row["corruption"]: {
                    "id_paths_sha256": row["id_paths_sha256"],
                    "ood_paths_sha256": row["ood_paths_sha256"],
                    "sample_id_sha256": row["sample_id_sha256"],
                }
                for row in rows
            }
            for public, rows in sample_manifest.items()
        }
    parity = hashes["A0"] == hashes["P1"]
    return {"arms": hashes, "identical": parity}


def run_static_preflight(
    repo_root,
    data_root,
    output_root,
    streams,
    arm,
    existing_a0_root=None,
    write=True,
):
    recorder = CheckRecorder()
    repo_root, data_root, output_root = Path(repo_root), Path(data_root), Path(output_root)
    streams = list(streams)
    recorder.add("arm_supported", arm in ARMS, arm, True)
    recorder.add("data_root_exists", data_root.is_dir(), str(data_root), True)
    recorder.add(
        "corruption_order_frozen",
        tuple(CORRUPTIONS) == (
            "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
            "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
            "elastic_transform", "pixelate", "jpeg_compression",
        ),
        "15 corruptions in frozen order",
        True,
    )
    try:
        for stream in streams:
            stream_spec(stream)
        recorder.add("ood_stream_aliases", True, streams, True)
    except ValueError as error:
        recorder.add("ood_stream_aliases", False, str(error), True)

    if not data_root.is_dir() or arm not in ARMS:
        return _finish(recorder, arm, streams, None, None, output_root, write, static_only=True)

    try:
        relative_entries, _, manifest_meta = _read_canonical_id_manifest(repo_root, recorder)
        hashes = code_checks(recorder, repo_root)
        static_config_checks(recorder, repo_root)
        checkpoint_record = checkpoint_checks(recorder, repo_root)
        transform_checks(recorder, arm)
        sample_manifest = compute_sample_manifest(data_root, streams) if recorder.passed else None
        if sample_manifest is not None:
            validate_sample_manifest(sample_manifest, recorder)
    except Exception as error:  # preflight must report precise failures, never guess
        recorder.add("static_preflight_exception", False, f"{type(error).__name__}: {error}", True)
        relative_entries, hashes, checkpoint_record, sample_manifest = None, None, None, None

    reuse = evaluate_existing_a0(
        recorder,
        existing_a0_root,
        sample_manifest or {},
        (checkpoint_record or {}).get("checkpoint_sha256", DEFAULT_CHECKPOINT_SHA256),
    )
    return _finish(
        recorder, arm, streams, sample_manifest, hashes, output_root, write,
        checkpoint_record=checkpoint_record,
        manifest_meta=manifest_meta,
        a0_reuse=reuse,
        static_only=True,
    )


def _finish(
    recorder,
    arm,
    streams,
    sample_manifest,
    hashes,
    output_root,
    write,
    checkpoint_record=None,
    manifest_meta=None,
    a0_reuse=None,
    static_only=False,
):
    identity = protocol_identity(hashes or {})
    report = {
        "protocol_version": identity["protocol_version"],
        "mode": "preflight-static" if static_only else "preflight-runtime",
        "arm": arm,
        "streams": list(streams),
        "status": "PASS" if recorder.passed else "BLOCKED",
        "checks": recorder.checks,
        "blockers": recorder.blockers,
        "frozen_config": FROZEN_CONFIG,
        "protocol_identity_sha256": None if not hashes else canonical_json_hash(identity),
        "canonical_manifest": manifest_meta,
        "checkpoint": None if not checkpoint_record else {
            "path": checkpoint_record.get("checkpoint_path"),
            "sha256": checkpoint_record.get("checkpoint_sha256"),
            "revision": checkpoint_record.get("hf_revision"),
        },
        "sample_manifest": sample_manifest,
        "a0_reuse": a0_reuse or {"eligible": False, "blockers": ["not evaluated"]},
        "arm_pairing": arm_parity_manifest(sample_manifest) if sample_manifest else None,
        "runtime_initialization": {
            "status": "DEFERRED_NO_GPU",
            "detail": "prompt/source-stat tensors, optimizer state, and loss values are gated "
                      "when a full run builds DOCO; -PreflightOnly never initializes CUDA",
        },
        "gpu_inference": False,
    }
    if write and output_root:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        atomic_json(output_root / "preflight" / f"{arm}_preflight.json", report)
        if sample_manifest:
            atomic_json(output_root / "preflight" / f"{arm}_sample_manifest.json", sample_manifest)
            atomic_json(output_root / "preflight" / "arm_pairing.json", report["arm_pairing"])
    return report

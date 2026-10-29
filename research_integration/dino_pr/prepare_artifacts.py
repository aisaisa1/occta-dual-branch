"""Prepare D0 local manifests from already downloaded official artifacts.

No network calls, CUDA, training, prediction, benchmark or baseline writes.
Use --mode weights or samples. Existing outputs are never overwritten.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import subprocess

from .artifacts import NATIVE_CLASS_MAP, REPO_ROOT, check_class_mapping, read_json, sha256_file

HERE = Path(__file__).resolve().parent
OFFICIAL_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
INDEX_URL = "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"


def write_new_json(name, payload):
    path = HERE / name
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return path


def require_new(names):
    if any((HERE / name).exists() for name in names):
        raise ValueError("Preparation outputs already exist; refusing to overwrite evidence/manifests")


def tensor_evidence(path, head=False):
    import torch
    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"weight": (1000, 1536), "bias": (1000,)} if head else {
        "patch_embed.proj.weight": (768, 3, 14, 14), "cls_token": (1, 1, 768),
        "pos_embed": (1, 1370, 768), "norm.weight": (768,),
    }
    if head and set(state) != set(expected):
        raise ValueError("Expected only official one-layer weight and bias")
    for key, shape in expected.items():
        if tuple(state[key].shape) != shape:
            raise ValueError(f"Unexpected tensor shape: {key}")
    if not head and {int(k.split(".")[1]) for k in state if k.endswith("attn.qkv.weight")} != set(range(12)):
        raise ValueError("Backbone must contain exactly 12 attention blocks")
    if any(not isinstance(v, torch.Tensor) or v.device.type != "cpu" or not torch.isfinite(v).all()
           for v in state.values()):
        raise ValueError("Expected finite CPU tensor state dict")
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path),
            "tensor_count": len(state), "tensor_elements": sum(v.numel() for v in state.values()),
            "required_shapes": {k: list(s) for k, s in expected.items()}, "all_finite": True,
            "hash_basis": "locally computed SHA256 of official HTTPS download; no publisher SHA256 claimed"}


def prepare_weights(data_root):
    names = ["head_class_order.local.json", "mapping_evidence.json", "weights_manifest.local.json",
             "native_reference_manifest.local.json", "checkpoint_evidence.json"]
    require_new(names)
    checkout = HERE / "artifacts/dinov2"
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True).strip()
    if commit != OFFICIAL_COMMIT or dirty:
        raise ValueError("Official checkout must be clean at the selected pin")
    backbone = HERE / "artifacts/dinov2_vitb14_pretrain.pth"
    head = HERE / "artifacts/dinov2_vitb14_linear_head.pth"
    tensors = {"backbone": tensor_evidence(backbone), "head": tensor_evidence(head, head=True)}
    canonical = HERE / "artifacts/imagenet_class_index.tensorflow.json"
    index = read_json(canonical)
    if set(index) != {str(i) for i in range(1000)}:
        raise ValueError("Independent canonical index is incomplete")
    order = [index[str(i)][0] for i in range(1000)]
    native = read_json(NATIVE_CLASS_MAP)
    check_class_mapping(order, native)
    # The official training dataset explicitly uses torchvision ImageFolder labels.
    from torchvision.datasets.folder import find_classes
    classes, _ = find_classes(str(data_root / "ImageNet/train"))
    check_class_mapping(classes, native)
    if classes != order:
        raise ValueError("Local ImageFolder class order differs from independent index")
    code_paths = ["dinov2/data/datasets/image_net.py", "dinov2/eval/linear.py", "dinov2/hub/classifiers.py"]
    code = {p: {"sha256": sha256_file(checkout / p),
                "url": f"https://github.com/facebookresearch/dinov2/blob/{commit}/{p}"} for p in code_paths}
    mapping_evidence = {
        "status": "PASS_CODE_AND_INDEPENDENT_METADATA", "classes": 1000, "source_commit": commit,
        "head_sha256": tensors["head"]["sha256"], "independent_index": {"url": INDEX_URL,
            "path": str(canonical), "sha256": sha256_file(canonical)},
        "official_code": code, "torchvision_find_classes_source_sha256": sha256_file(inspect.getfile(find_classes)),
        "chain": ["Official ImageNet._dump_entries uses ImageFolder(dataset_root) class_index (lines 197-207,243-247)",
                  "Official get_target returns class_index unchanged (lines 147-150)",
                  "Official linear training applies CrossEntropyLoss(outputs, labels) (line 355)",
                  "Official hub labels the released 1000-output head IMAGENET1K; no output permutation (lines 16-47,59-83)",
                  "Independent canonical index, local sorted 1000 train synsets and native DOCO agree at every index"],
        "native_map_sha256": sha256_file(NATIVE_CLASS_MAP), "automatic_remapping": False,
        "limitation": "Checkpoint tensors do not carry synset names or a publisher-signed order/checksum. No empirical labeled-image evaluation has run."}
    spec = read_json(HERE / "weights_manifest.template.json")
    spec["source_repository"].update(path="artifacts/dinov2", commit=commit)
    for key, file in (("backbone", backbone), ("head", head)):
        spec[key].update(path=file.relative_to(HERE).as_posix(), sha256=tensors[key]["sha256"])
    # Independent order, not a copy of DOCO's mapping; provenance tied to this head.
    order_path = write_new_json(names[0], order)
    write_new_json(names[1], mapping_evidence)
    spec["head_class_order"].update(path=order_path.name, sha256=sha256_file(order_path),
                                    provenance="mapping_evidence.json: official training code + independent canonical ImageNet index; all 1000 positions match")
    spec["mapping_evidence"] = {"path": "mapping_evidence.json", "sha256": sha256_file(HERE / names[1])}
    spec["note"] = "Prepared from official HTTPS downloads; local hash pins; no training or label-based output remapping"
    write_new_json(names[2], spec)
    # Reuse the exact already-validated native checkpoint; never download/modify it.
    prior = read_json(REPO_ROOT / "reproduction_setup/checkpoint_offline_validation.json")
    native_weights = Path(prior["checkpoint_path"])
    if sha256_file(native_weights) != prior["checkpoint_sha256"]:
        raise ValueError("Cached native reference no longer matches its prior verified digest")
    write_new_json(names[3], {"architecture": "vit_base_patch16_224", "checkpoint": {
        "path": str(native_weights), "sha256": prior["checkpoint_sha256"], "origin": prior["checkpoint_source"],
        "hf_revision": prior["hf_revision"]}, "usage": "optional G-P comparator, read-only existing cache"})
    write_new_json(names[4], {"prepared_at_utc": datetime.now(timezone.utc).isoformat(), "source_commit": commit,
        "official_repository": "https://github.com/facebookresearch/dinov2", "checkpoints": tensors,
        "gpu_used": False, "model_forward_executed": False})
    print(json.dumps({"status": "WEIGHTS_AND_MAPPING_PREPARED", "source_commit": commit,
                      "sha256": {k: v["sha256"] for k, v in tensors.items()}}, indent=2))


def native_index_prefix(length=10000):
    """Index-only native DataLoader semantics, without spawning image workers."""
    import torch
    from torch.utils.data import DataLoader
    loader = DataLoader(range(length), batch_size=64, shuffle=True, drop_last=True,
                        num_workers=0, generator=torch.Generator().manual_seed(1))
    indices = list(itertools.chain.from_iterable(b.tolist() for b in itertools.islice(loader, 3)))
    # DataLoader consumes base_seed before RandomSampler. Omitting that draw gives
    # a different prefix even though both operations say manual_seed(1).
    generator = torch.Generator().manual_seed(1)
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    reference = torch.randperm(length, generator=generator)[:192].tolist()
    if indices != reference or len(indices) != 192:
        raise ValueError("Native sampler prefix reconstruction failed")
    return indices


def path_order_digest(paths):
    return hashlib.sha256("\n".join(str(p).replace("\\", "/") for p in paths).encode()).hexdigest()


def prepare_samples(data_root, source_count=20000):
    import numpy as np
    import torch
    from torchvision.datasets.folder import IMG_EXTENSIONS
    names = ["source_candidates.local.json", "smoke_batches.local.json", "sample_selection_evidence.json"]
    require_new(names)
    native = read_json(NATIVE_CLASS_MAP)
    train = data_root / "ImageNet/train"
    # Same class/file sorting rule as ImageFolder; no pixels, labels or scores
    # are consulted to choose the permutation positions.
    source_inventory = []
    for synset in sorted(p.name for p in train.iterdir() if p.is_dir()):
        if synset not in native:
            raise ValueError(f"Unrecognized train folder: {synset}")
        for directory, _, files in sorted(os.walk(train / synset, followlinks=True)):
            source_inventory.extend(Path(directory).relative_to(train) / f for f in sorted(files)
                                    if f.lower().endswith(IMG_EXTENSIONS))
    if source_count < 300 or len(source_inventory) < source_count:
        raise ValueError("Not enough source candidates for the requested fixed budget")
    chosen = torch.randperm(len(source_inventory), generator=torch.Generator().manual_seed(1))[:source_count].tolist()
    source_rows = []
    for i in chosen:
        relative = source_inventory[i]
        source_rows.append({"sample_id": f"imagenet-train/{relative.stem}",
                            "path": str(train / relative), "label": native[relative.parts[0]]})

    index_file = REPO_ROOT / "imagenet/robustbench/data/imagenet_test_image_ids.txt"
    with index_file.open(encoding="utf-8") as handle:
        id_relpaths = [line.strip() for line in handle if line.strip()][:5000]
    id_root = data_root / "ImageNet-C/gaussian_noise/5"
    ood_root = data_root / "PLACES365-C/gaussian_noise/5/val_256"
    # Preserve actual native OODImageFolder glob order; do NOT silently sort it.
    ood_inventory = [p for p in ood_root.glob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]]
    if len(id_relpaths) != 5000 or len(ood_inventory) < 5000:
        raise ValueError("Native stream-start 5000/5000 pool is unavailable")
    permutation = np.arange(len(ood_inventory))
    np.random.RandomState(1).shuffle(permutation)
    ood_subset = [ood_inventory[i] for i in permutation[:5000]]
    prefix = native_index_prefix()
    smoke_rows = []
    for index in prefix:
        if index < 5000:
            relative = Path(id_relpaths[index])
            path, label = id_root / relative, native[relative.parts[0]]
            identity = f"imagenet-val/{relative.stem}"
        else:
            path, label = ood_subset[index - 5000], -1
            identity = f"places365/{path.stem}"
        smoke_rows.append({"sample_id": identity, "path": str(path), "label": label,
                           "combined_index": index, "sha256": sha256_file(path)})
    if {s["sample_id"] for s in source_rows} & {s["sample_id"] for s in smoke_rows}:
        raise ValueError("Source/smoke identity overlap")
    common = {"schema_version": 1, "seed": 1, "selection_uses_model_scores": False,
              "selection_uses_target_labels": False, "labels_role": "metadata only, never returned to model"}
    source_spec = {**common, "purpose": "clean ImageNet train candidate order, not accepted source set",
                   "selection": "first 20000 positions of local-generator seed-1 randperm over sorted ImageFolder inventory",
                   "total_train_images": len(source_inventory), "samples": source_rows}
    smoke_spec = {**common, "purpose": "first 3 native stream-start batches, not benchmark",
                  "benchmark": "imagenet_c", "ood_dataset": "places365", "corruption": "gaussian_noise",
                  "severity": 5, "batch_size": 64, "expected_samples": 192,
                  "selection": "native 5000-ID + RandomState(1) 5000-OOD pool, DataLoader seed 1 including base_seed draw",
                  "samples": smoke_rows}
    # Metadata-only count diagnostics are computed AFTER selection, never used
    # to balance batches or choose known classes.
    evidence = {"gpu_used": False, "model_forward_executed": False,
        "source": {"candidate_count": len(source_rows), "total_train_images": len(source_inventory),
                   "inventory_order_sha256": path_order_digest(source_inventory),
                   "accepted_after_entropy_filter": "NOT_MEASURED", "labels_used_for_selection": False},
        "smoke": {"sample_count": 192, "native_combined_indices": prefix,
                  "id_count": sum(r["label"] >= 0 for r in smoke_rows),
                  "ood_count": sum(r["label"] == -1 for r in smoke_rows),
                  "ood_inventory_count": len(ood_inventory),
                  "ood_native_inventory_order_sha256": path_order_digest([p.name for p in ood_inventory]),
                  "ood_subset_indices_sha256": path_order_digest(permutation[:5000].tolist()),
                  "image_bytes_sha256_recorded": True, "index_only_loader_workers": 0,
                  "native_loader_workers": 4, "order_check": "matches explicit base_seed draw + randperm; no image workers needed"},
        "baseline_inputs": {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in (
            index_file, NATIVE_CLASS_MAP, REPO_ROOT / "imagenet/robustbench/loaders.py", REPO_ROOT / "imagenet/octta_data.py")}}
    source_path = write_new_json(names[0], source_spec)
    smoke_path = write_new_json(names[1], smoke_spec)
    evidence["source_manifest_sha256"] = sha256_file(source_path)
    evidence["smoke_manifest_sha256"] = sha256_file(smoke_path)
    write_new_json(names[2], evidence)
    print(json.dumps({"status": "SAMPLE_MANIFESTS_PREPARED", "source_candidates": len(source_rows),
                      "train_images": len(source_inventory), "smoke": evidence["smoke"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["weights", "samples"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "weights":
        prepare_weights(args.data_root.resolve())
    else:
        prepare_samples(args.data_root.resolve())


if __name__ == "__main__":
    main()

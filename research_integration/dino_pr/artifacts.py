"""Local-only artifact verification. No downloads, guessed hashes or label remapping."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_CLASS_MAP = REPO_ROOT / "imagenet/robustbench/data/imagenet_class_to_id_map.json"
SYNSET = re.compile(r"n[0-9]{8}\Z")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def class_order(mapping):
    """Accept ordered synsets or synset->index; require exactly ImageNet-1k."""
    if isinstance(mapping, list):
        ordered = mapping
    elif isinstance(mapping, dict):
        if any(type(i) is not int for i in mapping.values()):
            raise ValueError("Class indices must be integers")
        if sorted(mapping.values()) != list(range(1000)):
            raise ValueError("Class indices must cover 0..999 exactly once")
        ordered = [synset for synset, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    else:
        raise ValueError("Expected ordered synsets or synset->index map")
    if len(ordered) != 1000 or len(set(ordered)) != 1000:
        raise ValueError("Expected 1000 unique head output classes")
    if any(not isinstance(s, str) or not SYNSET.fullmatch(s) for s in ordered):
        raise ValueError("Class mapping must use synsets, not display names")
    return ordered


def check_class_mapping(head_mapping, native_mapping):
    head, native = class_order(head_mapping), class_order(native_mapping)
    if head != native:
        first = next(i for i in range(1000) if head[i] != native[i])
        raise ValueError(f"Head/native class-order mismatch at output {first}; no auto-remapping")
    return {"classes": 1000, "order_matches_native": True}


def verify_file(entry, base):
    path, digest = entry.get("path"), entry.get("sha256")
    if not path or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Local artifact path and trusted lowercase SHA256 are required")
    local = Path(path)
    local = (base / local).resolve() if not local.is_absolute() else local.resolve()
    if not local.is_file():
        raise ValueError(f"Missing local artifact: {local}")
    if sha256_file(local) != digest:
        raise ValueError(f"SHA256 mismatch: {local}")
    return local


def verify_manifest(path):
    """Fail before constructing a model if any required evidence is missing."""
    path = Path(path).resolve()
    spec = read_json(path)
    if spec.get("schema_version") != 1 or spec.get("architecture") != "dinov2_vitb14":
        raise ValueError("Expected schema 1 and non-register dinov2_vitb14")
    if spec.get("head_layers") != 1:
        raise ValueError("D0 supports only the 1536-D 1-layer pretrained head")
    if spec.get("input_size") != 224 or spec.get("num_prompts") != 8:
        raise ValueError("D0 fixes input_size=224 and num_prompts=8")
    paths = {name: verify_file(spec[name], path.parent)
             for name in ("backbone", "head", "head_class_order")}
    if not spec["head_class_order"].get("provenance"):
        raise ValueError("Head class-order provenance is required; shape alone is not evidence")
    mapping = check_class_mapping(read_json(paths["head_class_order"]), read_json(NATIVE_CLASS_MAP))
    source = spec["source_repository"]
    if not source.get("path") or not re.fullmatch(r"[0-9a-f]{40}", source.get("commit") or ""):
        raise ValueError("A local official DINOv2 checkout and pinned 40-character commit are required")
    checkout = (path.parent / source["path"]).resolve()
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    if commit != source["commit"] or dirty.strip():
        raise ValueError("Local DINOv2 checkout must match the pin and be clean")
    if not (checkout / "hubconf.py").is_file():
        raise ValueError("Expected official DINOv2 local hubconf.py")
    if spec.get("mapping_evidence"):
        evidence = read_json(verify_file(spec["mapping_evidence"], path.parent))
        if (evidence.get("head_sha256") != spec["head"]["sha256"]
                or evidence.get("source_commit") != commit
                or evidence.get("native_map_sha256") != sha256_file(NATIVE_CLASS_MAP)):
            raise ValueError("Mapping evidence does not bind this head, source pin and native map")
    return spec, paths, checkout, {**mapping, "native_class_map_sha256": sha256_file(NATIVE_CLASS_MAP)}

"""Verified source-only class rivals and differentiable source margin risk."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research_integration.hguc_e0.run_e0 import DATA, HERE as E0, MAPPING, REPO, sha

EMBED = Path(r"D:\audit\visual_cluster_audit\embeddings")
ANALYSIS = Path(r"D:\audit\visual_cluster_audit\feature_analysis")
CLASSES = np.random.RandomState(1505).choice(1000, size=12, replace=False).astype(int)


def pair_distance(a, b, ancestors, depths):
    left, right = ancestors[int(a)], ancestors[int(b)]
    shared = left.keys() & right.keys()
    if not shared:
        raise ValueError("disconnected ImageNet noun classes")
    return min(left[k] + right[k] for k in shared), max(depths[k] for k in shared)


def rivals(prototypes, ancestors, depths):
    unit = prototypes / np.linalg.norm(prototypes, axis=1, keepdims=True)
    permutation = np.random.RandomState(1511).permutation(1000)
    result = {"flat": [], "hier": [], "shuffled": []}
    for c in CLASSES:
        cosine = unit @ unit[c]
        cosine[c] = -np.inf
        result["flat"].append(int(np.argmax(cosine)))
        for arm, mapping in (("hier", np.arange(1000)), ("shuffled", permutation)):
            best = min((pair_distance(mapping[c], mapping[j], ancestors, depths)[0],
                        -pair_distance(mapping[c], mapping[j], ancestors, depths)[1],
                        -float(cosine[j]), int(j))
                       for j in range(1000) if j != c)
            result[arm].append(best[-1])
    return result


def source_margin(features, correct, rival):
    unit = F.normalize(features[:, 0] if features.ndim == 3 else features, dim=-1)
    return (unit * F.normalize(correct, dim=-1)).sum(1) - (unit * F.normalize(rival, dim=-1)).sum(1)


def margin_risk(features, correct, rival, reference, tau=0.1):
    margin = source_margin(features, correct, rival)
    return (tau * F.softplus((reference.detach() - margin) / tau)).mean()


def margin_diagnostic(features, correct, rival, reference):
    gap = reference - source_margin(features, correct, rival)
    return {"violations": int((gap > 0).sum().item()),
            "mean_shortfall": float(gap.clamp_min(0).mean().item()),
            "mean_margin": float((reference - gap).mean().item())}


def verify_source_assets():
    native = json.loads((EMBED / "NATIVE_EXTRACTION_PROVENANCE.json").read_text(encoding="utf-8"))
    selection = json.loads((EMBED / "SELECTION_PROVENANCE.json").read_text(encoding="utf-8"))
    analysis = json.loads((ANALYSIS / "ANALYSIS_PROVENANCE.json").read_text(encoding="utf-8"))
    export = json.loads((E0 / "E0_WORDNET_ANCESTORS.json").read_text(encoding="utf-8"))
    assert native["model_metadata"]["checkpoint_sha256"] == "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b"
    assert export["wordnet_version"] == "3.0" and export["mapping_sha256"] == sha(MAPPING)
    assert native["selection_provenance_sha256"] == sha(EMBED / "SELECTION_PROVENANCE.json")
    paths = {
        "calibration": EMBED / "native_source_calibration.npy",
        "prototype": EMBED / "native_source_prototype.npy",
        "class_prototype": ANALYSIS / "native_class_prototypes.npy",
        "manifest": EMBED / "SOURCE_SELECTION.csv",
    }
    for key, reference in (("calibration", native["outputs"]["source_calibration"]["sha256"]),
                           ("prototype", native["outputs"]["source_prototype"]["sha256"]),
                           ("class_prototype", analysis["outputs"]["native_class_prototypes.npy"]["sha256"]),
                           ("manifest", selection["outputs"]["source_manifest_sha256"])):
        assert sha(paths[key]) == reference, key
    source = np.load(paths["calibration"], mmap_mode="r")
    prototype_source = np.load(paths["prototype"], mmap_mode="r")
    prototypes = np.load(paths["class_prototype"])
    assert source.shape == (10000, 768) and prototype_source.shape == (20000, 768)
    assert prototypes.shape == (1000, 768) and np.isfinite(prototypes).all()
    assert np.allclose(np.linalg.norm(prototypes, axis=1), 1., atol=2e-6)
    with paths["manifest"].open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    cal = sorted((row for row in rows if row["pool"] == "calibration"), key=lambda row: int(row["row_in_pool"]))
    assert len(cal) == 10000
    selected = []
    for c in CLASSES:
        row = next(row for row in cal if int(row["label"]) == c)
        assert row["wnid"] == export["wnids"][c]
        old = r"D:\datasets\DOCO"
        assert row["source_path"].startswith(old)
        current = DATA / row["source_path"][len(old):].lstrip("\\/").replace("\\", "/")
        assert current.is_file() and sha(current) == row["image_sha256"]
        selected.append({"class": int(c), "row": int(row["row_in_pool"]),
                         "wnid": row["wnid"], "path": str(current),
                         "sha256": row["image_sha256"]})
    result = rivals(prototypes.copy(), export["ancestors"], export["ancestor_depth"])
    if len(set(result["hier"]) - set(result["shuffled"])) == 0:
        raise RuntimeError("real and shuffled taxonomy rivals do not differ")
    return {"selected": selected, "rivals": result,
            "raw_features": np.stack([source[row["row"]] for row in selected]).copy(),
            "prototypes": prototypes, "class_indices": CLASSES.tolist(),
            "source_hashes": {k: sha(p) for k, p in paths.items()},
            "wordnet_archive_sha256": json.loads((E0 / "E0_AUDIT.json").read_text())["wordnet_archive_sha256"]}

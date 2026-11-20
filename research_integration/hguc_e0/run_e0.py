"""CPU-only cache audit and hierarchy diagnosis; update phase is a separate module."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = Path(r"E:\DOCO")
CACHE = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1")
MAPPING = REPO / "imagenet/robustbench/data/imagenet_class_to_id_map.json"
INDEPENDENT_MAPPING = REPO / "research_integration/dino_pr/artifacts/imagenet_class_index.tensorflow.json"
if not INDEPENDENT_MAPPING.is_file():
    INDEPENDENT_MAPPING = REPO / "DOCO_RESEARCH_ARCHIVE/REPORTS_AND_CONFIGS/repository/research_integration/dino_pr/artifacts/imagenet_class_index.tensorflow.json"
PROTOCOL_HASH = "bdde0a381bc11ce82e822ce9bc46d7a8a8beab32087fc81bd0c2486b2ecb07fd"
CORRUPTIONS = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
               "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
               "elastic_transform", "pixelate", "jpeg_compression")
STREAMS = ("places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco")
FIELDS = ("logits", "labels", "preds", "native_routing_mask", "score_ent", "score_mls",
          "score_energy", "score_msp", "paths", "batch_idx", "losses_raw", "losses_new", "losses_adapt")
FIELD_SHAPES = {
    "logits": [9984, 1000], "labels": [9984], "preds": [9984],
    "native_routing_mask": [9984], "score_ent": [9984], "score_mls": [9984],
    "score_energy": [9984], "score_msp": [9984], "paths": [9984],
    "batch_idx": [9984], "losses_raw": [156], "losses_new": [156],
    "losses_adapt": [156],
}
SAMPLE_WNID = re.compile(r"[\\/](n\d{8})[\\/]")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for part in iter(lambda: file.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def domain_path(stream, index):
    return CACHE / stream / "domains" / f"{index:02d}_{CORRUPTIONS[index]}"


def mapping_and_wordnet():
    from nltk.corpus import wordnet as wn

    assert wn.get_version() == "3.0", wn.get_version()
    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    independent = json.loads(INDEPENDENT_MAPPING.read_text(encoding="utf-8"))
    assert len(mapping) == 1000 and sorted(mapping.values()) == list(range(1000))
    by_index = [None] * 1000
    for key, index in mapping.items():
        assert re.fullmatch(r"n\d{8}", key)
        by_index[index] = key
        assert independent[str(index)][0] == key
        assert wn.synset_from_pos_and_offset("n", int(key[1:])).offset() == int(key[1:])
    train = sorted(p.name for p in (DATA / "ImageNet/train").iterdir() if p.is_dir())
    assert len(train) == 1000 and train == by_index
    return by_index, wn


class Hierarchy:
    def __init__(self, by_index, wordnet):
        self.nodes = [wordnet.synset_from_pos_and_offset("n", int(s[1:])) for s in by_index]
        self.depth = [node.max_depth() for node in self.nodes]
        self.ancestors = [self._upward(node) for node in self.nodes]

    @staticmethod
    def _upward(node):
        distances = {node: 0}
        queue = deque([node])
        while queue:
            current = queue.popleft()
            for parent in current.hypernyms() + current.instance_hypernyms():
                if parent not in distances or distances[parent] > distances[current] + 1:
                    distances[parent] = distances[current] + 1
                    queue.append(parent)
        return distances

    @lru_cache(maxsize=None)
    def pair(self, true, pred):
        a, b = self.ancestors[true], self.ancestors[pred]
        common = a.keys() & b.keys()
        if not common:
            raise ValueError(f"WordNet noun roots disconnected for {true}/{pred}")
        lca = max(common, key=lambda item: (item.max_depth(), -item.offset()))
        shortest = min(a[node] + b[node] for node in common)
        similarity = 2 * (lca.max_depth() + 1) / (self.depth[true] + self.depth[pred] + 2)
        return int(shortest), int(lca.max_depth()), float(similarity)


def validate_domain(directory, by_index, load_logits=False):
    complete = json.loads((directory / "COMPLETE.json").read_text(encoding="utf-8"))
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    assert complete["status"] == "COMPLETE" and complete["arm"] == "P1"
    assert complete["protocol_hash"] == metrics["protocol_hash"] == PROTOCOL_HASH
    assert complete["counts"] == {"batches": 156, "known": 4992, "samples": 9984, "unknown": 4992}
    assert sha(directory / "samples.npz") == complete["artifacts"]["samples.npz"]
    with np.load(directory / "samples.npz", allow_pickle=False) as z:
        assert tuple(z.files) == FIELDS, (directory, z.files)
        for field, shape in FIELD_SHAPES.items():
            assert list(z[field].shape) == shape, (directory, field, z[field].shape)
        labels = z["labels"]
        preds = z["preds"]
        paths = z["paths"]
        assert labels.shape == preds.shape == paths.shape == (9984,)
        assert np.all((labels == -1) | ((0 <= labels) & (labels < 1000)))
        assert np.all((0 <= preds) & (preds < 1000))
        assert (labels >= 0).sum() == 4992
        assert hashlib.sha256("\n".join(paths).encode("utf-8")).hexdigest() == complete["sample_id_sha256"]
        for label, path in zip(labels[labels >= 0], paths[labels >= 0]):
            match = SAMPLE_WNID.search(path)
            assert match and match.group(1) == by_index[label], (directory, label, path)
        for path in (paths[0], paths[len(paths)//2], paths[-1]):
            assert Path(str(path).replace(r"D:\datasets\DOCO", str(DATA))).is_file(), path
        assert np.array_equal(z["batch_idx"], np.repeat(np.arange(156), 64))
        assert z["logits"].shape == (9984, 1000)
        assert z["native_routing_mask"].shape == (9984,)
        assert np.isin(z["native_routing_mask"], (0, 1)).all()
        assert len(z["losses_adapt"]) == 156
        if load_logits:
            logits = z["logits"]
            assert np.isfinite(logits).all() and np.array_equal(logits.argmax(1), preds)
            assert hashlib.sha256(np.ascontiguousarray(logits).tobytes()).hexdigest() == metrics["logits_sha256"]
            assert abs(float((preds[labels >= 0] == labels[labels >= 0]).mean()) - metrics["acc"]) < 1e-7
            return {key: z[key] for key in FIELDS}
    return None


def audit_and_thresholds():
    by_index, wordnet = mapping_and_wordnet()
    hierarchy = Hierarchy(by_index, wordnet)
    distances = []
    per_domain = []
    for stream in STREAMS:
        initial = json.loads((CACHE / stream / "INITIAL_STATE.json").read_text(encoding="utf-8"))
        assert initial["protocol_hash"] == PROTOCOL_HASH
        assert initial["config_identity"]["target_transform"]["normalization_count"] == 1
        for index, corruption in enumerate(CORRUPTIONS):
            directory = domain_path(stream, index)
            validate_domain(directory, by_index, load_logits=False)
            with np.load(directory / "samples.npz", allow_pickle=False) as z:
                labels, preds = z["labels"], z["preds"]
                errors = (labels >= 0) & (preds != labels)
                pairs, counts = np.unique(np.stack((labels[errors], preds[errors]), axis=1),
                                          return_counts=True, axis=0)
                for (a, b), count in zip(pairs, counts):
                    distances.extend([hierarchy.pair(int(a), int(b))[0]] * int(count))
                per_domain.append((stream, corruption, int(errors.sum()),
                                   int(((labels >= 0) & (preds == labels)).sum())))
    q1, q2 = np.quantile(np.asarray(distances), [1/3, 2/3], method="higher").astype(int)
    assert q1 < q2, (q1, q2)
    import torch
    boundary = domain_path("places365", 3) / "boundary_state.pt"
    state = torch.load(boundary, map_location="cpu", weights_only=False)
    assert state["meta"]["protocol_hash"] == PROTOCOL_HASH
    assert state["meta"]["arm"] == "P1" and state["completed_domain_index"] == 3
    assert state["schema"] == "doco-table1-boundary-v2"
    wordnet_archive = Path(str(wordnet._root).split(".zip", 1)[0] + ".zip")
    assert wordnet_archive.is_file()
    audit = {
        "git_head": "990b595e63f14ce80a4fc1c0bd289babaa803888",
        "python": sys.version.split()[0], "numpy": np.__version__, "wordnet": wordnet.get_version(),
        "wordnet_source": str(wordnet._root),
        "wordnet_archive_sha256": sha(wordnet_archive),
        "mapping_path": str(MAPPING), "mapping_sha256": sha(MAPPING),
        "independent_mapping_path": str(INDEPENDENT_MAPPING),
        "mapping_matches_independent_and_sorted_train_folders": True,
        "wordnet_coverage": 1000,
        "cache": str(CACHE), "clean_data_root": str(DATA),
        "cached_path_root": r"D:\datasets\DOCO", "sampled_clean_paths_exist": True,
        "protocol_hash": PROTOCOL_HASH, "arm": "P1", "seed": 1,
        "severity": 5, "streams": len(STREAMS), "corruptions": len(CORRUPTIONS),
        "domains_checked": len(per_domain), "rows": len(per_domain) * 9984,
        "known_error_occurrences": len(distances), "known_correct_occurrences": sum(x[3] for x in per_domain),
        "tercile_distance_cutpoints": [int(q1), int(q2)],
        "sample_fields": list(FIELDS), "sample_shapes": FIELD_SHAPES,
        "native_routing_cosine_score_available": False,
        "per_sample_feature_distance_available": False,
        "per_sample_before_after_update_available": False,
        "source_stats_available_in_boundary": len(state["train_info"]) == 2,
        "boundary_schema": state["schema"], "boundary_prompt_shape": list(state["mutable_model"]["model.prompts"].shape),
        "boundary_fifo_length": len(state["ood_scores_pool"]),
        "boundary_has_optimizer": "optimizer" in state, "boundary_rng_fields": list(state["rng"]),
        "boundary_checkpoint_sha256": state["meta"]["checkpoint_sha256"],
    }
    (HERE / "E0_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    audit_report = f"""# E0 input audit (CPU-only)

- Cache: `{CACHE}`, validated {len(per_domain)}/90 P1 domains with `COMPLETE.json` artifact SHA256, protocol hash, exact shapes, class index range, sample path-order SHA256 and per-known path WNID equality. Each has 4,992 known + 4,992 unknown, 156 batches of 64; {len(per_domain)*9984:,} domain occurrences. Cached paths name `D:\\datasets\\DOCO`; sampled corresponding paths exist under the requested `{DATA}`. This does not prove byte equivalence of every D/E image.
- `logits[9984,1000]`; labels, preds, routing mask, negative-entropy/MLS/energy/MSP scores, paths and batch indices `[9984]`; and three per-batch loss arrays `[156]` are available. All 13 field shapes were checked for all 90 domains (machine-readable schema in `E0_AUDIT.json`). Full-logit hash, argmax, and ACC were checked for all 90 in Phase B. No individual raw CLS feature distance or native cosine routing score is in these files.
- ImageNet-1K mapping: `{MAPPING}` SHA256 `{audit['mapping_sha256']}`, exact agreement at all 1,000 indices with independent TF class-index artifact and sorted `{DATA}\\ImageNet\\train` WNIDs. First five: {by_index[:5]}.
- WordNet: NLTK Princeton 3.0 at `{wordnet._root}` (archive SHA256 `{audit['wordnet_archive_sha256']}`); all 1,000 offsets resolve. Multiple hypernym paths and unequal depths are accounted for. No source frequencies exist for an IC metric.
- Native P1: source and target normalized to 0.5 mean/std; seed 1, severity 5, batch 64, 300 source stats, 50-step bootstrap. `places365` post-defocus boundary `{boundary}` schema `{state['schema']}` includes prompt {tuple(state['mutable_model']['model.prompts'].shape)}, optimizer, saved prompt stats, FIFO ({len(state['ood_scores_pool'])}), source mean/std, and Python/NumPy/Torch/CUDA RNG; checkpoint SHA256 `{state['meta']['checkpoint_sha256']}`. Checkpoint contents were inspected on CPU only.
- Cache quantiles for error distance (not tuned on utility): q1={q1}, q2={q2}, {len(distances):,} wrong-known domain occurrences. Repeated physical identities across conditions remain dependent.
- Existing `E:\\DOCO_UTILITY_SPRINT` event-level H changes are aggregate by batch and do not identify each contributing sample's pre-update prediction/hierarchy. M1-v2 branch results have aggregate matched contrasts, not a joinable sample-level hierarchy-to-utility observation. These cannot establish H1/H2/H3 offline. No pre/post logits, per-sample gradients, or effective update utility were inferred from P1 online logits.
- `D:\\DOCO_CONTINUAL_ROUTING_AUDIT` and `D:\\DOCO_ROUTING_AUDIT` contain audit summaries/caches, but no P1-equivalent sample-level update outcomes. A0 or SCDC caches cannot be mixed into P1 branches.

**Offline feasible:** hierarchy/error composition, confidence and entropy, native admission, matched descriptive groups. **Not offline identifiable:** incremental update utility, gradient contribution, causal OOD preservation, matched native-cosine/feature-distance adjustment.
"""
    (HERE / "E0_INPUT_AUDIT.md").write_text(audit_report, encoding="utf-8")
    return audit, hierarchy, by_index


def groups_for_samples(labels, preds, hierarchy, cutpoints):
    groups = np.full(len(labels), "G4", dtype="<U2")
    distances = np.full(len(labels), np.nan)
    lca_depth = np.full(len(labels), np.nan)
    similarity = np.full(len(labels), np.nan)
    known = labels >= 0
    groups[known & (labels == preds)] = "G0"
    wrong = known & (labels != preds)
    pairs, inverse = np.unique(np.stack((labels[wrong], preds[wrong]), axis=1),
                               axis=0, return_inverse=True)
    values = np.array([hierarchy.pair(int(a), int(b)) for a, b in pairs])
    distances[wrong], lca_depth[wrong], similarity[wrong] = values[inverse].T
    q1, q2 = cutpoints
    groups[wrong & (distances <= q1)] = "G1"
    groups[wrong & (distances > q1) & (distances <= q2)] = "G2"
    groups[wrong & (distances > q2)] = "G3"
    assert not np.any(wrong & (groups == "G4"))
    return groups, distances, lca_depth, similarity


def mean_or_none(x):
    return float(np.mean(x)) if len(x) else None


def smd(x, y):
    if not len(x) or not len(y):
        return None
    spread = float(np.sqrt((np.var(x) + np.var(y)) / 2))
    return float((np.mean(x) - np.mean(y)) / spread) if spread > 0 else None


MATCH_FIELDS = ("stream", "corruption", "severity", "comparison", "g1_count",
                "control_count", "matched_count", "unmatched_g1", "batch_quartiles_without_controls",
                "smd_msp_before", "smd_msp_after", "smd_entropy_before", "smd_entropy_after",
                "smd_mls_before", "smd_mls_after", "smd_energy_before", "smd_energy_after",
                "admission_g1_matched", "admission_control_matched", "admission_difference",
                "native_cosine_score_available", "feature_distance_available", "update_utility_available")


def match_groups(groups, batch, features, admitted, stream, corruption, comparison):
    near = np.flatnonzero(groups == "G1")
    controls = np.flatnonzero(groups == comparison)
    spread = np.std(features[np.r_[near, controls]], axis=0)
    spread[spread < 1e-8] = 1
    selected_near, selected_control = [], []
    no_controls = 0
    calipers = np.array([.10, .50, 2., 2.])
    for quartile in range(4):
        near_q = near[batch[near] // 39 == quartile]
        control_q = controls[batch[controls] // 39 == quartile]
        if len(near_q) and not len(control_q):
            no_controls += 1
            continue
        if not len(near_q):
            continue
        nn = NearestNeighbors(n_neighbors=min(32, len(control_q)))
        nn.fit(features[control_q] / spread)
        _, neighbors = nn.kneighbors(features[near_q] / spread)
        used = set()
        for item, row in zip(near_q, neighbors):
            for index in row:
                candidate = int(control_q[index])
                if candidate not in used and np.all(np.abs(features[item] - features[candidate]) <= calipers):
                    selected_near.append(int(item))
                    selected_control.append(candidate)
                    used.add(candidate)
                    break
    a, b = np.asarray(selected_near, dtype=int), np.asarray(selected_control, dtype=int)
    result = {
        "stream": stream, "corruption": corruption, "severity": 5,
        "comparison": "G1_vs_" + comparison,
        "g1_count": len(near), "control_count": len(controls),
        "matched_count": len(a), "unmatched_g1": len(near) - len(a),
        "batch_quartiles_without_controls": no_controls,
        "admission_g1_matched": mean_or_none(admitted[a]),
        "admission_control_matched": mean_or_none(admitted[b]),
        "admission_difference": mean_or_none(admitted[a] - admitted[b]),
        "native_cosine_score_available": False,
        "feature_distance_available": False,
        "update_utility_available": False,
    }
    for column, name in enumerate(("msp", "entropy", "mls", "energy")):
        result[f"smd_{name}_before"] = smd(features[near, column], features[controls, column])
        result[f"smd_{name}_after"] = smd(features[a, column], features[b, column])
    return result


DIAGNOSTIC_FIELDS = ("stream", "corruption", "severity", "group", "n", "known_total",
                     "unknown_total", "known_acc", "fraction_of_known", "fraction_of_errors",
                     "mean_msp", "mean_entropy", "mean_negative_entropy", "mean_mls",
                     "mean_energy", "mean_lca_depth", "mean_similarity", "mean_shortest_distance",
                     "mean_batch_position", "admitted", "admission_rate", "macro_class_admission",
                     "unique_known_classes", "unique_physical_images", "native_cosine_ood_score",
                     "feature_distance")


def run_offline(audit, hierarchy, by_index):
    cutpoints = audit["tercile_distance_cutpoints"]
    diagnosis, matches = [], []
    unknown_preds = Counter()
    for stream in STREAMS:
        for index, corruption in enumerate(CORRUPTIONS):
            directory = domain_path(stream, index)
            z = validate_domain(directory, by_index, load_logits=True)
            labels, preds, batch = z["labels"], z["preds"], z["batch_idx"]
            admitted = z["native_routing_mask"].astype(float)
            groups, distances, lca, similarity = groups_for_samples(labels, preds, hierarchy, cutpoints)
            features = np.column_stack((z["score_msp"], -z["score_ent"],
                                        z["score_mls"], z["score_energy"]))
            assert np.isfinite(features).all()
            known_count = int((labels >= 0).sum())
            error_count = int(((labels >= 0) & (labels != preds)).sum())
            unknown_preds.update(int(p) for p in preds[labels < 0])
            for group in ("G0", "G1", "G2", "G3", "G4"):
                use = groups == group
                group_labels = labels[use]
                classes = np.unique(group_labels[group_labels >= 0])
                macro = mean_or_none(np.asarray([admitted[use & (labels == c)].mean() for c in classes]))
                physical = {Path(str(path).replace("\\", "/")).name.lower() for path in z["paths"][use]}
                diagnosis.append({
                    "stream": stream, "corruption": corruption, "severity": 5, "group": group,
                    "n": int(use.sum()), "known_total": known_count, "unknown_total": len(labels) - known_count,
                    "known_acc": int((groups == "G0").sum()) / known_count,
                    "fraction_of_known": float(use.sum() / known_count) if group != "G4" else None,
                    "fraction_of_errors": float(use.sum() / error_count) if group in ("G1", "G2", "G3") else None,
                    "mean_msp": mean_or_none(features[use, 0]),
                    "mean_entropy": mean_or_none(features[use, 1]),
                    "mean_negative_entropy": mean_or_none(z["score_ent"][use]),
                    "mean_mls": mean_or_none(features[use, 2]),
                    "mean_energy": mean_or_none(features[use, 3]),
                    "mean_lca_depth": mean_or_none(lca[use & np.isfinite(lca)]),
                    "mean_similarity": mean_or_none(similarity[use & np.isfinite(similarity)]),
                    "mean_shortest_distance": mean_or_none(distances[use & np.isfinite(distances)]),
                    "mean_batch_position": mean_or_none(batch[use]),
                    "admitted": int(admitted[use].sum()), "admission_rate": mean_or_none(admitted[use]),
                    "macro_class_admission": macro, "unique_known_classes": len(classes),
                    "unique_physical_images": len(physical), "native_cosine_ood_score": None,
                    "feature_distance": None,
                })
            for control in ("G2", "G3"):
                matches.append(match_groups(groups, batch, features, admitted, stream, corruption, control))
            print(f"offline {stream}/{corruption}: ACC={diagnosis[-5]['known_acc']:.4f}, errors={error_count}", flush=True)
    write_csv(HERE / "E0_HIERARCHY_DIAGNOSTIC.csv", diagnosis, DIAGNOSTIC_FIELDS)
    write_csv(HERE / "E0_MATCHED_ANALYSIS.csv", matches, MATCH_FIELDS)

    lines = ["# E0 hierarchy diagnosis (P1 caches, oracle labels only)", "",
             f"- {len(diagnosis)//5} domains, seed 1, ImageNet-C severity 5; thresholds from all cached wrong-known occurrences: G1 <= {cutpoints[0]}, G2 {cutpoints[0]+1}..{cutpoints[1]}, G3 > {cutpoints[1]}. G0 is correct; G4 is unknown without a true hierarchy parent.",
             "- Score: native post-forward negative entropy; native cosine OOD routing score and per-sample feature distance are absent. P1 target/source normalization is held fixed.",
             "- Error groups are descriptive oracle labels, never used for adaptation in this phase. Repeated image identities across streams/corruptions preclude treating rows as independent replicates.",
             "", "| Corruption | Known ACC, macro stream | Error G1/G2/G3 counts | G1 MSP | G3 MSP | G1/G3 admission |",
             "|---|---:|---|---:|---:|---:|"]
    for corruption in CORRUPTIONS:
        rows = [r for r in diagnosis if r["corruption"] == corruption]
        groups = {g: [r for r in rows if r["group"] == g] for g in ("G0", "G1", "G2", "G3")}
        value = lambda g, k: float(np.mean([r[k] for r in groups[g] if r[k] is not None]))
        counts = "/".join(str(sum(r["n"] for r in groups[g])) for g in ("G1", "G2", "G3"))
        lines.append(f"| {corruption} | {value('G0','known_acc'):.4f} | {counts} | "
                     f"{value('G1','mean_msp'):.3f} | {value('G3','mean_msp'):.3f} | "
                     f"{value('G1','admission_rate'):.3f}/{value('G3','admission_rate'):.3f} |")
    n_near = sum(m["g1_count"] for m in matches if m["comparison"] == "G1_vs_G3")
    n_match = sum(m["matched_count"] for m in matches if m["comparison"] == "G1_vs_G3")
    g3_matches = [m for m in matches if m["comparison"] == "G1_vs_G3"]
    med = lambda key: float(np.median([abs(m[key]) for m in g3_matches if m[key] is not None]))
    admission = float(np.mean([m["admission_difference"] for m in g3_matches
                               if m["admission_difference"] is not None]))
    lines += ["", "## Matching and interpretation", "",
              f"- G1-to-G3: {n_match:,}/{n_near:,} near-error occurrences matched within domain and batch quartile under frozen MSP/entropy/MLS/energy calipers. Failed overlaps are retained in `E0_MATCHED_ANALYSIS.csv`.",
              f"- Median absolute standardized mean difference across the 90 within-domain G1/G3 comparisons fell from {med('smd_msp_before'):.3f} to {med('smd_msp_after'):.3f} for MSP and {med('smd_entropy_before'):.3f} to {med('smd_entropy_after'):.3f} for entropy. The matched admission difference averaged {admission:+.3f} (unweighted across domains), but native cosine routing scores were not cached and remain a possible confounder.",
              "- The deterministic greedy matcher inspects at most 32 nearest candidates per G1 occurrence without replacement; its match count is algorithm-conditional, not a claim of globally maximal overlap. Native cosine, feature-distance and class-exact matching were unavailable or not performed.",
              "- These matched differences are admission and confidence diagnostics, **not update utility**. H1/H2/H3 require counterfactual held-out update outcomes; no proxy label has been substituted.",
              "- No feature-distance, native-cosine, or source-domain adjustment is possible from these NPZs. Class-macro admission in the CSV is descriptive and does not imply class-balanced matching.",
              "- Unknown predicted synsets (most frequent indices) are diagnostics only: " +
              ", ".join(f"{by_index[i]} ({n})" for i, n in unknown_preds.most_common(5)) + ".",
              "- In particular, examine the defocus/glass/motion/zoom blur ACC rows above; low known ACC does not establish that near errors are beneficial update inputs.",
              "- This is exploratory across 90 dependent domains with overlapping physical images, two matched contrasts per domain and no multiplicity-adjusted utility test. No non-significant result is interpreted as equivalence.", ""]
    (HERE / "E0_HIERARCHY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"offline complete: {len(diagnosis)} diagnosis rows; {len(matches)} matches")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("audit", "offline", "export", "update"), required=True)
    parser.add_argument("--execute", action="store_true", help="after bounded GPU preflight, execute paired update arms")
    parser.add_argument("--trial-id", default=None, help="new isolated output under hguc_e0/trials/")
    parser.add_argument("--domain", choices=("glass_blur", "defocus_blur", "shot_noise"), default="glass_blur")
    parser.add_argument("--probe-start", type=int, default=20)
    args = parser.parse_args()
    if args.phase == "update":
        from .update_e0 import main as update_main
        update_main(execute=args.execute, trial_id=args.trial_id,
                    domain=args.domain, probe_start=args.probe_start)
        return
    if args.phase == "export":
        by_index, wordnet = mapping_and_wordnet()
        hierarchy = Hierarchy(by_index, wordnet)
        payload = {
            "mapping_sha256": sha(MAPPING), "wordnet_version": wordnet.get_version(),
            "wnids": by_index, "depth": hierarchy.depth,
            "ancestors": [{str(node.offset()): distance for node, distance in ancestors.items()}
                          for ancestors in hierarchy.ancestors],
            "ancestor_depth": {str(node.offset()): node.max_depth()
                               for ancestors in hierarchy.ancestors for node in ancestors},
        }
        (HERE / "E0_WORDNET_ANCESTORS.json").write_text(json.dumps(payload), encoding="utf-8")
        print("WordNet 3.0 hierarchy export PASS")
        return
    audit, hierarchy, by_index = audit_and_thresholds()
    if args.phase == "offline":
        run_offline(audit, hierarchy, by_index)
    print(json.dumps({"status": "PASS", "domains_checked": audit["domains_checked"],
                      "cutpoints": audit["tercile_distance_cutpoints"]}, indent=2))


if __name__ == "__main__":
    main()

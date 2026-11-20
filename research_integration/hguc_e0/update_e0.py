"""Bounded P1 native-state branch preflight and optional matched update trial."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

from .run_e0 import CACHE, CORRUPTIONS, DATA, HERE, MAPPING, PROTOCOL_HASH, REPO, domain_path, sha
from .serialization import json_value, report, report_failure

IMAGENET = REPO / "imagenet"
sys.path.insert(0, str(IMAGENET))
os.environ.setdefault("HF_HOME", str(REPO / "reproduction_setup/.runtime/hf-cache"))
os.environ.setdefault("TORCH_HOME", str(REPO / "reproduction_setup/.runtime/torch-cache"))

from method import doco  # noqa: E402
from octta_methods import setup_optimizer  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402
from research_integration.preprocessing_table1.runtime import (  # noqa: E402
    load_boundary_state, load_native_config, p1_build_eval_transform, tensor_hash,
)

DOMAIN = 4
CORRUPTION = CORRUPTIONS[DOMAIN]
BRANCH_BATCH = 8
CANDIDATE_BATCHES = (1, 3, 7, 8, 10, 12, 16, 18)
PROBE_BATCHES = tuple(range(20, 28))
OUT = HERE
CHECKPOINT = (REPO / "reproduction_setup/.runtime/hf-cache/hub/"
              "models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
              "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")
CHECKPOINT_HASH = "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b"


def translated(path):
    original = str(path)
    prefix = r"D:\datasets\DOCO"
    if not original.startswith(prefix):
        raise RuntimeError(f"cached path has unexpected root: {original}")
    return DATA / original[len(prefix):].lstrip("\\/").replace("\\", "/")


def checkpoint_preflight():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if not CHECKPOINT.is_file() or sha(CHECKPOINT) != CHECKPOINT_HASH:
        raise RuntimeError("cached checkpoint absent or hash mismatch")
    state_path = domain_path("places365", DOMAIN - 1) / "boundary_state.pt"
    if not state_path.is_file():
        raise RuntimeError("P1 pre-domain boundary unavailable")
    initial = json.loads((CACHE / "places365/INITIAL_STATE.json").read_text(encoding="utf-8"))
    assert initial["checkpoint_sha256"] == CHECKPOINT_HASH
    assert initial["protocol_hash"] == PROTOCOL_HASH
    with np.load(domain_path("places365", DOMAIN) / "samples.npz", allow_pickle=False) as z:
        paths = z["paths"]
        labels = z["labels"]
        saved_logits = z["logits"][:(max(CANDIDATE_BATCHES) + 1) * 64].copy()
    indices = list(range((max(CANDIDATE_BATCHES) + 1) * 64))
    indices += [i for b in PROBE_BATCHES for i in range(b * 64, (b + 1) * 64)]
    prior_path = OUT / "E0_UPDATE_PREFLIGHT.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8")) if prior_path.is_file() else {}
    archive_path = HERE / "E0_UPDATE_PREFLIGHT_E0A.json"
    archived = json.loads(archive_path.read_text(encoding="utf-8")) if OUT == HERE and archive_path.is_file() else {}
    reused = (archived.get("D_E_byte_equal_images") == 1088
              and len(archived.get("prefix_parity", [])) == BRANCH_BATCH
              and all(row.get("logit_bitwise") for row in archived.get("prefix_parity", []))
              and archived.get("checkpoint") == str(CHECKPOINT))
    if not reused:
        reused = (prior.get("D_E_byte_equal_images") == 1088
                  and len(prior.get("prefix_parity", [])) >= BRANCH_BATCH
                  and all(row.get("logit_bitwise") for row in prior["prefix_parity"][:BRANCH_BATCH])
              and prior.get("checkpoint") == str(CHECKPOINT))
    original = set(range(9 * 64)) | {i for b in PROBE_BATCHES for i in range(b * 64, (b + 1) * 64)}
    for i in indices:
        target = translated(paths[i])
        if not target.is_file():
            raise RuntimeError(f"cached E: image has disappeared: {paths[i]}")
        if reused and i in original:
            continue
        source = Path(paths[i])
        if not source.is_file() or sha(source) != sha(target):
            raise RuntimeError(f"D/E cached-path image byte mismatch: {source}, {target}")
    return state_path, initial, paths, labels, saved_logits, len(indices), reused


def batches(paths, labels, transform, batch_ids):
    out = []
    for batch_id in batch_ids:
        start = batch_id * 64
        batch_paths = paths[start:start + 64]
        images = []
        for cached in batch_paths:
            with Image.open(translated(cached)).convert("RGB") as image:
                images.append(transform(image))
        out.append((torch.stack(images), np.asarray(labels[start:start + 64], dtype=np.int64),
                    [str(x) for x in batch_paths]))
    return out


def make_model(initial, state_path):
    cfg, _ = load_native_config("places365", "P1", OUT / "gpu_logs", DATA, False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    base = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions).cuda()
    prompted = doco.configure_model(base, cfg)
    initial_prompt_hash = tensor_hash(prompted.prompts)
    if initial_prompt_hash != initial["runtime_contract"]["initial_prompt_hash"]:
        raise RuntimeError("P1 initial prompt hash mismatch; refusing restore")
    optimizer = setup_optimizer(doco.collect_params(prompted), cfg)
    model = doco.DOCO(prompted, optimizer, ema_alpha=cfg.OPTIM.DOCO_EMA_ALPHA,
                      warmup_step=cfg.OPTIM.STEPS, gmm_pool_size=cfg.OPTIM.DOCO_GMM_POOL_SIZE,
                      reg_beta=cfg.OPTIM.DOCO_BETA, lr=cfg.OPTIM.LR)
    load_boundary_state(state_path, model, DOMAIN - 1, PROTOCOL_HASH,
                        expected_checkpoint_sha256=CHECKPOINT_HASH,
                        expected_initial_state_sha256=initial["initial_state_sha256"])
    assert tensor_hash(model.train_info[0]) == initial["runtime_contract"]["source_std_hash"]
    assert tensor_hash(model.train_info[1]) == initial["runtime_contract"]["source_mean_hash"]
    assert model.adapted_prompt_stats is not None and len(model.ood_scores_pool) == 512
    model.eval()
    return model, cfg


def hierarchy_pairs(labels, preds):
    record = json.loads((HERE / "E0_WORDNET_ANCESTORS.json").read_text(encoding="utf-8"))
    assert record["mapping_sha256"] == sha(MAPPING) and record["wordnet_version"] == "3.0"
    anc = record["ancestors"]
    depth = record["ancestor_depth"]
    groups = []
    distances = []
    for label, pred in zip(labels, preds):
        if label < 0:
            groups.append("G4")
            distances.append(None)
        elif label == pred:
            groups.append("G0")
            distances.append(0)
        else:
            common = anc[int(label)].keys() & anc[int(pred)].keys()
            distance = min(anc[int(label)][node] + anc[int(pred)][node] for node in common)
            groups.append("G1" if distance <= 5 else "G2" if distance <= 9 else "G3")
            distances.append(distance)
    return np.asarray(groups), distances


def pre_branch(model, batch):
    x = batch[0].cuda()
    with torch.no_grad():
        raw_cls, max_cos, raw_logits = model._compute_routing_features(x, return_raw_logits=True)
        routed_tokens = model.model.forward_features(x)
        logits = model.model.vit.forward_head(routed_tokens)
    scores = ((1 - max_cos) * 100).detach().cpu().numpy()
    pool = deque(model.ood_scores_pool, maxlen=512)
    pool.extend(scores)
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(np.asarray(pool).reshape(-1, 1))
    native = km.predict(scores.reshape(-1, 1)) == np.argmin(km.cluster_centers_)
    probs = logits.softmax(1)
    confidence = probs.max(1).values.detach().cpu().numpy()
    entropy = (-(probs * probs.clamp_min(1e-12).log()).sum(1)).detach().cpu().numpy()
    predictions = logits.argmax(1).detach().cpu().numpy()
    groups, distances = hierarchy_pairs(batch[1], predictions)
    src_std, src_mean = (tensor.to(device=raw_cls.device, dtype=raw_cls.dtype)
                         for tensor in model.train_info)
    feature_distance = ((raw_cls - src_mean) / src_std.clamp_min(1e-6)).square().mean(1).sqrt()
    return {"images": x, "raw_cls": raw_cls, "scores": scores, "native": native,
            "groups": groups, "distances": distances, "confidence": confidence,
            "entropy": entropy, "predictions": predictions,
            "feature_distance": feature_distance.detach().cpu().numpy(),
            "pre_logits": logits.detach().cpu().numpy()}


def candidate_selection(info):
    groups, native = info["groups"], info["native"]
    near = np.flatnonzero(groups == "G1")
    far = np.flatnonzero(groups == "G3")
    others = np.flatnonzero(np.isin(groups, ("G2", "G3")))
    used_far = set()
    pairs = []
    for i in near:
        eligible = [int(j) for j in far if int(j) not in used_far
                    and abs(float(info["confidence"][j] - info["confidence"][i])) <= .10
                    and abs(float(info["entropy"][j] - info["entropy"][i])) <= .50]
        if eligible:
            j = min(eligible, key=lambda j: (abs(float(info["confidence"][j] - info["confidence"][i])), j))
            pairs.append((int(i), j))
            used_far.add(j)
    k = min(len(pairs), 8)
    group_names, group_counts = np.unique(groups, return_counts=True)
    details = {"group_counts": {str(name): int(count) for name, count in zip(group_names, group_counts)},
               "native_accept": int(native.sum()),
               "routed_near": int(native[near].sum()), "routed_far": int(native[far].sum()),
               "near_far_confidence_entropy_pairs": len(pairs), "candidate_budget": k,
               "native_budget_matched": int(native.sum()) == k}
    if k < 2:
        details["blocker"] = "fewer than two confidence/entropy-matched near/far known-error pairs"
        return details, None
    near = np.asarray([i for i, _ in pairs[:k]], dtype=int)
    far = np.asarray([j for _, j in pairs[:k]], dtype=int)
    # CONF is independently drawn from non-near wrong-known errors.
    available = set(int(i) for i in others)
    conf = []
    for i in near:
        candidates = sorted(available, key=lambda j: (abs(float(info["confidence"][j] - info["confidence"][i])), j))
        match = next((j for j in candidates
                      if abs(float(info["confidence"][j] - info["confidence"][i])) <= .10
                      and abs(float(info["entropy"][j] - info["entropy"][i])) <= .50), None)
        if match is not None:
            conf.append(match)
            available.remove(match)
    details["conf_matched"] = len(conf)
    details["routed_candidate_feature_distance_mean"] = (
        float(np.mean(info["feature_distance"][others])) if len(others) else None)
    details["near_feature_distance_mean"] = float(np.mean(info["feature_distance"][near]))
    details["feature_distance_matched"] = False
    details["native_score_matched"] = False
    details["class_exact_matched"] = False
    details["near_native_admitted"] = int(native[near].sum())
    details["far_native_admitted"] = int(native[far].sum())
    if len(conf) != k:
        details["blocker"] = "confidence/entropy matched non-near wrong-known control unavailable"
        return details, None
    rng = np.random.RandomState(101)
    random_control = rng.choice(others, size=k, replace=False)
    return details, {"NATIVE": np.flatnonzero(native), "RANDOM": random_control,
                     "CONF": np.asarray(conf), "FAR": far,
                     "HIER-ORACLE": near, "HIER-NORM": near}


def probe_metrics(logits, labels, mask):
    """P1 native entropy H, plus read-only native-route FR/FA."""
    known = np.asarray(labels) >= 0
    logits = np.asarray(logits, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if logits.shape != (len(labels), 1000) or not known.any() or known.all():
        raise ValueError("probe requires 1000 logits, known and unknown examples")
    if mask.shape != known.shape or not np.isfinite(logits).all():
        raise ValueError("invalid probe logits or routing mask")
    logits_t = torch.from_numpy(logits)
    entropy_id = (logits_t.softmax(1) * logits_t.log_softmax(1)).sum(1).numpy()
    acc = float((logits.argmax(1)[known] == np.asarray(labels)[known]).mean())
    auc = float(roc_auc_score(known.astype(int), entropy_id))
    return {"acc": acc, "auroc_entropy": auc,
            "h_score_entropy": 2 * acc * auc / (acc + auc) if acc + auc else 0.,
            "fr_s": float((~mask[known]).mean()), "fa_u": float(mask[~known].mean())}


def main(execute=False, trial_id=None, domain="glass_blur", probe_start=20):
    global BRANCH_BATCH, DOMAIN, CORRUPTION, PROBE_BATCHES, OUT
    if domain not in ("glass_blur", "defocus_blur", "shot_noise"):
        raise ValueError("bounded E0-B supports glass_blur, defocus_blur and shot_noise")
    if probe_start not in (20, 40, 60):
        raise ValueError("probe start must be one of the frozen disjoint windows 20, 40, 60")
    if trial_id is not None:
        if not trial_id.replace("_", "").isalnum():
            raise ValueError("trial-id must contain only letters, digits and underscores")
        OUT = HERE / "trials" / trial_id
        if OUT.exists():
            raise FileExistsError(f"refusing to overwrite existing trial: {OUT}")
        OUT.mkdir(parents=True)
    else:
        OUT = HERE
        if (OUT / "E0_UPDATE_RESULTS.csv").exists():
            raise FileExistsError("root trial already executed; use a new --trial-id")
    DOMAIN = CORRUPTIONS.index(domain)
    CORRUPTION = domain
    PROBE_BATCHES = tuple(range(probe_start, probe_start + 8))
    BRANCH_BATCH = 8
    started = time.perf_counter()
    preflight_file = OUT / "E0_UPDATE_PREFLIGHT.json"
    result = {"status": "STARTED", "phase": f"P1 native {CORRUPTION} bounded preflight",
              "execute_requested": bool(execute), "dataset": str(DATA),
              "checkpoint": str(CHECKPOINT), "domain": CORRUPTION,
              "candidate_batches": list(CANDIDATE_BATCHES), "probe_batch_ids": list(PROBE_BATCHES)}
    if OUT == HERE and preflight_file.is_file() and not (HERE / "E0_UPDATE_PREFLIGHT_E0A.json").exists():
        (HERE / "E0_UPDATE_PREFLIGHT_E0A.json").write_bytes(preflight_file.read_bytes())
    try:
        state_path, initial, paths, labels, saved_logits, checked, reused = checkpoint_preflight()
        result["D_E_byte_equal_images"] = checked
        result["D_E_byte_check_reused_from_E0A"] = reused
        report(preflight_file, result)
        model, cfg = make_model(initial, state_path)
        transform = p1_build_eval_transform(cfg)
        prefix = batches(paths, labels, transform, range(max(CANDIDATE_BATCHES) + 1))
        parity = []
        attempts = []
        info = selections = None
        for batch_id, (images, _, _) in enumerate(prefix):
            if batch_id in CANDIDATE_BATCHES:
                info = pre_branch(model, prefix[batch_id])
                details, selections = candidate_selection(info)
                attempts.append({"batch": batch_id, "selection_feasibility": details})
                result["selection_attempts"] = attempts
                report(preflight_file, result)
                if selections is not None:
                    BRANCH_BATCH = batch_id
                    result["branch_batch"] = batch_id
                    break
            model.eval()
            with torch.no_grad():
                out = model(images.cuda())
            logits = out[0].detach().cpu().numpy()
            cached = saved_logits[batch_id * 64:(batch_id + 1) * 64]
            exact = np.array_equal(logits, cached)
            parity.append({"batch": batch_id, "logit_bitwise": bool(exact),
                           "max_abs_difference": float(np.max(np.abs(logits - cached))),
                           "native_routed": int(out[4].sum().item())})
            result["prefix_parity"] = parity
            report(preflight_file, result)
            if not exact:
                raise RuntimeError(f"P1 native replay mismatch at batch {batch_id}; stop before interventions")
        result["selection_feasibility"] = attempts[-1]["selection_feasibility"]
        result["pre_group_by_position"] = [str(x) for x in info["groups"]]
        result["pre_hierarchy_distance_by_position"] = info["distances"]
        result["pre_pred_by_position"] = [int(x) for x in info["predictions"]]
        result["branch_labels_by_position"] = [int(x) for x in prefix[BRANCH_BATCH][1]]
        result["pre_native_mask_by_position"] = [int(x) for x in info["native"]]
        result["pre_native_ood_score_by_position"] = info["scores"].tolist()
        result["pre_feature_distance_by_position"] = info["feature_distance"].tolist()
        result["pre_state_prompt_sha256"] = tensor_hash(model._get_saved_prompt_tensor())
        result["pre_state_fifo_sha256"] = hashlib.sha256(
            np.asarray(model.ood_scores_pool, dtype=np.float64).tobytes()).hexdigest()
        result["prefix_replay_seconds"] = time.perf_counter() - started
        result["cuda_peak_mib"] = torch.cuda.max_memory_allocated() / 1024**2
        if selections is None:
            result["status"] = "BLOCKED"
            result["blocker"] = "all predeclared candidate batches failed frozen match feasibility"
            report(preflight_file, result)
            return
        result["selections"] = {name: [int(i) for i in indices] for name, indices in selections.items()}
        result["status"] = "PREFLIGHT_PASS"
        report(preflight_file, result)
        if execute:
            execute_arms(model, prefix[BRANCH_BATCH], info, selections, paths, labels,
                         transform, result)
    except Exception as exc:
        report_failure(preflight_file, result, exc)
        raise
    finally:
        compact = {key: value for key, value in result.items()
                   if key not in ("pre_group_by_position", "pre_hierarchy_distance_by_position",
                                  "pre_pred_by_position", "branch_labels_by_position",
                                  "pre_native_mask_by_position", "pre_native_ood_score_by_position",
                                  "pre_feature_distance_by_position")}
        try:
            print(json.dumps(json_value(compact), indent=2, allow_nan=False), flush=True)
        except (ValueError, TypeError):
            print("E0 diagnostic payload was invalid; consult E0_UPDATE_PREFLIGHT.json", flush=True)


def execute_arms(model, batch, info, selections, paths, labels, transform, preflight):
    import csv

    started = time.perf_counter()
    # Probe order is frozen by archived batch positions, then known/unknown first 128.
    probe = batches(paths, labels, transform, PROBE_BATCHES)
    probe_all = [(x[i], int(y[i]), p[i]) for x, y, p in probe for i in range(64)]
    known = [row for row in probe_all if row[1] >= 0][:128]
    unknown = [row for row in probe_all if row[1] < 0][:128]
    if len(known) != 128 or len(unknown) != 128:
        raise RuntimeError("held-out probe lacks 128 known and 128 unknown")
    branch_ids = {Path(path).name.lower() for path in batch[2]}
    if any(Path(path).name.lower() in branch_ids for _, _, path in known + unknown):
        raise RuntimeError("physical image identity overlaps update and held-out probe")
    selected_paths = {path for _, _, path in known + unknown}
    ordered_probe = [row for row in probe_all if row[2] in selected_paths]
    if len(ordered_probe) != 256 or len(selected_paths) != 256:
        raise RuntimeError("probe selection contains duplicate paths")
    probe_images = torch.stack([x for x, _, _ in ordered_probe])
    probe_labels = np.array([y for _, y, _ in ordered_probe], dtype=np.int64)
    probe_known = probe_labels >= 0
    probe_manifest_hash = hashlib.sha256("\n".join(row[2] for row in ordered_probe).encode()).hexdigest()

    snapshot = {
        "prompt": model.model.prompts.detach().cpu().clone(),
        "stats": [x.detach().cpu().clone() for x in model.adapted_prompt_stats],
        "optimizer": copy.deepcopy(model.optimizer.state_dict()),
        "pool": list(model.ood_scores_pool),
        "train_info": [x.detach().cpu().clone() for x in model.train_info],
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
    }
    initial_hash = tensor_hash(snapshot["stats"][2])
    checkpoint_dir = OUT / "gpu_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    snapshot_path = checkpoint_dir / f"pre_{CORRUPTION}_batch{BRANCH_BATCH}.pt"
    torch.save(snapshot, snapshot_path)
    preflight["pre_intervention_checkpoint"] = str(snapshot_path)
    preflight["pre_intervention_checkpoint_sha256"] = sha(snapshot_path)
    preflight["heldout_probe_sha256"] = probe_manifest_hash
    preflight["heldout_known"] = int(probe_known.sum())
    preflight["heldout_unknown"] = int((~probe_known).sum())
    report(OUT / "E0_UPDATE_PREFLIGHT.json", preflight)

    def restore():
        model.model.prompts = torch.nn.Parameter(snapshot["prompt"].cuda().clone())
        model.optimizer = setup_optimizer([model.model.prompts], model_cfg)
        model.optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))
        model.adapted_prompt_stats = [x.clone() for x in snapshot["stats"]]
        model.ood_scores_pool = deque(snapshot["pool"], maxlen=512)
        model.train_info = tuple(x.clone() for x in snapshot["train_info"])
        random.setstate(snapshot["python"])
        np.random.set_state(snapshot["numpy"])
        torch.set_rng_state(snapshot["torch"])
        torch.cuda.set_rng_state_all(snapshot["cuda"])
        assert tensor_hash(model._get_saved_prompt_tensor()) == initial_hash
        assert list(model.ood_scores_pool) == snapshot["pool"]
        assert torch.equal(model.train_info[0], snapshot["train_info"][0])
        assert torch.equal(model.train_info[1], snapshot["train_info"][1])
        current_optimizer = model.optimizer.state_dict()
        assert current_optimizer["param_groups"] == snapshot["optimizer"]["param_groups"]
        assert current_optimizer["state"].keys() == snapshot["optimizer"]["state"].keys()
        for key, saved in snapshot["optimizer"]["state"].items():
            for field, value in saved.items():
                current = current_optimizer["state"][key][field]
                assert torch.equal(current.cpu(), value.cpu()) if torch.is_tensor(value) else current == value
        assert torch.equal(torch.get_rng_state(), snapshot["torch"])
        assert all(torch.equal(x, y) for x, y in zip(torch.cuda.get_rng_state_all(), snapshot["cuda"]))
        model.eval()

    # The actual native P1 config is recovered rather than independently invented.
    from conf import cfg as model_cfg

    def evaluation():
        model.eval()
        logits_all, native_scores = [], []
        with torch.no_grad():
            for x in probe_images.split(64):
                x = x.cuda()
                raw_cls, max_cos = model._compute_routing_features(x)
                prompted = model.model.forward_features(x)
                logits = model.model.vit.forward_head(prompted)
                logits_all.append(logits.detach().cpu().numpy())
                native_scores.append(((1 - max_cos) * 100).detach().cpu().numpy())
        logits = np.concatenate(logits_all)
        scores = np.concatenate(native_scores)
        pool = deque(model.ood_scores_pool, maxlen=512)
        masks = []
        for score_batch in np.split(scores, 4):
            pool.extend(score_batch)
            km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(np.array(pool).reshape(-1, 1))
            masks.extend(km.predict(score_batch.reshape(-1, 1)) == np.argmin(km.cluster_centers_))
        mask = np.asarray(masks, dtype=bool)
        return probe_metrics(logits, probe_labels, mask)

    restore()
    before = evaluation()
    outputs = []
    native_grad = native_norm = None
    for arm in ("NATIVE", "RANDOM", "CONF", "FAR", "HIER-ORACLE", "HIER-NORM"):
        restore()
        preflight["current_arm"] = arm
        preflight["completed_arms"] = len(outputs)
        report(OUT / "E0_UPDATE_PREFLIGHT.json", preflight)
        arm_checkpoint = checkpoint_dir / f"pre_{CORRUPTION}_batch{BRANCH_BATCH}_{arm}.pt"
        torch.save(snapshot, arm_checkpoint)
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        gradients = []
        original_build = model._build_prompt_optimizer

        def passive_build():
            optimizer = original_build()
            model.model.prompts.register_hook(lambda grad: gradients.append(grad.detach().cpu().clone()))
            return optimizer

        model._build_prompt_optimizer = passive_build
        before_prompt = model._get_saved_prompt_tensor().detach().cpu().clone()
        selected = selections[arm]
        try:
            if arm == "NATIVE":
                with torch.no_grad():
                    native_output = model(info["images"])
                if not np.array_equal(native_output[4].detach().cpu().numpy(), info["native"]):
                    raise RuntimeError("native precomputed mask differs from native forward")
            else:
                with torch.no_grad():
                    split = model._split_batch(info["images"])
                if not np.array_equal(split["id_mask"].detach().cpu().numpy(), info["native"]):
                    raise RuntimeError("non-native branch changed FIFO/native routing")
                model._refine_existing_prompt(info["images"][selected], info["raw_cls"][selected])
            if len(gradients) != 1:
                raise RuntimeError(f"expected one native gradient, got {len(gradients)}")
            grad = gradients[0].reshape(-1).float()
            after_prompt = model.model.prompts.detach().cpu()
            step = after_prompt - before_prompt
            raw_step_norm = float(step.norm())
            if arm == "NATIVE":
                native_grad, native_norm = grad.clone(), raw_step_norm
            if arm == "HIER-NORM":
                if raw_step_norm <= 0 or native_norm is None:
                    raise RuntimeError("cannot magnitude-match a zero or unmeasured step")
                scaled = before_prompt + step * (native_norm / raw_step_norm)
                model.model.prompts.data.copy_(scaled.cuda())
                model.adapted_prompt_stats[2] = scaled.detach().cpu().clone()
            realized_norm = float((model._get_saved_prompt_tensor().cpu() - before_prompt).norm())
            after = evaluation()
            row = {
                "domain": CORRUPTION, "severity": 5, "branch_batch": BRANCH_BATCH,
                "arm": arm, "n_selected": len(selected),
                "selection_coverage": len(selected) / 64,
                "n_known_selected": int((batch[1][selected] >= 0).sum()),
                "n_unknown_selected": int((batch[1][selected] < 0).sum()),
                "effective_weight": float(len(selected)), "optimizer_steps": 1,
                "pre_prompt_sha256": initial_hash,
                "post_prompt_sha256": tensor_hash(model._get_saved_prompt_tensor()),
                "pre_arm_checkpoint_sha256": sha(arm_checkpoint),
                "heldout_probe_sha256": probe_manifest_hash,
                "selected_positions": json.dumps([int(x) for x in selected]),
                "selected_true_classes": json.dumps([int(x) for x in batch[1][selected]]),
                "unique_known_classes_selected": len(set(int(x) for x in batch[1][selected] if x >= 0)),
                "mean_confidence_selected": float(np.mean(info["confidence"][selected])),
                "mean_entropy_selected": float(np.mean(info["entropy"][selected])),
                "mean_native_score_selected": float(np.mean(info["scores"][selected])),
                "mean_feature_distance_selected": float(np.mean(info["feature_distance"][selected])),
                "budget_matches_oracle": len(selected) == len(selections["HIER-ORACLE"]),
                "grad_norm": float(grad.norm()),
                "gradient_cosine_vs_native": (float(F.cosine_similarity(grad, native_grad, dim=0))
                                               if native_grad is not None else None),
                "raw_optimizer_step_norm": raw_step_norm,
                "realized_step_norm": realized_norm,
                "posthoc_step_rescaled": arm == "HIER-NORM",
                "execution_outcome": "PASS",
                "runtime_s": time.perf_counter() - t0,
                "cuda_peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
            }
            for metric in before:
                row[f"pre_{metric}"] = before[metric]
                row[f"post_{metric}"] = after[metric]
                row[f"delta_{metric}"] = after[metric] - before[metric]
            outputs.append(row)
            report(OUT / "E0_UPDATE_PROGRESS.json", {"status": "IN_PROGRESS", "trials": outputs,
                                                        "time_s": time.perf_counter() - started})
        finally:
            model._build_prompt_optimizer = original_build
    target = OUT / "E0_UPDATE_RESULTS.csv"
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)
    preflight["status"] = "EXECUTED"
    preflight["current_arm"] = None
    preflight["completed_arms"] = len(outputs)
    preflight["n_trials"] = len(outputs)
    preflight["update_runtime_s"] = time.perf_counter() - started
    report(OUT / "E0_UPDATE_PREFLIGHT.json", preflight)
    report(OUT / "E0_UPDATE_PROGRESS.json", {"status": "EXECUTED", "trials": outputs,
                                            "time_s": time.perf_counter() - started})

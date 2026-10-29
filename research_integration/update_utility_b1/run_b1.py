"""B1 shared-bootstrap continual diagnostic.

Native and U1 sources are imported read-only. CUDA/model construction is lazy so
the state, mask, metric, and geometry contracts can be tested on CPU.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import types
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
B1_ROOT = Path(__file__).resolve().parent
IMAGENET = ROOT / "imagenet"
U1_ROOT = ROOT / "research_integration" / "update_utility_u1"
U1_RESULTS = U1_ROOT / "results" / "u1_003"
PYTHON = ROOT / "reproduction_setup" / ".runtime" / "mamba" / "envs" / "doco" / "python.exe"
S3_ROOT = Path(r"D:\DOCO_CONTINUAL_ROUTING_AUDIT")
ARMS = ("B0", "B2", "B3")
N_CLASSES = 1000
STREAMS = {
    "imagenet_c": {
        "types": ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
                  "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
                  "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"),
        "severity": 5,
    },
    "laion_c": {
        "types": ("mosaic", "vertical_lines", "glitched", "luminance",
                  "geometric_shapes", "sticker"),
        "severity": 3,
    },
}
EXPECTED_NATIVE_HASHES = {
    "imagenet/method/doco.py": "a6362c001ec2bafc4e10c12c1ad87d89505e398999b56986a27811d94db3ce54",
    "imagenet/method/vpt.py": "afcb1038df2e5c280d07f1efd05cf508caa374827cc4b71f3df6a567bad36328",
    "imagenet/octta_main.py": "97c659b6732cd7c609d62538662c7a9b66cd2f6a0804c639fd5885b0c10921c2",
    "imagenet/octta_methods.py": "4e00f495d4b7b4972e99b8128e762097a411e4336d486de075203b775dea93f5",
    "imagenet/octta_metrics.py": "7cf22d0199afd3bf7b4a11b6d23c572e9bd27cba11b361dbec07a2e54c144184",
    "imagenet/octta_data.py": "596c07531171152d0b6b9b9d604b81e2cf6c288ff4135d1f7335377673ad8a40",
    "imagenet/cfgs/ood_doco.yaml": "79650746327d7447ac5c482932597b359add65c84b0419eedaa7ee4fa678d1f6",
}
EXPECTED_U1_FINGERPRINT = {
    "file_count": 210,
    "byte_count": 2501649,
    "sha256": "c35b12efc228bbc26349012374eca08cd7b2ccf72d59514d92fb448ec24aaecb",
}
SCALAR_STATE = (
    "ema_alpha", "refine_step", "warmup_step", "lr", "reg_beta",
    "min_samples_for_adapt", "gmm_pool_size",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_fingerprint(root):
    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return {
        "file_count": len(files),
        "byte_count": sum(path.stat().st_size for path in files),
        "sha256": digest.hexdigest(),
    }


def oracle_known(labels):
    return (labels >= 0) & (labels < N_CLASSES)


def effective_mask(arm, native_mask, labels):
    known = oracle_known(labels).to(native_mask.device)
    if arm == "B0":
        return native_mask
    if arm == "B2":
        return native_mask | known
    if arm == "B3":
        return known
    raise ValueError(arm)


def _cpu_clone(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    return copy.deepcopy(value)


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [item.cpu().clone() for item in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
        "backend": {
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_enabled": torch.backends.cudnn.enabled,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": (
                torch.is_deterministic_algorithms_warn_only_enabled()
                if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled") else False
            ),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
    }
    return state


def restore_rng_state(state):
    backend = state["backend"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = backend["cublas_workspace_config"] or ""
    torch.backends.cudnn.deterministic = backend["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = backend["cudnn_benchmark"]
    torch.backends.cudnn.enabled = backend["cudnn_enabled"]
    torch.backends.cudnn.allow_tf32 = backend["cudnn_allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = backend["cuda_matmul_allow_tf32"]
    torch.use_deterministic_algorithms(
        backend["deterministic_algorithms"], warn_only=backend.get("deterministic_warn_only", False))
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError("checkpoint CUDA RNG topology mismatch")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def capture_runtime_state(model):
    return {
        "wrapped_model_state": _cpu_clone(model.state_dict()),
        "current_prompt": _cpu_clone(model.model.prompts),
        "reset_model_state": _cpu_clone(model.model_state),
        "live_optimizer_state": _cpu_clone(model.optimizer.state_dict()),
        "reset_optimizer_state": _cpu_clone(model.optimizer_state),
        "adapted_prompt_stats": _cpu_clone(model.adapted_prompt_stats),
        "train_info": _cpu_clone(model.train_info),
        "fifo": {
            "values": np.asarray(list(model.ood_scores_pool)).copy(),
            "maxlen": model.ood_scores_pool.maxlen,
        },
        "module_modes": {name: module.training for name, module in model.named_modules()},
        "scalars": {name: copy.deepcopy(getattr(model, name)) for name in SCALAR_STATE},
        "rng": capture_rng_state(),
    }


def restore_runtime_state(model, state):
    model.load_state_dict(state["wrapped_model_state"], strict=True)
    model.model_state = _cpu_clone(state["reset_model_state"])
    model.optimizer_state = _cpu_clone(state["reset_optimizer_state"])
    model.optimizer.load_state_dict(state["live_optimizer_state"])
    model.adapted_prompt_stats = _cpu_clone(state["adapted_prompt_stats"])
    model.train_info = _cpu_clone(state["train_info"])
    # Iterating the array preserves NumPy scalar dtypes; tolist() would promote
    # them to Python floats and change the pooled KMeans input dtype.
    model.ood_scores_pool = deque(state["fifo"]["values"].copy(), maxlen=state["fifo"]["maxlen"])
    for name, value in state["scalars"].items():
        setattr(model, name, copy.deepcopy(value))
    modules = dict(model.named_modules())
    if set(modules) != set(state["module_modes"]):
        raise RuntimeError("checkpoint module topology mismatch")
    for name, training in state["module_modes"].items():
        modules[name].training = bool(training)
    if not torch.equal(model.model.prompts.detach().cpu(), state["current_prompt"]):
        raise RuntimeError("restored current prompt mismatch")
    restore_rng_state(state["rng"])


def make_checkpoint(model, stream, loader_plan, cursor, batch0):
    return {
        "format": "b1-post-bootstrap-v1",
        "stream": stream,
        "runtime": capture_runtime_state(model),
        "loader": {
            "plan": np.asarray(loader_plan, dtype=np.int64),
            "cursor": int(cursor),
            "batch_size": 64,
            "drop_last": True,
        },
        "batch0": _cpu_clone(batch0),
    }


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def continuation(plan, cursor):
    plan = np.asarray(plan, dtype=np.int64)
    if plan.ndim != 2:
        raise ValueError("fixed loader plan must be a batch matrix")
    if not 0 <= cursor <= len(plan):
        raise ValueError("loader cursor outside plan")
    return plan[cursor:].copy()


def _average_ranks(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def domain_metrics(logits, labels):
    logits = np.asarray(logits)
    labels = np.asarray(labels)
    known = (labels >= 0) & (labels < N_CLASSES)
    predictions = logits.argmax(axis=1)
    accuracy = float(np.mean(predictions[known] == labels[known])) if known.any() else 0.0
    scores = torch.logsumexp(torch.from_numpy(logits), dim=1).numpy()
    positives, negatives = int(known.sum()), int((~known).sum())
    if positives and negatives:
        ranks = _average_ranks(scores)
        auc = float((ranks[known].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    else:
        auc = 0.0
    harmonic = 2 * accuracy * auc / (accuracy + auc) if accuracy + auc else 0.0
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1)
    entropy = -(probabilities * torch.log_softmax(torch.from_numpy(logits), dim=1)).sum(1).numpy()
    return {
        "known_acc": accuracy,
        "energy_auroc": auc,
        "H_E": harmonic,
        "energy_mean": float(scores.mean()),
        "entropy_mean": float(entropy.mean()),
    }


def prompt_geometry(left, right, eps=1e-12):
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("prompt vectors have different shapes")
    distance = float(np.linalg.norm(left - right))
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    cosine = float(np.dot(left, right) / denominator) if denominator > eps else None
    return {"distance": distance, "cosine": cosine}


def _jsonable_equal(left, right):
    if torch.is_tensor(left) and torch.is_tensor(right):
        return torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_jsonable_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_jsonable_equal(a, b) for a, b in zip(left, right))
    return left == right


def _u1():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(IMAGENET) not in sys.path:
        sys.path.insert(0, str(IMAGENET))
    from research_integration.update_utility_u1 import run_u1
    return run_u1


def _fixed_loader(cfg_obj, benchmark, severity, corruption, expected_plan=None):
    u1 = _u1()
    probe, dataset = u1.build_loader(cfg_obj, benchmark, severity, corruption)
    flat = u1.loader_order(probe)
    batch_size = int(cfg_obj.TEST.BATCH_SIZE)
    plan = flat.reshape(-1, batch_size)
    if expected_plan is not None and not np.array_equal(plan, expected_plan):
        raise RuntimeError(f"fixed loader plan mismatch: {benchmark}/{corruption}")
    generator = torch.Generator().manual_seed(int(cfg_obj.RNG_SEED))
    loader = DataLoader(
        u1.WithPaths(dataset), batch_sampler=plan.tolist(), num_workers=4,
        worker_init_fn=u1.seed_worker, generator=generator,
    )
    return loader, dataset, plan


def _configure(args, benchmark, types_, severity, save_dir):
    return _u1().configure_args(args.cfg, args.data_dir, benchmark, types_, severity, save_dir)


def _build_model(cfg_obj, cli_args):
    return _u1().build_model(cfg_obj, cli_args)


def _norm(tensor):
    return float(torch.linalg.vector_norm(tensor.detach().float()).item())


def _cosine(left, right):
    denominator = _norm(left) * _norm(right)
    return float(torch.dot(left.reshape(-1).float(), right.reshape(-1).float()).item() / denominator) if denominator else None


def _routing_logits(model, features):
    """Apply only the native head while leaving all Torch RNG streams unchanged."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    try:
        return model.model.vit.forward_head(features).detach()
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)


def install_native_capture(model, trace_state):
    """Capture native telemetry without replacing the native forward method."""
    original_routing = model._compute_routing_features
    original_builder = model._build_prompt_optimizer

    def routed(x):
        captured = []

        def hook(_module, _inputs, output):
            captured.append(output.detach())

        handle = model.model.vit.norm.register_forward_hook(hook)
        try:
            raw, max_cos = original_routing(x)
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("routing feature hook captured nothing")
        trace_state["routing_logits"] = _routing_logits(model, captured[-1])
        trace_state["routing_scores"] = max_cos.detach()
        trace_state["routing_prompt"] = model.model.prompts.detach().clone()
        return raw, max_cos

    def optimizer_builder():
        optimizer = original_builder()
        original_step = optimizer.step

        def step(*args, **kwargs):
            gradients = [parameter.grad.detach() for group in optimizer.param_groups
                         for parameter in group["params"] if parameter.grad is not None]
            value = float(torch.sqrt(sum((gradient.float() ** 2).sum() for gradient in gradients)).item()) if gradients else 0.0
            trace_state.setdefault("gradient_norms", []).append(value)
            return original_step(*args, **kwargs)

        optimizer.step = step
        return optimizer

    model._compute_routing_features = routed
    model._build_prompt_optimizer = optimizer_builder


def install_b1_forward(model, arm, batch_state, trace_state):
    """Install an instance-local update admission wrapper after bootstrap."""
    if getattr(model, "_b1_forward_installed", False):
        return
    native_forward = model.forward
    original_routing = model._compute_routing_features
    original_builder = model._build_prompt_optimizer

    def routed(x):
        captured = []

        def hook(_module, _inputs, output):
            captured.append(output.detach())

        handle = model.model.vit.norm.register_forward_hook(hook)
        try:
            raw, max_cos = original_routing(x)
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("routing feature hook captured nothing")
        # Reuse routing-time backbone features; this is only the native head, not another inference.
        trace_state["routing_logits"] = _routing_logits(model, captured[-1])
        trace_state["routing_scores"] = max_cos.detach()
        trace_state["routing_raw"] = raw
        trace_state["routing_prompt"] = model.model.prompts.detach().clone()
        return raw, max_cos

    def optimizer_builder():
        optimizer = original_builder()
        original_step = optimizer.step

        def step(*args, **kwargs):
            gradients = [parameter.grad.detach() for group in optimizer.param_groups
                         for parameter in group["params"] if parameter.grad is not None]
            value = float(torch.sqrt(sum((gradient.float() ** 2).sum() for gradient in gradients)).item()) if gradients else 0.0
            trace_state.setdefault("gradient_norms", []).append(value)
            return original_step(*args, **kwargs)

        optimizer.step = step
        return optimizer

    model._compute_routing_features = routed
    model._build_prompt_optimizer = optimizer_builder

    def forward(self, x):
        labels = batch_state["labels"]
        if arm == "B0":
            output = native_forward(x)
            native = output[4]
            update = native
        else:
            split = self._split_batch(x)
            native = split["id_mask"]
            if labels is None or labels.shape[0] != native.shape[0]:
                raise RuntimeError("label/score batch misalignment")
            update = effective_mask(arm, native, labels)
            raw_all = trace_state["routing_raw"]
            outputs_id = None
            loss_raw = loss_new = loss_adapt = torch.tensor(0.0, device=x.device)
            if int(update.sum()) > self.min_samples_for_adapt:
                loss_raw, batch_mean, batch_std = self._compute_raw_id_alignment_loss(raw_all[update])
                loss_new = loss_raw
                inference_prompt = self._get_saved_prompt_tensor().detach().clone()
                if self._has_adapted_prompt():
                    _, loss_adapt = self._refine_existing_prompt(x[update], raw_all[update])
                else:
                    _, loss_adapt = self._bootstrap_new_prompt(x[update], raw_all[update], batch_mean, batch_std)
                outputs_id = _infer_prompt(self, x[native], inference_prompt)
            else:
                outputs_id = self._infer_id_without_adaptation(x[native])
            outputs_ood = self._infer_ood(x[~native])
            merged = self._merge_outputs(outputs_id, outputs_ood, native)
            output = (merged, loss_raw, loss_new, loss_adapt, native)
        known = oracle_known(labels)
        recovered = known & ~native
        accepted = known & native
        routing_predictions = trace_state["routing_logits"].argmax(1)
        gradients = trace_state.get("gradient_norms", [])
        selected_known = update & known
        selected_unknown = update & ~known
        prompt_before = trace_state["routing_prompt"]
        prompt_live_after = self.model.prompts.detach().clone()
        prompt_after = self.adapted_prompt_stats[2].to(prompt_before.device).detach().clone()
        live_delta = prompt_live_after - prompt_before
        checkpoint_prompt = batch_state["checkpoint_prompt"].to(prompt_before.device)
        batch_state["trace"] = {
            "native_count": int(native.sum()), "effective_count": int(update.sum()),
            "known_count": int(known.sum()), "unknown_count": int((~known).sum()),
            "selected_known": int(selected_known.sum()), "selected_unknown": int(selected_unknown.sum()),
            "skipped_update": int(int(update.sum()) <= self.min_samples_for_adapt),
            "count_ratio": float(int(update.sum()) / max(1, int(native.sum()))),
            "loss_raw": float(output[1].detach()), "loss_new": float(output[2].detach()),
            "loss_adapt": float(output[3].detach()),
            "gradient_norm_final": gradients[-1] if gradients else 0.0,
            "gradient_norm_mean": float(np.mean(gradients)) if gradients else 0.0,
            "optimizer_steps": len(gradients), "prompt_delta_norm": _norm(live_delta),
            "prompt_distance_checkpoint": _norm(prompt_after - checkpoint_prompt),
            "prompt_delta_cosine_from_checkpoint": _cosine(live_delta, prompt_before - checkpoint_prompt),
            "accepted_known_n": int(accepted.sum()),
            "accepted_known_correct": int(((routing_predictions == labels) & accepted).sum()),
            "recovered_known_n": int(recovered.sum()),
            "recovered_known_correct": int(((routing_predictions == labels) & recovered).sum()),
        }
        batch_state["native_mask"] = native.detach()
        batch_state["effective_mask"] = update.detach()
        batch_state["routing_logits"] = trace_state["routing_logits"].detach()
        batch_state["routing_predictions"] = routing_predictions.detach()
        batch_state["routing_scores"] = trace_state["routing_scores"].detach()
        batch_state["prompt_before"] = prompt_before
        batch_state["prompt_after"] = prompt_after
        batch_state["prompt_live_after"] = prompt_live_after
        return output

    model.forward = types.MethodType(forward, model)
    model._b1_forward_installed = True


def _infer_prompt(model, images, prompt):
    if images.shape[0] == 0:
        return None
    current = model.model.prompts
    training = model.model.training
    model.model.prompts = torch.nn.Parameter(prompt.detach().clone(), requires_grad=False)
    model.model.eval()
    with torch.no_grad():
        outputs = model.model(images)
    model.model.prompts = current
    model.model.train(training)
    return outputs


def _paths(dataset, indices):
    u1 = _u1()
    return np.asarray([u1.dataset_path(dataset, int(index)) for index in indices], dtype=str)


def _batch_record(output, labels, indices, paths, state):
    return {
        "paths": paths, "labels": labels.detach().cpu(), "indices": indices.detach().cpu(),
        "logits": output[0].detach().cpu(), "predictions": output[0].argmax(1).detach().cpu(),
        "native_mask": state["native_mask"].cpu(), "effective_mask": state["effective_mask"].cpu(),
        "routing_predictions": state["routing_predictions"].cpu(),
        "routing_scores": state["routing_scores"].cpu(), "routing_logits": state["routing_logits"].cpu(),
        "losses": tuple(item.detach().cpu() for item in output[1:4]),
        "trace": copy.deepcopy(state["trace"]),
        "prompt_before": state["prompt_before"].cpu(), "prompt_after": state["prompt_after"].cpu(),
        "prompt_live_after": state["prompt_live_after"].cpu(),
    }


def _run_one(model, images, labels, indices, dataset, batch_state, trace_state):
    batch_state["labels"] = labels.cuda(non_blocking=True)
    trace_state.clear()
    output = model(images.cuda(non_blocking=True))
    return output, _batch_record(output, batch_state["labels"], indices, _paths(dataset, indices.numpy()), batch_state)


def _run_native_one(model, images, labels, indices, dataset, batch_state, trace_state):
    """Run untouched native forward and derive evaluation-only telemetry afterward."""
    labels_cuda = labels.cuda(non_blocking=True)
    batch_state["labels"] = labels_cuda
    trace_state.clear()
    output = model(images.cuda(non_blocking=True))
    native = output[4]
    known = oracle_known(labels_cuda)
    recovered = known & ~native
    accepted = known & native
    routing_predictions = trace_state["routing_logits"].argmax(1)
    gradients = trace_state.get("gradient_norms", [])
    prompt_before = trace_state["routing_prompt"]
    prompt_live_after = model.model.prompts.detach().clone()
    prompt_after = model.adapted_prompt_stats[2].to(prompt_before.device).detach().clone()
    live_delta = prompt_live_after - prompt_before
    checkpoint_prompt = batch_state["checkpoint_prompt"].to(prompt_before.device)
    batch_state.update({
        "native_mask": native.detach(), "effective_mask": native.detach(),
        "routing_logits": trace_state["routing_logits"].detach(),
        "routing_predictions": routing_predictions.detach(),
        "routing_scores": trace_state["routing_scores"].detach(),
        "prompt_before": prompt_before, "prompt_after": prompt_after,
        "prompt_live_after": prompt_live_after,
        "trace": {
            "native_count": int(native.sum()), "effective_count": int(native.sum()),
            "known_count": int(known.sum()), "unknown_count": int((~known).sum()),
            "selected_known": int((native & known).sum()),
            "selected_unknown": int((native & ~known).sum()),
            "skipped_update": int(int(native.sum()) <= model.min_samples_for_adapt),
            "count_ratio": 1.0,
            "loss_raw": float(output[1].detach()), "loss_new": float(output[2].detach()),
            "loss_adapt": float(output[3].detach()),
            "gradient_norm_final": gradients[-1] if gradients else 0.0,
            "gradient_norm_mean": float(np.mean(gradients)) if gradients else 0.0,
            "optimizer_steps": len(gradients), "prompt_delta_norm": _norm(live_delta),
            "prompt_distance_checkpoint": _norm(prompt_after - checkpoint_prompt),
            "prompt_delta_cosine_from_checkpoint": _cosine(live_delta, prompt_before - checkpoint_prompt),
            "accepted_known_n": int(accepted.sum()),
            "accepted_known_correct": int(((routing_predictions == labels_cuda) & accepted).sum()),
            "recovered_known_n": int(recovered.sum()),
            "recovered_known_correct": int(((routing_predictions == labels_cuda) & recovered).sum()),
        },
    })
    return output, _batch_record(output, labels_cuda, indices, _paths(dataset, indices.numpy()), batch_state)


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"refusing empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preflight(args):
    hashes = {name: sha256_file(ROOT / name) for name in EXPECTED_NATIVE_HASHES}
    hash_checks = {name: hashes[name] == expected for name, expected in EXPECTED_NATIVE_HASHES.items()}
    u1_fingerprint = tree_fingerprint(args.u1_results) if args.u1_results.is_dir() else None
    u1_preflight = args.u1_results / "preflight.json"
    u1_integrity = bool(
        u1_fingerprint == EXPECTED_U1_FINGERPRINT and u1_preflight.is_file()
        and json.loads(u1_preflight.read_text(encoding="utf-8")).get("passed")
    )
    out_isolated = args.out_dir == B1_ROOT / "results" / "b1_001" or B1_ROOT in args.out_dir.parents
    data, ordering = {}, {}
    for stream, info in STREAMS.items():
        cfg_obj, _ = _configure(args, stream, info["types"], info["severity"], args.out_dir / "logs" / "preflight" / stream)
        data[stream], ordering[stream] = {}, {}
        for domain in info["types"]:
            if stream == "imagenet_c":
                id_root = args.data_dir / "ImageNet-C" / domain / str(info["severity"])
                ood_root = args.data_dir / "PLACES365-C" / domain / str(info["severity"]) / "val_256"
            else:
                level = f"intensity_level_{info['severity']}"
                id_root = args.data_dir / "ImageNet-LAION-5K" / domain / level
                ood_root = args.data_dir / "Places365-L-6k" / domain / level
            data[stream][domain] = {
                "id_root": str(id_root), "id_exists": id_root.is_dir(),
                "ood_root": str(ood_root), "ood_exists": ood_root.is_dir(),
            }
            ordering[stream][domain] = (_u1().validate_native_order(
                cfg_obj, stream, domain, info["severity"], args.s3_root)
                if id_root.is_dir() and ood_root.is_dir() else {"passed": False, "reason": "data root missing"})
    data_ok = all(item["id_exists"] and item["ood_exists"] for domains in data.values() for item in domains.values())
    order_ok = all(item["passed"] for domains in ordering.values() for item in domains.values())
    passed = all(hash_checks.values()) and data_ok and order_ok and u1_integrity and out_isolated and torch.cuda.is_available()
    result = {
        "passed": bool(passed), "native_hashes": hashes, "native_hash_checks": hash_checks,
        "data": data, "native_and_b1_loader_vs_s3": ordering,
        "u1_results": str(args.u1_results), "u1_fingerprint": u1_fingerprint,
        "expected_u1_fingerprint": EXPECTED_U1_FINGERPRINT, "u1_integrity": u1_integrity,
        "cuda": torch.cuda.is_available(), "output_isolated": out_isolated,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "preflight.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _gate(args):
    for name in ("preflight.json", "smoke.json"):
        path = args.out_dir / name
        if not path.is_file() or not json.loads(path.read_text(encoding="utf-8")).get("passed"):
            raise RuntimeError(f"hard gate failed or missing: {path}")


def create_bootstrap(args, stream):
    _gate(args)
    info = STREAMS[stream]
    first = info["types"][0]
    cfg_obj, cli_args = _configure(args, stream, info["types"], info["severity"], args.out_dir / "logs" / "bootstrap" / stream)
    model = _build_model(cfg_obj, cli_args)
    model.reset()
    loader, dataset, plan = _fixed_loader(cfg_obj, stream, info["severity"], first)
    batch_state = {"labels": None, "checkpoint_prompt": model.model.prompts.detach().cpu().clone()}
    trace_state = {}
    install_native_capture(model, trace_state)
    images, labels, indices = next(iter(loader))
    _, batch0 = _run_native_one(model, images, labels, indices, dataset, batch_state, trace_state)
    batch0["trace"]["prompt_distance_checkpoint"] = 0.0
    batch0["trace"]["prompt_delta_cosine_from_checkpoint"] = None
    checkpoint = make_checkpoint(model, stream, plan, 1, batch0)
    path = args.out_dir / "checkpoints" / f"{stream}_post_batch0.pt"
    save_checkpoint(path, checkpoint)
    manifest = {
        "stream": stream, "checkpoint": str(path), "sha256": sha256_file(path),
        "cursor": 1, "plan_shape": list(plan.shape), "batch0_samples": len(labels),
        "runner_sha256": sha256_file(Path(__file__)), "cfg_sha256": sha256_file(args.cfg),
        "preflight_sha256": sha256_file(args.out_dir / "preflight.json"),
        "smoke_sha256": sha256_file(args.out_dir / "smoke.json"),
        "created_at": datetime.now().isoformat(),
    }
    (path.with_suffix(".json")).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _state_after(model):
    state = capture_runtime_state(model)
    return {key: value for key, value in state.items() if key != "rng"}, state["rng"]


def smoke(args):
    preflight_path = args.out_dir / "preflight.json"
    if not preflight_path.is_file() or not json.loads(preflight_path.read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("smoke blocked: preflight failed or missing")
    stream, domain = "imagenet_c", "gaussian_noise"
    cfg_obj, cli_args = _configure(args, stream, [domain], 5, args.out_dir / "logs" / "smoke_native")
    model = _build_model(cfg_obj, cli_args)
    model.reset()
    loader, dataset, plan = _fixed_loader(cfg_obj, stream, 5, domain)
    iterator = iter(loader)
    batches = [next(iterator), next(iterator)]
    batch_state = {"labels": None, "checkpoint_prompt": model.model.prompts.detach().cpu().clone()}
    trace_state = {}
    install_native_capture(model, trace_state)
    _, batch0 = _run_native_one(model, *batches[0], dataset, batch_state, trace_state)
    batch0["trace"]["prompt_distance_checkpoint"] = 0.0
    batch0["trace"]["prompt_delta_cosine_from_checkpoint"] = None
    checkpoint = make_checkpoint(model, stream, plan, 1, batch0)
    checkpoint_path = args.out_dir / "smoke" / "post_batch0.pt"
    save_checkpoint(checkpoint_path, checkpoint)
    batch_state["checkpoint_prompt"] = checkpoint["runtime"]["adapted_prompt_stats"][2].clone()
    _, uninterrupted = _run_native_one(model, *batches[1], dataset, batch_state, trace_state)
    native_state, native_rng = _state_after(model)

    def restored_run(arm, isolated_wrapper):
        local_cfg, local_cli = _configure(args, stream, [domain], 5, args.out_dir / "logs" / "smoke" / arm)
        restored = _build_model(local_cfg, local_cli)
        restored.reset()
        loaded = load_checkpoint(checkpoint_path)
        restore_runtime_state(restored, loaded["runtime"])
        pre_run_exact = _jsonable_equal(capture_runtime_state(restored), loaded["runtime"])
        local_state = {
            "labels": None,
            "checkpoint_prompt": loaded["runtime"]["adapted_prompt_stats"][2].clone(),
        }
        local_trace = {}
        if isolated_wrapper:
            install_b1_forward(restored, arm, local_state, local_trace)
            _, record = _run_one(restored, *batches[1], dataset, local_state, local_trace)
        else:
            install_native_capture(restored, local_trace)
            _, record = _run_native_one(restored, *batches[1], dataset, local_state, local_trace)
        persistent, rng = _state_after(restored)
        return record, persistent, rng, pre_run_exact

    restored, restored_state, restored_rng, restored_pre = restored_run("B0", False)
    fields = (
        "paths", "labels", "indices", "logits", "predictions", "native_mask",
        "effective_mask", "routing_logits", "routing_predictions", "routing_scores",
        "losses", "prompt_before", "prompt_after", "prompt_live_after",
    )
    restoration = {field: _jsonable_equal(uninterrupted[field], restored[field]) for field in fields}
    restoration["persistent_state"] = _jsonable_equal(native_state, restored_state)
    restoration["rng"] = _jsonable_equal(native_rng, restored_rng)
    restoration["checkpoint_state_before_batch1"] = restored_pre
    isolated, isolated_state, isolated_rng, isolated_pre = restored_run("B0", True)
    isolated_checks = {field: _jsonable_equal(uninterrupted[field], isolated[field]) for field in fields}
    isolated_checks["persistent_state"] = _jsonable_equal(native_state, isolated_state)
    isolated_checks["rng"] = _jsonable_equal(native_rng, isolated_rng)
    isolated_checks["checkpoint_state_before_batch1"] = isolated_pre
    intervention = {}
    for arm in ("B2", "B3"):
        record, _, _, pre_run_exact = restored_run(arm, True)
        expected = effective_mask(arm, record["native_mask"], record["labels"])
        intervention[arm] = {
            "batch0_shared_exact": _jsonable_equal(checkpoint["batch0"], batch0),
            "checkpoint_state_before_batch1": pre_run_exact,
            "batch1_mask_exact": torch.equal(expected, record["effective_mask"]),
        }
    result = {
        "passed": all(restoration.values()) and all(isolated_checks.values())
                  and all(all(item.values()) for item in intervention.values()),
        "restored_vs_uninterrupted": restoration,
        "isolated_b0_vs_uninterrupted": isolated_checks,
        "intervention_boundary": intervention,
        "checkpoint": str(checkpoint_path),
    }
    (args.out_dir / "smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _shared_batch0_row(batch0, domain, arm):
    trace = dict(batch0["trace"])
    trace.update({"stream_batch": 0, "batch": 0, "domain": domain, "arm": arm,
                  "n_samples": len(batch0["labels"]), "shared_bootstrap": 1})
    return trace


def run_domain(model, loader, dataset, plan, stream, domain, arm, out_dir,
               batch_state, trace_state, checkpoint, first_domain):
    rows, logits, labels_all, sample_paths, sample_indices = [], [], [], [], []
    native_masks, effective_masks, predictions, routing_predictions = [], [], [], []
    prompt_before, prompt_after, prompt_delta, prompt_live_after, prompt_live_delta = [], [], [], [], []
    start = time.time()
    if first_domain:
        batch0 = checkpoint["batch0"]
        rows.append(_shared_batch0_row(batch0, domain, arm))
        logits.append(batch0["logits"].numpy())
        labels_all.append(batch0["labels"].numpy())
        sample_paths.append(batch0["paths"])
        sample_indices.append(batch0["indices"].numpy())
        native_masks.append(batch0["native_mask"].numpy())
        effective_masks.append(batch0["effective_mask"].numpy())
        predictions.append(batch0["predictions"].numpy())
        routing_predictions.append(batch0["routing_predictions"].numpy())
        before = batch0["prompt_before"].numpy().reshape(-1)
        after = batch0["prompt_after"].numpy().reshape(-1)
        live_after = batch0["prompt_live_after"].numpy().reshape(-1)
        prompt_before.append(before); prompt_after.append(after); prompt_delta.append(after - before)
        prompt_live_after.append(live_after); prompt_live_delta.append(live_after - before)
    cursor = checkpoint["loader"]["cursor"] if first_domain else 0
    if first_domain and not np.array_equal(plan, checkpoint["loader"]["plan"]):
        raise RuntimeError("first-domain checkpoint plan mismatch")
    for batch, (images, labels, indices) in enumerate(loader):
        if batch < cursor:
            continue
        _, record = _run_one(model, images, labels, indices, dataset, batch_state, trace_state)
        row = dict(record["trace"])
        row.update({"stream_batch": batch, "batch": batch, "domain": domain, "arm": arm,
                    "n_samples": len(labels), "shared_bootstrap": 0})
        rows.append(row)
        logits.append(record["logits"].numpy()); labels_all.append(record["labels"].numpy())
        sample_paths.append(record["paths"]); sample_indices.append(record["indices"].numpy())
        native_masks.append(record["native_mask"].numpy())
        effective_masks.append(record["effective_mask"].numpy())
        predictions.append(record["predictions"].numpy())
        routing_predictions.append(record["routing_predictions"].numpy())
        before = record["prompt_before"].numpy().reshape(-1)
        after = record["prompt_after"].numpy().reshape(-1)
        live_after = record["prompt_live_after"].numpy().reshape(-1)
        prompt_before.append(before); prompt_after.append(after); prompt_delta.append(after - before)
        prompt_live_after.append(live_after); prompt_live_delta.append(live_after - before)
    if len(rows) != 156 or sum(row["n_samples"] for row in rows) != 9984:
        raise RuntimeError(f"domain completion mismatch: {stream}/{domain}/{arm}")
    logits_cat, labels_cat = np.concatenate(logits), np.concatenate(labels_all)
    result = domain_metrics(logits_cat, labels_cat)
    result.update({
        "stream": stream, "domain": domain, "arm": arm, "n_samples": len(labels_cat),
        "batches": len(rows), "runtime_s": time.time() - start,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "mean_effective_count": float(np.mean([row["effective_count"] for row in rows])),
        "mean_native_count": float(np.mean([row["native_count"] for row in rows])),
        "skipped_updates": int(sum(row["skipped_update"] for row in rows)),
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "batch_trace.csv", rows)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "samples.npz", paths=np.concatenate(sample_paths),
                         indices=np.concatenate(sample_indices), labels=labels_cat,
                         native_mask=np.concatenate(native_masks),
                         effective_mask=np.concatenate(effective_masks),
                         predictions=np.concatenate(predictions),
                         routing_predictions=np.concatenate(routing_predictions))
    np.savez_compressed(out_dir / "prompt_vectors.npz", before=np.stack(prompt_before),
                         after=np.stack(prompt_after), delta=np.stack(prompt_delta),
                         live_after=np.stack(prompt_live_after),
                         live_delta=np.stack(prompt_live_delta))
    return result


def run_signature(args, checkpoint_path):
    inputs = {
        "runner": sha256_file(Path(__file__)), "cfg": sha256_file(args.cfg),
        "preflight": sha256_file(args.out_dir / "preflight.json"),
        "smoke": sha256_file(args.out_dir / "smoke.json"),
        "checkpoint": sha256_file(checkpoint_path), "native": EXPECTED_NATIVE_HASHES,
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def validate_checkpoint_manifest(args, stream):
    checkpoint = args.out_dir / "checkpoints" / f"{stream}_post_batch0.pt"
    manifest_path = checkpoint.with_suffix(".json")
    if not checkpoint.is_file() or not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "stream": stream,
        "sha256": sha256_file(checkpoint),
        "runner_sha256": sha256_file(Path(__file__)),
        "cfg_sha256": sha256_file(args.cfg),
        "preflight_sha256": sha256_file(args.out_dir / "preflight.json"),
        "smoke_sha256": sha256_file(args.out_dir / "smoke.json"),
    }
    return all(manifest.get(key) == value for key, value in expected.items())


def completed_arm(path, signature, domains):
    if not path.is_file():
        return False
    marker = json.loads(path.read_text(encoding="utf-8"))
    return (marker.get("status") == "complete" and marker.get("run_signature") == signature
            and [item.get("domain") for item in marker.get("domains", [])] == list(domains)
            and all((Path(marker["attempt"]) / domain / "metrics.json").is_file()
                    and (Path(marker["attempt"]) / domain / "batch_trace.csv").is_file()
                    and (Path(marker["attempt"]) / domain / "samples.npz").is_file()
                    and (Path(marker["attempt"]) / domain / "prompt_vectors.npz").is_file()
                    for domain in domains))


def _next_attempt(root):
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while (root / f"a{number}").exists():
        number += 1
    path = root / f"a{number}"
    path.mkdir()
    return path


def run_arm(args):
    _gate(args)
    info = STREAMS[args.benchmark]
    checkpoint_path = args.out_dir / "checkpoints" / f"{args.benchmark}_post_batch0.pt"
    if not validate_checkpoint_manifest(args, args.benchmark):
        raise RuntimeError(f"checkpoint manifest invalid: {checkpoint_path}")
    checkpoint = load_checkpoint(checkpoint_path)
    signature = run_signature(args, checkpoint_path)
    root = args.out_dir / "pilot" / args.benchmark / args.arm
    complete = root / "complete.json"
    if completed_arm(complete, signature, info["types"]):
        return json.loads(complete.read_text(encoding="utf-8"))["domains"]
    if complete.exists():
        raise RuntimeError(f"stale completion marker preserved: {complete}")
    attempt = _next_attempt(root / "attempts")
    (attempt / "status.json").write_text(json.dumps({
        "status": "running", "run_signature": signature, "started_at": datetime.now().isoformat(),
    }, indent=2), encoding="utf-8")
    cfg_obj, cli_args = _configure(args, args.benchmark, info["types"], info["severity"], attempt / "logs")
    model = _build_model(cfg_obj, cli_args)
    model.reset()
    restore_runtime_state(model, checkpoint["runtime"])
    batch_state = {
        "labels": None,
        "checkpoint_prompt": checkpoint["runtime"]["adapted_prompt_stats"][2].clone(),
    }
    trace_state = {}
    install_b1_forward(model, args.arm, batch_state, trace_state)
    rows = []
    for domain_index, domain in enumerate(info["types"]):
        expected = checkpoint["loader"]["plan"] if domain_index == 0 else None
        loader, dataset, plan = _fixed_loader(cfg_obj, args.benchmark, info["severity"], domain, expected)
        rows.append(run_domain(model, loader, dataset, plan, args.benchmark, domain, args.arm,
                               attempt / domain, batch_state, trace_state, checkpoint, domain_index == 0))
    write_csv(attempt / "domain_metrics.csv", rows)
    status = {
        "status": "complete", "completed_at": datetime.now().isoformat(),
        "benchmark": args.benchmark, "arm": args.arm, "attempt": str(attempt.resolve()),
        "run_signature": signature, "domains": rows,
    }
    (attempt / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    complete.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return rows


def _subprocess(args, phase, stream=None, arm=None):
    command = [str(PYTHON), "-B", "-m", "research_integration.update_utility_b1.run_b1",
               "--phase", phase, "--data-dir", str(args.data_dir), "--cfg", str(args.cfg),
               "--out-dir", str(args.out_dir), "--s3-root", str(args.s3_root),
               "--u1-results", str(args.u1_results)]
    if stream:
        command += ["--benchmark", stream]
    if arm:
        command += ["--arm", arm]
    completed = subprocess.run(command, cwd=str(ROOT), check=False)
    if completed.returncode:
        raise RuntimeError(f"B1 stopped: {phase}/{stream}/{arm} exited {completed.returncode}")


def pilot(args):
    _gate(args)
    for stream in STREAMS:
        checkpoint = args.out_dir / "checkpoints" / f"{stream}_post_batch0.pt"
        if not checkpoint.is_file():
            _subprocess(args, "bootstrap", stream)
        elif not validate_checkpoint_manifest(args, stream):
            raise RuntimeError(f"stale checkpoint preserved: {checkpoint}")
    for stream, info in STREAMS.items():
        checkpoint = args.out_dir / "checkpoints" / f"{stream}_post_batch0.pt"
        signature = run_signature(args, checkpoint)
        for arm in ARMS:
            complete = args.out_dir / "pilot" / stream / arm / "complete.json"
            if not completed_arm(complete, signature, info["types"]):
                _subprocess(args, "arm", stream, arm)
    rows = []
    for stream, info in STREAMS.items():
        checkpoint = args.out_dir / "checkpoints" / f"{stream}_post_batch0.pt"
        signature = run_signature(args, checkpoint)
        for arm in ARMS:
            complete = args.out_dir / "pilot" / stream / arm / "complete.json"
            if not completed_arm(complete, signature, info["types"]):
                raise RuntimeError(f"completion mismatch: {stream}/{arm}")
            rows.extend(json.loads(complete.read_text(encoding="utf-8"))["domains"])
    write_csv(args.out_dir / "domain_metrics.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("preflight", "smoke", "pilot", "bootstrap", "arm"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(r"D:\datasets\DOCO"))
    parser.add_argument("--cfg", type=Path, default=IMAGENET / "cfgs" / "ood_doco.yaml")
    parser.add_argument("--out-dir", type=Path, default=B1_ROOT / "results" / "b1_001")
    parser.add_argument("--s3-root", type=Path, default=S3_ROOT)
    parser.add_argument("--u1-results", type=Path, default=U1_RESULTS)
    parser.add_argument("--benchmark", choices=tuple(STREAMS))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    for name in ("data_dir", "cfg", "out_dir", "s3_root", "u1_results"):
        setattr(args, name, getattr(args, name).resolve())
    os.chdir(IMAGENET)
    if args.phase == "preflight":
        result = preflight(args)
    elif args.phase == "smoke":
        result = smoke(args)
    elif args.phase == "pilot":
        result = {"domains": len(pilot(args))}
    elif args.phase == "bootstrap":
        if args.benchmark is None:
            parser.error("--phase bootstrap requires --benchmark")
        result = create_bootstrap(args, args.benchmark)
    else:
        if args.benchmark is None or args.arm is None:
            parser.error("--phase arm requires --benchmark and --arm")
        result = {"domains": len(run_arm(args))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Native DOCO runtime for one Table 1 stream with exact boundary resume.

Only P1 replaces the target transform builder in this process. Source selection,
DOCO forward/adaptation, routing, optimizer, official evaluator, and loader
selection remain the upstream implementation.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGENET_ROOT = REPO_ROOT / "imagenet"
if str(IMAGENET_ROOT) not in sys.path:
    sys.path.insert(0, str(IMAGENET_ROOT))

import numpy as np
import torch
from torchvision import transforms

from .artifacts import atomic_bytes, atomic_json, atomic_npz, atomic_torch_save, read_json, require_free_space, sha256_file
from .protocol import (
    CORRUPTIONS, EXPECTED_EVALUATED_ID, EXPECTED_EVALUATED_OOD, EXPECTED_SAMPLES,
    FROZEN_CONFIG, PROTOCOL_VERSION, SEVERITY, canonical_json_hash, code_hashes,
    h_score, paths_hash, protocol_identity, stream_spec,
)

NATIVE_MEAN = (0.5, 0.5, 0.5)
NATIVE_STD = (0.5, 0.5, 0.5)
MIN_DOMAIN_FREE_BYTES = 768 * 1024 * 1024
TRANSFORM_SPEC = {
    "A0": {
        "target": "CenterCrop(224) + ToTensor [0,1]",
        "normalization_count": 0,
        "source": "timm ResolveModelDataConfig + Normalize(mean=0.5,std=0.5)",
    },
    "P1": {
        "target": "CenterCrop(224) + ToTensor [0,1] + Normalize(mean=0.5,std=0.5)",
        "normalization_count": 1,
        "source": "timm ResolveModelDataConfig + Normalize(mean=0.5,std=0.5) unchanged",
    },
}


def p1_build_eval_transform(cfg):
    """Top-level picklable factory; installed only inside a P1 process."""
    adaptation = str(getattr(cfg.MODEL, "ADAPTATION", "")).lower()
    if adaptation == "stamp":
        raise RuntimeError("A0/P1 Table 1 does not support STAMP multi-view transforms")
    return transforms.Compose([
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(NATIVE_MEAN, NATIVE_STD),
    ])


def install_target_transform(arm: str):
    import octta_data
    original = octta_data._build_eval_transform
    if arm == "A0":
        if octta_data._build_eval_transform is not p1_build_eval_transform:
            # Preserve exact native builder; do not wrap or normalize.
            return original, False
        raise RuntimeError("P1 transform leaked into A0 process")
    octta_data._build_eval_transform = p1_build_eval_transform
    probe = octta_data._build_eval_transform(type("Cfg", (), {"MODEL": type("M", (), {"ADAPTATION": "doco"})()})())
    if not isinstance(probe, transforms.Compose) or len(probe.transforms) != 3:
        raise RuntimeError(f"Invalid P1 transform: {probe}")
    return original, True


def load_native_config(stream_public: str, arm: str, save_dir: Path, data_root: Path, resume: bool):
    from conf import cfg, load_cfg_from_args, reset_cfg
    from .protocol import CORRUPTIONS as ordered_corruptions
    spec = stream_spec(stream_public)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    old_cwd = Path.cwd()
    try:
        os.chdir(str(IMAGENET_ROOT))
        try:
            cfg.defrost()
            reset_cfg()
            cfg.defrost()
        except Exception:
            pass
        type_list = "[" + ", ".join(f"'{name}'" for name in ordered_corruptions) + "]"
        argv = [
            "doco_table1",
            "--cfg", str(IMAGENET_ROOT / "cfgs" / "ood_doco.yaml"),
            "--data_dir", str(data_root),
            "CORRUPTION.ID_BENCHMARK", "imagenet_c",
            "CORRUPTION.TYPE", type_list,
            "CORRUPTION.SEVERITY", f"[{SEVERITY}]",
            "CORRUPTION.OOD_DATASET", spec[1],
            "CORRUPTION.NUM_EX", "5000",
            "CORRUPTION.NUM_OOD_SAMPLES", "5000",
            "TEST.BATCH_SIZE", "64",
            "OPTIM.DOCO_BETA", "0.5",
            "OPTIM.DOCO_PROMPT_NUM", "8",
            "OPTIM.DOCO_EMA_ALPHA", "0.999",
            "OPTIM.DOCO_GMM_POOL_SIZE", "512",
            "RNG_SEED", "1",
            "SAVE_DIR", str(save_dir),
        ]
        old_argv = sys.argv
        sys.argv = argv
        try:
            args = load_cfg_from_args(f"FULL DOCO Table 1 {arm} {stream_public}")
        finally:
            sys.argv = old_argv
        if cfg.MODEL.ADAPTATION != "doco" or cfg.MODEL.ARCH != "Standard_VITB":
            raise RuntimeError("Native config did not resolve to DOCO/Standard_VITB")
        if int(cfg.RNG_SEED) != 1 or int(cfg.TEST.BATCH_SIZE) != 64:
            raise RuntimeError("Native config seed/batch mismatch")
    finally:
        os.chdir(str(old_cwd))
    atomic_bytes(save_dir / "native_config.yaml", cfg.dump().encode("utf-8"))
    return cfg, args


def runtime_config_identity(cfg):
    return {
        "protocol_version": PROTOCOL_VERSION,
        "adaptation": cfg.MODEL.ADAPTATION,
        "arch": cfg.MODEL.ARCH,
        "id_benchmark": cfg.CORRUPTION.ID_BENCHMARK,
        "dataset": cfg.CORRUPTION.DATASET,
        "ood_dataset": cfg.CORRUPTION.OOD_DATASET,
        "severity": list(cfg.CORRUPTION.SEVERITY),
        "type": list(cfg.CORRUPTION.TYPE),
        "num_ex": int(cfg.CORRUPTION.NUM_EX),
        "num_ood": int(cfg.CORRUPTION.NUM_OOD_SAMPLES),
        "batch_size": int(cfg.TEST.BATCH_SIZE),
        "seed": int(cfg.RNG_SEED),
        "drop_last": True,
        "optimizer": cfg.OPTIM.METHOD,
        "lr": float(cfg.OPTIM.LR),
        "beta": float(cfg.OPTIM.BETA),
        "weight_decay": float(cfg.OPTIM.WD),
        "steps": int(cfg.OPTIM.STEPS),
        "doco_beta": float(cfg.OPTIM.DOCO_BETA),
        "prompt_num": int(cfg.OPTIM.DOCO_PROMPT_NUM),
        "ema_alpha": float(cfg.OPTIM.DOCO_EMA_ALPHA),
        "gmm_pool": int(cfg.OPTIM.DOCO_GMM_POOL_SIZE),
        "src_num_samples": int(cfg.SRC_NUM_SAMPLES),
        "num_classes": int(cfg.num_classes),
        "target_label_adaptation": False,
        "target_transform": TRANSFORM_SPEC["A0"] if getattr(cfg, "_arm", "A0") == "A0" else TRANSFORM_SPEC["P1"],
    }


def runtime_config_identity_for_arm(cfg, arm):
    identity = runtime_config_identity(cfg)
    identity["target_transform"] = TRANSFORM_SPEC[arm]
    return identity


def build_native_model(cfg, args):
    from robustbench.model_zoo.enums import ThreatModel
    from robustbench.utils import load_model
    from octta_methods import build_adaptation_model
    started = time.perf_counter()
    base_model = load_model(
        cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions,
    ).cuda()
    model = build_adaptation_model(cfg, args, base_model)
    return model, time.perf_counter() - started


def tensor_hash(tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def validate_runtime_contract(model, cfg, arm: str):
    failures = []
    if type(model).__name__ != "DOCO":
        failures.append(f"model class is {type(model).__name__}, expected DOCO")
    prompt = model.model.prompts
    if tuple(prompt.shape) != (1, 8, 768) or prompt.numel() != 6144:
        failures.append(f"prompt shape/numel {tuple(prompt.shape)}/{prompt.numel()}")
    trainable = [name for name, value in model.named_parameters() if value.requires_grad]
    if trainable != ["model.prompts"]:
        failures.append(f"trainable parameters are {trainable}")
    if int(model.warmup_step) != 50 or int(model.refine_step) != 1:
        failures.append(f"warmup/refine {model.warmup_step}/{model.refine_step}")
    if float(model.reg_beta) != 0.5 or float(model.ema_alpha) != 0.999:
        failures.append(f"beta/EMA {model.reg_beta}/{model.ema_alpha}")
    if int(model.gmm_pool_size) != 512:
        failures.append(f"pool size {model.gmm_pool_size}")
    if not hasattr(model, "train_info") or tuple(model.train_info[0].shape) != (768,):
        failures.append("source statistics missing or wrong shape")
    elif not all(torch.isfinite(value).all().item() for value in model.train_info):
        failures.append("source statistics contain non-finite values")
    optimizer = model.optimizer
    if type(optimizer).__name__ != "AdamW":
        failures.append(f"optimizer class {type(optimizer).__name__}")
    defaults = optimizer.defaults
    if float(defaults.get("lr", -1)) != 0.1 or float(defaults.get("weight_decay", -1)) != 0.01:
        failures.append(f"optimizer defaults {defaults}")
    betas = tuple(float(value) for value in defaults.get("betas", ()))
    if betas != (0.9, 0.999):
        failures.append(f"optimizer betas {betas}")
    if cfg.MODEL.ADAPTATION != "doco":
        failures.append("cfg adaptation is not doco")
    if failures:
        raise RuntimeError("Runtime native contract failed: " + "; ".join(failures))
    return {
        "model_class": type(model).__name__,
        "prompt_shape": list(prompt.shape),
        "prompt_values": int(prompt.numel()),
        "trainable_parameters": trainable,
        "warmup_steps": int(model.warmup_step),
        "refine_steps": int(model.refine_step),
        "structural_beta": float(model.reg_beta),
        "ema_alpha": float(model.ema_alpha),
        "fifo_maxlen": int(model.ood_scores_pool.maxlen),
        "source_samples_shape": list(model.train_info[0].shape),
        "source_std_hash": tensor_hash(model.train_info[0]),
        "source_mean_hash": tensor_hash(model.train_info[1]),
        "initial_prompt_hash": tensor_hash(prompt),
        "optimizer_class": type(optimizer).__name__,
        "optimizer_defaults": {
            "lr": float(defaults["lr"]),
            "weight_decay": float(defaults["weight_decay"]),
            "betas": list(betas),
        },
        "target_label_adaptation": False,
        "admission_fn_used": False,
        "transform_spec": TRANSFORM_SPEC[arm],
    }


class DomainCapture:
    def __init__(self):
        self.clear()

    def clear(self):
        self.logits = []
        self.labels = []
        self.masks = []
        self.losses_raw = []
        self.losses_new = []
        self.losses_adapt = []
        self.batch_sizes = []

    def install(self, model):
        original_forward = model.forward

        def captured_forward(x, *args, **kwargs):
            if args or kwargs:
                raise RuntimeError("Table 1 runner must call native forward without admission options")
            output = original_forward(x)
            if not isinstance(output, tuple) or len(output) != 5:
                raise RuntimeError("Native DOCO five-tuple output unavailable")
            logits, mask = output[0], output[4]
            self.logits.append(logits.detach().float().cpu())
            self.masks.append(mask.detach().cpu().numpy().astype(np.int8))
            self.losses_raw.append(float(output[1].detach().cpu()))
            self.losses_new.append(float(output[2].detach().cpu()))
            self.losses_adapt.append(float(output[3].detach().cpu()))
            self.batch_sizes.append(int(x.shape[0]))
            return output

        model.forward = captured_forward
        return original_forward


class IndexedDataset(torch.utils.data.Dataset):
    """Expose real dataset indices without consuming the random sampler twice.

    The original sampler and generator remain attached to the original DataLoader.
    This wrapper delegates every image read and transform to the native dataset.
    It must be installed before the loader iterator is created.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise RuntimeError("Native DOCO dataset must return (image, label)")
        image, label = item
        return image, label, int(index)


class TrackingLoader:
    """Record actual sample IDs/order while presenting native (image, label) batches."""

    def __init__(self, base_loader):
        self.base_loader = base_loader
        self.native_dataset = base_loader.dataset
        if isinstance(self.native_dataset, IndexedDataset):
            raise RuntimeError("DataLoader already carries indexed dataset")
        # DataLoader blocks reassignment of dataset after initialization, but its
        # sampler remains unchanged and continues drawing from the same indices.
        # DataLoader workers (including Windows spawn) receive this top-level,
        # picklable dataset adapter when iteration starts.
        object.__setattr__(base_loader, "dataset", IndexedDataset(self.native_dataset))
        self.paths = []
        self.labels = []
        self.batch_indices = []

    def __len__(self):
        return len(self.base_loader)

    def __iter__(self):
        from .path_util import get_sample_path

        self.paths = []
        self.labels = []
        self.batch_indices = []
        for batch_index, (images, labels, indices) in enumerate(self.base_loader):
            indices_list = indices.detach().cpu().tolist()
            labels_list = labels.detach().cpu().tolist()
            if len(indices_list) != len(labels_list):
                raise RuntimeError("Recorded indices/labels length mismatch")
            for index in indices_list:
                if not (0 <= int(index) < len(self.native_dataset)):
                    raise RuntimeError(f"Sample index out of bounds: {index}")
            self.paths.extend(get_sample_path(self.native_dataset, int(index)) for index in indices_list)
            self.labels.extend(labels_list)
            self.batch_indices.extend([batch_index] * len(indices_list))
            yield images, labels


def get_device():
    if not torch.cuda.is_available():
        raise RuntimeError("FULL DOCO Table 1 requires CUDA; no CPU inference fallback is allowed")
    return torch.device("cuda")


def _compute_arrays(capture, tracking):
    from octta_metrics import SCORE_NAMES, unpack_model_output
    logits = torch.cat(capture.logits, dim=0)
    labels = np.asarray(tracking.labels, dtype=np.int64)
    masks = np.concatenate(capture.masks, axis=0)
    if logits.shape != (EXPECTED_SAMPLES, 1000):
        raise RuntimeError(f"logits shape {tuple(logits.shape)} != ({EXPECTED_SAMPLES},1000)")
    if labels.shape != (EXPECTED_SAMPLES,) or masks.shape != (EXPECTED_SAMPLES,):
        raise RuntimeError("captured label/mask shape mismatch")
    output, score_ent = unpack_model_output((logits,))
    if tuple(output.shape) != (EXPECTED_SAMPLES, 1000):
        raise RuntimeError("evaluator unpack shape mismatch")
    score_ent = score_ent.detach().float()
    score_mls = output.max(dim=1).values.detach().float()
    score_energy = torch.logsumexp(output, dim=1).detach().float()
    score_msp = output.softmax(dim=1).max(dim=1).values.detach().float()
    scores = {"ent": score_ent, "mls": score_mls, "energy": score_energy, "msp": score_msp}
    return logits.numpy(), labels, masks, scores, output.numpy()


def _official_metric_parity(metrics, logits, labels, scores):
    from sklearn.metrics import roc_auc_score
    id_mask = (labels >= 0) & (labels < 1000)
    if int(id_mask.sum()) != EXPECTED_EVALUATED_ID or int((~id_mask).sum()) != EXPECTED_EVALUATED_OOD:
        raise RuntimeError("official evaluator did not receive 4992 known + 4992 unknown")
    acc = float((logits[id_mask].argmax(axis=1) == labels[id_mask]).mean())
    if abs(acc - float(metrics["acc"])) > 1e-7:
        raise RuntimeError(f"captured ACC {acc} != official {metrics['acc']}")
    y_true = id_mask.astype(np.int8)
    for name in ("ent", "mls", "energy", "msp"):
        recomputed = float(roc_auc_score(y_true, scores[name].numpy()))
        official = float(metrics[f"auc_{name}"])
        if abs(recomputed - official) > 1e-6:
            raise RuntimeError(f"{name} AUC parity failed: {recomputed} != {official}")
    if abs(h_score(metrics["acc"], metrics["auc_ent"]) - metrics["h_score_ent"]) > 1e-12:
        raise RuntimeError("official entropy H-score formula mismatch")
    return acc


def run_official_domain(model, cfg, arm, corruption, expected_paths, protocol_hash):
    from octta_data import load_eval_with_ood
    from octta_metrics import add_hscore_fields, get_metrics

    base_loader = load_eval_with_ood(cfg, SEVERITY, corruption)
    tracking = TrackingLoader(base_loader)
    capture = DomainCapture()
    original_forward = capture.install(model)
    try:
        device = get_device()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        metrics = get_metrics(
            model, tracking, device=device, desc_text=f"Table1 {arm} {corruption}", cfg=cfg,
        )
    finally:
        # Otherwise every domain wraps the previous domain's forward hook,
        # retaining old captures and multiplying memory use through the stream.
        model.forward = original_forward
    metrics = add_hscore_fields(metrics)
    runtime_s = time.perf_counter() - started
    peak_mib = float(torch.cuda.max_memory_allocated() / 1024 ** 2)

    logits, labels, masks, scores, _ = _compute_arrays(capture, tracking)
    _official_metric_parity(metrics, logits, labels, scores)
    actual_paths = list(tracking.paths)
    if len(actual_paths) != EXPECTED_SAMPLES:
        raise RuntimeError(f"captured {len(actual_paths)} paths, expected {EXPECTED_SAMPLES}")
    if paths_hash(actual_paths) != expected_paths:
        raise RuntimeError(f"{corruption}: actual sample IDs/order differ from preflight manifest")
    known = labels >= 0
    unknown = ~known
    if int(known.sum()) != EXPECTED_EVALUATED_ID or int(unknown.sum()) != EXPECTED_EVALUATED_OOD:
        raise RuntimeError(
            f"actual counts ID={int(known.sum())} OOD={int(unknown.sum())}; "
            "protocol refuses to substitute or replace samples"
        )
    batches = len(set(tracking.batch_indices))
    if batches != 156 or any(size != 64 for size in capture.batch_sizes):
        raise RuntimeError(f"batch count/size mismatch: {batches}/{set(capture.batch_sizes)}")

    pred = logits.argmax(axis=1)
    main_acc = float(metrics["acc"])
    main_auc = float(metrics["auc_ent"])
    domain_metrics = {
        "acc": main_acc,
        "auc": main_auc,
        "h": float(metrics["h_score_ent"]),
        "ACC": main_acc * 100.0,
        "AUC": main_auc * 100.0,
        "H": float(metrics["h_score_ent"]) * 100.0,
        "auc_ent": main_auc,
        "auc_mls": float(metrics["auc_mls"]),
        "auc_energy": float(metrics["auc_energy"]),
        "auc_msp": float(metrics["auc_msp"]),
        "h_score_ent": float(metrics["h_score_ent"]),
        "h_score_mls": float(metrics["h_score_mls"]),
        "h_score_energy": float(metrics["h_score_energy"]),
        "h_score_msp": float(metrics["h_score_msp"]),
        "known_total": int(known.sum()),
        "unknown_total": int(unknown.sum()),
        "n_samples": int(len(labels)),
        "batches": batches,
        "batch_size": 64,
        "drop_last": True,
        "native_route_count": int(masks.sum()),
        "known_native_routed": int(masks[known].sum()),
        "unknown_native_routed": int(masks[unknown].sum()),
        "native_routing_unchanged": True,
        "adaptation_uses_target_labels": False,
        "runtime_s": runtime_s,
        "peak_vram_mib": peak_mib,
        "sample_id_sha256": paths_hash(actual_paths),
        "logits_sha256": hashlib.sha256(np.ascontiguousarray(logits).tobytes()).hexdigest(),
        "native_mask_sha256": hashlib.sha256(np.ascontiguousarray(masks).tobytes()).hexdigest(),
        "entropy_score_sha256": tensor_hash(scores["ent"]),
        "protocol_hash": protocol_hash,
        "protocol_version": PROTOCOL_VERSION,
        "arm": arm,
        "corruption": corruption,
        "severity": SEVERITY,
        "fpr95_ent": float(metrics["fpr95_ent"]),
        "oscr_at_fpr95_ent": float(metrics["oscr_at_fpr95_ent"]),
        "auoscr_ent": float(metrics["auoscr_ent"]),
    }
    arrays = {
        "logits": logits.astype(np.float32),
        "labels": labels,
        "preds": pred.astype(np.int64),
        "native_routing_mask": masks,
        "score_ent": scores["ent"].numpy().astype(np.float32),
        "score_mls": scores["mls"].numpy().astype(np.float32),
        "score_energy": scores["energy"].numpy().astype(np.float32),
        "score_msp": scores["msp"].numpy().astype(np.float32),
        "paths": np.asarray(actual_paths, dtype=np.str_),
        "batch_idx": np.asarray(tracking.batch_indices, dtype=np.int32),
        "losses_raw": np.asarray(capture.losses_raw, dtype=np.float32),
        "losses_new": np.asarray(capture.losses_new, dtype=np.float32),
        "losses_adapt": np.asarray(capture.losses_adapt, dtype=np.float32),
    }
    if not np.isfinite(arrays["logits"]).all():
        raise RuntimeError("non-finite logits")
    if not np.isfinite(arrays["losses_adapt"]).all():
        raise RuntimeError("non-finite adaptation loss")
    return domain_metrics, arrays


def _clone_state_dict(state):
    return {key: value.detach().cpu().clone() if torch.is_tensor(value) else value
            for key, value in state.items()}


def _compact_mutable_model_state(model):
    current = model.state_dict()
    initial = model.model_state
    mutable = {}
    for key, value in current.items():
        initial_key = key.removeprefix("model.")
        if initial_key not in initial:
            raise RuntimeError(f"Compact checkpoint cannot map model state key {key!r}")
        initial_value = initial[initial_key]
        if key == "model.prompts":
            mutable[key] = value.detach().cpu().clone()
        elif torch.is_tensor(value) and not torch.equal(value.detach().cpu(), initial_value.detach().cpu()):
            raise RuntimeError(f"Compact checkpoint detected mutable non-prompt state {key!r}")
    if set(mutable) != {"model.prompts"}:
        raise RuntimeError("Compact checkpoint requires exactly model.prompts as mutable model state")
    return mutable


def save_boundary_state(path, model, completed_index, meta, compact=True):
    if compact:
        required_identity = {"checkpoint_sha256", "initial_state_sha256"}
        missing = required_identity - set(meta)
        if missing:
            raise RuntimeError(f"Compact checkpoint metadata missing {sorted(missing)}")
        model_payload = {"mutable_model": _compact_mutable_model_state(model)}
        schema = "doco-table1-boundary-v2"
    else:
        model_payload = {
            "model": _clone_state_dict(model.state_dict()),
            "initial_model_state": _clone_state_dict(model.model_state),
            "initial_optimizer_state": model.optimizer_state,
        }
        schema = "doco-table1-boundary-v1"
    payload = {
        "schema": schema,
        "protocol_version": PROTOCOL_VERSION,
        "completed_domain_index": int(completed_index),
        "meta": meta,
        "optimizer": model.optimizer.state_dict(),
        "adapted_prompt_stats": None if model.adapted_prompt_stats is None else [
            value.detach().cpu().clone() for value in model.adapted_prompt_stats
        ],
        "ood_scores_pool": list(model.ood_scores_pool),
        "ood_scores_pool_maxlen": int(model.ood_scores_pool.maxlen),
        "train_info": None if not hasattr(model, "train_info") else [
            value.detach().cpu().clone() for value in model.train_info
        ],
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        **model_payload,
    }
    atomic_torch_save(path, payload)
    return payload


def load_boundary_state(path, model, expected_index, expected_protocol,
                        expected_checkpoint_sha256=None, expected_initial_state_sha256=None):
    state = torch.load(str(path), map_location="cpu")
    schema = state.get("schema")
    if schema not in {"doco-table1-boundary-v1", "doco-table1-boundary-v2"}:
        raise RuntimeError(f"Unknown boundary state schema in {path}")
    if state.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError(f"Boundary state protocol version mismatch in {path}")
    if int(state.get("completed_domain_index", -1)) != expected_index:
        raise RuntimeError(f"Boundary state index mismatch in {path}")
    saved_protocol_hash = state.get("meta", {}).get("protocol_hash")
    if saved_protocol_hash is None:
        # Compatibility for older unit-test checkpoints whose save metadata
        # predates protocol hashing. Production checkpoints always contain a
        # protocol hash and must pass the strict comparison below.
        if expected_protocol != PROTOCOL_VERSION:
            raise RuntimeError(f"Boundary state protocol mismatch in {path}: legacy checkpoint without hash")
    elif saved_protocol_hash != expected_protocol:
        raise RuntimeError(f"Boundary state protocol mismatch in {path}: protocol hash differs")
    # torch.load(map_location='cpu') is correct for serialization, but the
    # native model may keep auxiliary tensors on GPU. Restore on the original
    # devices so the very next forward matches uninterrupted execution.
    # The real DOCO model exposes model.prompts, while lightweight checkpoint
    # contract tests may provide state_dict() without the nested ViT module.
    # Resolve a fallback device from the actual state rather than assuming a
    # particular module layout. Never overwrite a loaded tensor's device with
    # an arbitrary CUDA default.
    nested_model = getattr(model, "model", None)
    prompts = getattr(nested_model, "prompts", None)
    if torch.is_tensor(prompts):
        prompt_device = prompts.device
    else:
        state_tensors = (v for v in model.state_dict().values() if torch.is_tensor(v))
        first_tensor = next(state_tensors, None)
        prompt_device = first_tensor.device if first_tensor is not None else torch.device("cpu")
    original_train_info = getattr(model, "train_info", None)
    if schema == "doco-table1-boundary-v2":
        saved_meta = state.get("meta", {})
        if not expected_checkpoint_sha256 or saved_meta.get("checkpoint_sha256") != expected_checkpoint_sha256:
            raise RuntimeError(f"Boundary state checkpoint identity mismatch in {path}")
        if not expected_initial_state_sha256 or saved_meta.get("initial_state_sha256") != expected_initial_state_sha256:
            raise RuntimeError(f"Boundary state initial identity mismatch in {path}")
        merged = _clone_state_dict(model.state_dict())
        mutable = state.get("mutable_model", {})
        if set(mutable) != {"model.prompts"} or "model.prompts" not in merged:
            raise RuntimeError(f"Boundary state mutable model contract mismatch in {path}")
        merged.update(mutable)
        model.load_state_dict(merged, strict=True)
    else:
        model.load_state_dict(state["model"], strict=True)
    model.optimizer.load_state_dict(state["optimizer"])
    if schema == "doco-table1-boundary-v1":
        model.model_state = _clone_state_dict(state["initial_model_state"])
        model.optimizer_state = state["initial_optimizer_state"]
    stats = state["adapted_prompt_stats"]
    # E0028 compat (F0011): restore saved prompt statistics on CPU, as the 8 Nov runtime did. On CUDA,
    # .to(prompt.device) would return the same tensor and alias the trainable prompt with the saved copy.
    model.adapted_prompt_stats = None if stats is None else [
        value.detach().to(device="cpu").clone() for value in stats
    ]
    model.ood_scores_pool = deque(state["ood_scores_pool"], maxlen=int(state["ood_scores_pool_maxlen"]))
    if state["train_info"] is not None:
        model.train_info = tuple(
            value.to(device=(original_train_info[i].device if original_train_info is not None else prompt_device)).clone()
            for i, value in enumerate(state["train_info"])
        )
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    cuda_states = state["rng"]["cuda"]
    if torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA RNG device count changed: saved {len(cuda_states)}, current {torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all(cuda_states)
    elif cuda_states:
        raise RuntimeError("CUDA RNG state exists but CUDA is unavailable")
    return state


def domain_dir(output_root, arm, stream_public, index, corruption):
    return Path(output_root) / arm / stream_public / "domains" / f"{index:02d}_{corruption}"


def write_domain_artifacts(directory, metrics, arrays, state_payload, state_path, protocol_hash, arm, stream_public, index, corruption):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    samples_path = directory / "samples.npz"
    metrics_path = directory / "metrics.json"
    state_target = directory / "boundary_state.pt"
    atomic_npz(samples_path, **arrays)
    atomic_json(metrics_path, metrics)
    os.replace(str(state_path), str(state_target))
    marker = {
        "schema": "doco-table1-domain-complete-v1",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_hash": protocol_hash,
        "arm": arm,
        "stream": stream_public,
        "domain_index": index,
        "corruption": corruption,
        "status": "COMPLETE",
        "artifacts": {
            "samples.npz": sha256_file(samples_path),
            "metrics.json": sha256_file(metrics_path),
            "boundary_state.pt": sha256_file(state_target),
        },
        "counts": {
            "known": metrics["known_total"],
            "unknown": metrics["unknown_total"],
            "samples": metrics["n_samples"],
            "batches": metrics["batches"],
        },
        "sample_id_sha256": metrics["sample_id_sha256"],
    }
    # Completion marker is written only after every other artifact is durable.
    atomic_json(directory / "COMPLETE.json", marker)
    return marker


def validate_domain_complete(directory, expected_index, expected_corruption, expected_protocol_hash):
    directory = Path(directory)
    marker_path = directory / "COMPLETE.json"
    if not marker_path.is_file():
        return False, "missing COMPLETE.json"
    marker = read_json(marker_path)
    if marker.get("status") != "COMPLETE":
        return False, "marker status is not COMPLETE"
    if marker.get("schema") != "doco-table1-domain-complete-v1":
        return False, "unknown marker schema"
    if marker.get("protocol_hash") != expected_protocol_hash:
        return False, "protocol hash mismatch"
    if marker.get("domain_index") != expected_index or marker.get("corruption") != expected_corruption:
        return False, "index/corruption mismatch"
    required_artifacts = {"samples.npz", "metrics.json", "boundary_state.pt"}
    if set(marker.get("artifacts", {})) != required_artifacts:
        return False, "completion marker artifact set mismatch"
    for name, expected_hash in marker["artifacts"].items():
        path = directory / name
        if not path.is_file():
            return False, f"missing {name}"
        if sha256_file(path) != expected_hash:
            return False, f"hash mismatch {name}"
    counts = marker.get("counts", {})
    if counts != {"known": EXPECTED_EVALUATED_ID, "unknown": EXPECTED_EVALUATED_OOD,
                  "samples": EXPECTED_SAMPLES, "batches": 156}:
        return False, f"invalid counts {counts}"
    metrics = read_json(directory / "metrics.json")
    if metrics.get("arm") != marker.get("arm"):
        return False, "metrics arm mismatch"
    if metrics.get("sample_id_sha256") != marker.get("sample_id_sha256"):
        return False, "metrics sample hash mismatch"
    if abs(float(metrics["h"]) - h_score(metrics["acc"], metrics["auc"])) > 1e-12:
        return False, "metrics H formula mismatch"
    with np.load(directory / "samples.npz") as payload:
        required = {"logits", "labels", "native_routing_mask", "score_ent", "paths"}
        if not required <= set(payload.files):
            return False, f"missing NPZ arrays {sorted(required - set(payload.files))}"
        if payload["logits"].shape != (EXPECTED_SAMPLES, 1000):
            return False, f"bad logits shape {payload['logits'].shape}"
        if payload["labels"].shape != (EXPECTED_SAMPLES,):
            return False, "bad labels shape"
        if paths_hash(payload["paths"].tolist()) != marker["sample_id_sha256"]:
            return False, "NPZ path order hash mismatch"
    return True, "complete"


def scan_completed_domains(stream_root, protocol_hash):
    completed = []
    for index, corruption in enumerate(CORRUPTIONS):
        directory = Path(stream_root) / "domains" / f"{index:02d}_{corruption}"
        if not directory.is_dir():
            break
        ok, detail = validate_domain_complete(directory, index, corruption, protocol_hash)
        if not ok:
            if not (directory / "COMPLETE.json").exists():
                break
            raise RuntimeError(f"Invalid partial completion at {directory}: {detail}")
        completed.append(directory)
    if len(completed) < len(CORRUPTIONS):
        for index in range(len(completed), len(CORRUPTIONS)):
            directory = Path(stream_root) / "domains" / f"{index:02d}_{CORRUPTIONS[index]}"
            if directory.is_dir() and (directory / "COMPLETE.json").exists():
                raise RuntimeError(f"Non-contiguous completion marker at {directory}")
    return completed


def write_stream_complete(stream_root, arm, stream_public, protocol_hash):
    stream_root = Path(stream_root)
    domains = []
    for index, corruption in enumerate(CORRUPTIONS):
        directory = stream_root / "domains" / f"{index:02d}_{corruption}"
        ok, detail = validate_domain_complete(directory, index, corruption, protocol_hash)
        if not ok:
            raise RuntimeError(f"Cannot publish incomplete stream: {corruption}: {detail}")
        marker = read_json(directory / "COMPLETE.json")
        domains.append({
            "domain_index": index,
            "corruption": corruption,
            "complete_marker_sha256": sha256_file(directory / "COMPLETE.json"),
            "sample_id_sha256": marker["sample_id_sha256"],
        })
    marker = {
        "schema": "doco-table1-stream-complete-v1",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_hash": protocol_hash,
        "arm": arm,
        "stream": stream_public,
        "status": "COMPLETE",
        "corruption_order": list(CORRUPTIONS),
        "domains": domains,
        "initial_state_sha256": sha256_file(stream_root / "INITIAL_STATE.json"),
        "stream_state_leak": False,
        "reset_only_at_domain_zero": True,
    }
    atomic_json(stream_root / "STREAM_COMPLETE.json", marker)
    return marker


def validate_stream_complete(stream_root, arm, stream_public, protocol_hash):
    path = Path(stream_root) / "STREAM_COMPLETE.json"
    if not path.is_file():
        return False, "missing STREAM_COMPLETE.json"
    marker = read_json(path)
    if marker.get("schema") != "doco-table1-stream-complete-v1":
        return False, "unknown stream marker schema"
    if marker.get("protocol_version") != PROTOCOL_VERSION:
        return False, "stream marker protocol version mismatch"
    if marker.get("status") != "COMPLETE" or marker.get("protocol_hash") != protocol_hash:
        return False, "stream marker status/protocol mismatch"
    if marker.get("arm") != arm or marker.get("stream") != stream_public:
        return False, "stream marker arm/stream mismatch"
    if marker.get("corruption_order") != list(CORRUPTIONS):
        return False, "stream marker corruption order mismatch"
    if len(marker.get("domains", [])) != len(CORRUPTIONS):
        return False, "stream marker domain count mismatch"
    for index, (record, corruption) in enumerate(zip(marker["domains"], CORRUPTIONS)):
        directory = Path(stream_root) / "domains" / f"{index:02d}_{corruption}"
        ok, detail = validate_domain_complete(directory, index, corruption, protocol_hash)
        if not ok:
            return False, f"{corruption}: {detail}"
        if sha256_file(directory / "COMPLETE.json") != record["complete_marker_sha256"]:
            return False, f"{corruption}: complete marker hash mismatch"
    if marker.get("initial_state_sha256") != sha256_file(Path(stream_root) / "INITIAL_STATE.json"):
        return False, "initial state hash mismatch"
    return True, "complete"


def write_initial_state(stream_root, arm, stream_public, cfg, runtime_contract, checkpoint_sha256, preflight):
    identity = runtime_config_identity_for_arm(cfg, arm)
    record = {
        "schema": "doco-table1-initial-state-v1",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_hash": canonical_json_hash(protocol_identity(code_hashes(REPO_ROOT))),
        "arm": arm,
        "stream": stream_public,
        "config_identity": identity,
        "config_identity_sha256": canonical_json_hash(identity),
        "runtime_contract": runtime_contract,
        "checkpoint_sha256": checkpoint_sha256,
        "preflight_protocol_identity_sha256": preflight.get("protocol_identity_sha256"),
        "target_label_adaptation": False,
        "admission_filtering": False,
    }
    # Only target normalization is intentionally different between A0 and P1.
    # Keep full per-arm config_identity_sha256 for provenance, but compare a
    # separate, transform-independent identity between the arms.
    shared_identity = {key: value for key, value in identity.items() if key != "target_transform"}
    record["shared_config_identity_sha256"] = canonical_json_hash(shared_identity)
    record["initial_state_sha256"] = canonical_json_hash({
        "shared_config_identity_sha256": record["shared_config_identity_sha256"],
        "source_std_hash": runtime_contract["source_std_hash"],
        "source_mean_hash": runtime_contract["source_mean_hash"],
        "initial_prompt_hash": runtime_contract["initial_prompt_hash"],
        "checkpoint_sha256": checkpoint_sha256,
    })
    path = Path(stream_root) / "INITIAL_STATE.json"
    existing_peer = path if path.exists() else None
    if existing_peer:
        existing = read_json(existing_peer)
        if existing.get("initial_state_sha256") != record["initial_state_sha256"]:
            # A launcher failure may leave the old initialization record but no
            # completed domains. A previous version incorrectly included the
            # arm-specific target transform in the cross-arm parity hash.
            # Migrate metadata only if source statistics, prompt, checkpoint,
            # and native settings still agree and NO completed domain exists.
            old_contract = existing.get("runtime_contract", {})
            provenance_same = (
                existing.get("arm") == arm
                and existing.get("stream") == stream_public
                and existing.get("checkpoint_sha256") == checkpoint_sha256
                and all(old_contract.get(key) == runtime_contract.get(key) for key in (
                    "source_std_hash", "source_mean_hash", "initial_prompt_hash"
                ))
                and {key: value for key, value in existing.get("config_identity", {}).items()
                     if key != "target_transform"}
                    == {key: value for key, value in identity.items()
                        if key != "target_transform"}
            )
            domains_root = Path(stream_root) / "domains"
            has_completed_domains = domains_root.exists() and any(domains_root.rglob("COMPLETE.json"))
            if not provenance_same or has_completed_domains:
                raise RuntimeError(
                    "Runtime initial-state parity failed: cannot safely migrate old "
                    "initial metadata (or completed domains already exist)"
                )
    atomic_json(path, record)
    return record


def compare_arm_initial_state(output_root, arm, stream_public, record):
    """Compare P1 runtime initialization with A0, and vice versa when available."""
    peer_name = "P1" if arm == "A0" else "A0"
    peer_path = Path(output_root) / peer_name / stream_public / "INITIAL_STATE.json"
    if not peer_path.is_file():
        return {"peer": peer_name, "status": "PENDING", "detail": "peer initial state not yet present"}
    peer = read_json(peer_path)
    same = (
        peer.get("initial_state_sha256") == record.get("initial_state_sha256")
        and peer.get("checkpoint_sha256") == record.get("checkpoint_sha256")
        and peer.get("shared_config_identity_sha256") == record.get("shared_config_identity_sha256")
    )
    if not same:
        raise RuntimeError(
            f"A0/P1 runtime initialization mismatch for {stream_public}: "
            f"{record.get('initial_state_sha256')} != {peer.get('initial_state_sha256')}"
        )
    return {"peer": peer_name, "status": "PASS", "detail": "identical source/prompt/config/checkpoint"}


def run_stream(
    output_root,
    data_root,
    arm,
    stream_public,
    resume,
    preflight_report,
    reuse_existing=False,
):
    output_root, data_root = Path(output_root), Path(data_root)
    stream_root = output_root / arm / stream_public
    protocol_identity_record = protocol_identity(code_hashes(REPO_ROOT))
    protocol_hash = canonical_json_hash(protocol_identity_record)

    if (stream_root / "STREAM_COMPLETE.json").is_file():
        ok, detail = validate_stream_complete(stream_root, arm, stream_public, protocol_hash)
        if ok:
            return {"status": "SKIPPED_COMPLETE", "stream": stream_public, "arm": arm}
        raise RuntimeError(f"Existing stream marker is invalid: {detail}")

    completed = scan_completed_domains(stream_root, protocol_hash) if resume else []
    if not resume and stream_root.exists() and (
        (stream_root / "domains").exists() or (stream_root / "INITIAL_STATE.json").exists()
    ):
        raise RuntimeError(
            f"Refusing to overwrite partial/nonempty stream without -Resume: {stream_root}"
        )

    if reuse_existing and arm == "A0" and stream_public == "places365":
        decision = preflight_report.get("a0_reuse", {})
        if decision.get("eligible"):
            existing_root = Path(decision["existing_root"])
            ok, detail = validate_stream_complete(existing_root, arm, stream_public, protocol_hash)
            if not ok:
                raise RuntimeError(f"A0 reuse gate passed statically but artifact validation failed: {detail}")
            shutil.copytree(existing_root, stream_root)
            return {"status": "REUSED_A0", "stream": stream_public, "arm": arm}
        # Exact compatibility is absent: rerun native A0 instead of mixing protocols.
    elif arm == "A0" and stream_public == "places365" and preflight_report.get("a0_reuse", {}).get("blockers"):
        pass

    arm_install_started = time.perf_counter()
    original_transform, p1_installed = install_target_transform(arm)
    expected_p1 = arm == "P1"
    if p1_installed != expected_p1:
        raise RuntimeError(f"Arm transform installation mismatch for {arm}")
    cfg, cli_args = load_native_config(stream_public, arm, stream_root / "config", data_root, resume)
    # Recheck after config load in case another module reset the factory.
    if (arm == "P1") != (__import__("octta_data")._build_eval_transform is p1_build_eval_transform):
        raise RuntimeError("Target transform arm isolation violated")

    model, build_s = build_native_model(cfg, cli_args)
    contract = validate_runtime_contract(model, cfg, arm)
    checkpoint_sha = preflight_report.get("checkpoint", {}).get("sha256")
    if not checkpoint_sha:
        raise RuntimeError("Preflight did not provide checkpoint SHA256")

    stream_root.mkdir(parents=True, exist_ok=True)
    initial_record = write_initial_state(
        stream_root, arm, stream_public, cfg, contract, checkpoint_sha, preflight_report,
    )
    parity = compare_arm_initial_state(output_root, arm, stream_public, initial_record)
    atomic_json(stream_root / "ARM_PARITY.json", parity)

    start_index = len(completed)
    if start_index:
        state_path = Path(completed[start_index - 1]) / "boundary_state.pt"
        load_boundary_state(
            state_path, model, start_index - 1, protocol_hash,
            checkpoint_sha, initial_record["initial_state_sha256"],
        )
    else:
        # Native reset semantics: domain 0 only; no reset between corruptions.
        from octta_main import reset_model_if_needed
        reset_model_if_needed(model, 0)

    stream_started = time.perf_counter()
    domain_records = []
    for index in range(start_index, len(CORRUPTIONS)):
        require_free_space(stream_root, MIN_DOMAIN_FREE_BYTES)
        corruption = CORRUPTIONS[index]
        row = next(
            row for row in preflight_report["sample_manifest"][stream_public]
            if row["corruption"] == corruption
        )
        expected_paths_hash = row["sample_id_sha256"]
        metrics, arrays = run_official_domain(
            model, cfg, arm, corruption, expected_paths_hash, protocol_hash,
        )
        metrics.update({
            "stream": stream_public,
            "domain_index": index,
            "continual_reset": index == 0,
            "build_s": build_s,
        })
        temporary_state = stream_root / f"_state_after_{index:02d}.pt.tmp-runtime"
        require_free_space(stream_root, MIN_DOMAIN_FREE_BYTES)
        state_payload = save_boundary_state(
            temporary_state, model, index,
            {
                "arm": arm,
                "stream": stream_public,
                "corruption": corruption,
                "protocol_hash": protocol_hash,
                "initial_state_sha256": initial_record["initial_state_sha256"],
                "checkpoint_sha256": checkpoint_sha,
            },
        )
        directory = domain_dir(output_root, arm, stream_public, index, corruption)
        marker = write_domain_artifacts(
            directory, metrics, arrays, state_payload, temporary_state,
            protocol_hash, arm, stream_public, index, corruption,
        )
        temporary_state.unlink(missing_ok=True)
        ok, detail = validate_domain_complete(directory, index, corruption, protocol_hash)
        if not ok:
            raise RuntimeError(f"Post-write domain validation failed: {detail}")
        domain_records.append(metrics)
        atomic_json(stream_root / "PROGRESS.json", {
            "status": "RUNNING",
            "completed_domains": [record["corruption"] for record in domain_records],
            "next_domain_index": index + 1,
            "stream_state_leak": False,
        })

    marker = write_stream_complete(stream_root, arm, stream_public, protocol_hash)
    atomic_json(stream_root / "RUN_MANIFEST.json", {
        "status": "COMPLETE",
        "arm": arm,
        "stream": stream_public,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_hash": protocol_hash,
        "checkpoint_sha256": checkpoint_sha,
        "code_sha256": protocol_identity_record["code_sha256"],
        "domains": len(CORRUPTIONS),
        "initial_state_sha256": initial_record["initial_state_sha256"],
        "arm_parity": parity,
        "stream_runtime_s": time.perf_counter() - stream_started,
        "build_s": build_s,
        "resume_start_index": start_index,
        "a0_reuse": preflight_report.get("a0_reuse"),
        "gpu_inference": True,
    })
    # Restore the native transform builder before the next stream/arm.
    __import__("octta_data")._build_eval_transform = original_transform
    return {"status": "COMPLETE", "stream": stream_public, "arm": arm, "marker": marker}


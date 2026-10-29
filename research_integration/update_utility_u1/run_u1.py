"""Isolated U1 update-admission diagnostic for native DOCO.

This file imports the native implementation but never edits it. U0 calls the
native forward unchanged. U1-U3 replace only the update admission decision in
an instance-local forward wrapper; native routing/KMeans and the native mask
remain the inference branch mask.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import types
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[2]
IMAGENET = ROOT / "imagenet"
PYTHON = ROOT / "reproduction_setup" / ".runtime" / "mamba" / "envs" / "doco" / "python.exe"
sys.path.insert(0, str(IMAGENET))

from conf import cfg, load_cfg_from_args, reset_cfg  # noqa: E402
from method import doco as doco_mod  # noqa: E402
from octta_data import (  # noqa: E402
    _build_eval_transform,
    _resolve_eval_layout,
    _subset_ood_dataset,
    load_eval_with_ood,
    OODImageFolder,
    RecursiveImageFolderOOD,
    seed_worker,
)
from robustbench.data import CustomImageFolder  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402
from octta_methods import build_adaptation_model  # noqa: E402

ARMS = ("U0", "U1", "U2", "U3")
STREAMS = {
    "imagenet_c": {
        "types": ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
                   "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
                   "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"),
        "severity": 5,
    },
    "laion_c": {
        "types": ("mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"),
        "severity": 3,
    },
}
N_CLASSES = 1000
S3_ROOT = Path(r"D:\DOCO_CONTINUAL_ROUTING_AUDIT")
EXPECTED_NATIVE_HASHES = {
    "imagenet/method/doco.py": "a6362c001ec2bafc4e10c12c1ad87d89505e398999b56986a27811d94db3ce54",
    "imagenet/method/vpt.py": "afcb1038df2e5c280d07f1efd05cf508caa374827cc4b71f3df6a567bad36328",
    "imagenet/octta_main.py": "97c659b6732cd7c609d62538662c7a9b66cd2f6a0804c639fd5885b0c10921c2",
    "imagenet/octta_methods.py": "4e00f495d4b7b4972e99b8128e762097a411e4336d486de075203b775dea93f5",
    "imagenet/octta_metrics.py": "7cf22d0199afd3bf7b4a11b6d23c572e9bd27cba11b361dbec07a2e54c144184",
    "imagenet/octta_data.py": "596c07531171152d0b6b9b9d604b81e2cf6c288ff4135d1f7335377673ad8a40",
    "imagenet/cfgs/ood_doco.yaml": "79650746327d7447ac5c482932597b359add65c84b0419eedaa7ee4fa678d1f6",
}


class WithPaths(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        return image, label, index


def dataset_path(dataset, index):
    if isinstance(dataset, Subset):
        return dataset_path(dataset.dataset, dataset.indices[index])
    if isinstance(dataset, ConcatDataset):
        part = int(np.searchsorted(dataset.cumulative_sizes, index, side="right"))
        previous = 0 if part == 0 else int(dataset.cumulative_sizes[part - 1])
        return dataset_path(dataset.datasets[part], index - previous)
    if isinstance(dataset, CustomImageFolder):
        return dataset.samples[index][0]
    if isinstance(dataset, (OODImageFolder, RecursiveImageFolderOOD)):
        return str(dataset.samples[index])
    raise TypeError(type(dataset))


def dataset_label(dataset, index):
    if isinstance(dataset, Subset):
        return dataset_label(dataset.dataset, dataset.indices[index])
    if isinstance(dataset, ConcatDataset):
        part = int(np.searchsorted(dataset.cumulative_sizes, index, side="right"))
        previous = 0 if part == 0 else int(dataset.cumulative_sizes[part - 1])
        return dataset_label(dataset.datasets[part], index - previous)
    if isinstance(dataset, CustomImageFolder):
        return int(dataset.samples[index][1])
    if isinstance(dataset, (OODImageFolder, RecursiveImageFolderOOD)):
        return -1
    raise TypeError(type(dataset))


def build_loader(cfg_obj, benchmark, severity, corruption):
    transforms_test = _build_eval_transform(cfg_obj)
    _, id_root, ood_map, sev_component = _resolve_eval_layout(
        cfg_obj, severity, corruption, forced_id_dataset=benchmark
    )
    id_ds = Subset(CustomImageFolder(str(id_root), transforms_test), np.arange(cfg_obj.CORRUPTION.NUM_EX))
    config = ood_map[cfg_obj.CORRUPTION.OOD_DATASET.lower()]
    ood_root = Path(cfg_obj.DATA_DIR) / config["path_component"] / corruption / sev_component
    if config["sub_path"]:
        ood_root /= config["sub_path"]
    ood_cls = OODImageFolder if config["type"] == "flat" else RecursiveImageFolderOOD
    ood_ds = _subset_ood_dataset(ood_cls(str(ood_root), transforms_test), cfg_obj)
    combined = ConcatDataset([id_ds, ood_ds])
    generator = torch.Generator().manual_seed(int(cfg_obj.RNG_SEED))
    loader = DataLoader(
        WithPaths(combined), batch_size=cfg_obj.TEST.BATCH_SIZE, shuffle=True,
        num_workers=4, drop_last=True, worker_init_fn=seed_worker, generator=generator,
    )
    return loader, combined


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def oracle_known(labels):
    return (labels >= 0) & (labels < N_CLASSES)


def effective_mask(arm, native, labels):
    known = oracle_known(labels).to(native.device)
    if arm == "U0":
        return native
    if arm == "U1":
        return native & known
    if arm == "U2":
        return native | known
    if arm == "U3":
        return known
    raise ValueError(arm)


def norm(tensor):
    return float(torch.linalg.vector_norm(tensor.detach().float()).item())


def install_gradient_trace(model, trace_state):
    original_builder = model._build_prompt_optimizer

    def wrapped_builder():
        optimizer = original_builder()
        original_step = optimizer.step

        def traced_step(*args, **kwargs):
            gradients = [p.grad.detach() for group in optimizer.param_groups for p in group["params"]
                         if p.grad is not None]
            gradient_norm = float(torch.sqrt(sum((g.float() ** 2).sum() for g in gradients)).item()) if gradients else 0.0
            trace_state.setdefault("gradient_norms", []).append(gradient_norm)
            trace_state["pre_step_prompt"] = model.model.prompts.detach().clone()
            return original_step(*args, **kwargs)

        optimizer.step = traced_step
        return optimizer

    model._build_prompt_optimizer = wrapped_builder


def infer_with_prompt(model, images, prompt):
    if images.shape[0] == 0:
        return None
    original_prompt = model.model.prompts
    was_training = model.model.training
    model.model.prompts = torch.nn.Parameter(prompt.detach().clone(), requires_grad=False)
    model.model.eval()
    with torch.no_grad():
        outputs = model.model(images)
    model.model.prompts = original_prompt
    model.model.train(was_training)
    return outputs


def install_update_only(model, arm, batch_state, trace_state, native_passthrough=True):
    if getattr(model, "_u1_forward_installed", False):
        return
    native_forward = model.forward
    original_routing = model._compute_routing_features

    def captured_routing(x):
        raw, max_cos = original_routing(x)
        trace_state["routing_raw"] = raw
        trace_state["max_cos"] = max_cos.detach()
        return raw, max_cos

    model._compute_routing_features = captured_routing
    install_gradient_trace(model, trace_state)

    def forward(x):
        prompt_before = model.model.prompts.detach().clone()
        if arm == "U0" and native_passthrough:
            output = native_forward(x)
            native = output[4]
            labels = batch_state["labels"]
            known = oracle_known(labels)
            gradient_norms = trace_state.get("gradient_norms", [])
            batch_state["trace"] = {
                "native_count": int(native.sum()), "known_count": int(known.sum()),
                "unknown_count": int((~known).sum()), "selected_count": int(native.sum()),
                "native_false_rejected_known": int((known & ~native).sum()),
                "native_false_admitted_unknown": int(((~known) & native).sum()),
                "skipped_update": int(int(native.sum()) <= model.min_samples_for_adapt),
                "prompt_change_norm": norm(model.model.prompts.detach() - prompt_before),
                "gradient_norm": gradient_norms[-1] if gradient_norms else 0.0,
                "gradient_norm_mean": float(np.mean(gradient_norms)) if gradient_norms else 0.0,
                "gradient_steps": len(gradient_norms),
                "loss_raw": float(output[1].detach()), "loss_new": float(output[2].detach()),
                "loss_adapt": float(output[3].detach()), "loss_scale_selected_over_native": 1.0,
            }
            return output

        split = model._split_batch(x)
        native = split["id_mask"]
        labels = batch_state["labels"]
        if labels is None or labels.shape[0] != native.shape[0]:
            raise RuntimeError("label/score batch misalignment")
        update = effective_mask(arm, native, labels)
        raw_all = trace_state.pop("routing_raw")
        native_id = x[native]
        native_ood = x[~native]
        outputs_id = None
        loss_raw = loss_new = loss_adapt = torch.tensor(0.0, device=x.device)
        selected = int(update.sum().item())
        if selected > model.min_samples_for_adapt:
            raw_update_features = raw_all[update]
            loss_raw, batch_mean, batch_std = model._compute_raw_id_alignment_loss(raw_update_features)
            loss_new = loss_raw
            if model._has_adapted_prompt():
                inference_prompt = model._get_saved_prompt_tensor().detach().clone()
                outputs_update, loss_adapt = model._refine_existing_prompt(x[update], raw_update_features)
            else:
                outputs_update, loss_adapt = model._bootstrap_new_prompt(
                    x[update], raw_update_features, batch_mean, batch_std)
                inference_prompt = trace_state["pre_step_prompt"]
            outputs_id = (outputs_update if arm == "U0"
                          else infer_with_prompt(model, native_id, inference_prompt))
        else:
            outputs_id = model._infer_id_without_adaptation(native_id)
        outputs_ood = model._infer_ood(native_ood)
        if outputs_id is None and outputs_ood is None:
            merged = torch.tensor([], device=x.device)
        elif outputs_id is None:
            merged = outputs_ood
        elif outputs_ood is None:
            merged = outputs_id
        else:
            merged = torch.zeros(native.shape[0], outputs_id.shape[1], device=x.device)
            merged[native] = outputs_id
            merged[~native] = outputs_ood
        prompt_after = model.model.prompts.detach()
        gradient_norms = trace_state.get("gradient_norms", [])
        trace_state["prompt_change_norm"] = norm(prompt_after - prompt_before)
        batch_state["trace"] = {
            "native_count": int(native.sum().item()), "known_count": int(oracle_known(labels).sum().item()),
            "unknown_count": int((~oracle_known(labels)).sum().item()), "selected_count": selected,
            "native_false_rejected_known": int((oracle_known(labels) & ~native).sum().item()),
            "native_false_admitted_unknown": int(((~oracle_known(labels)) & native).sum().item()),
            "skipped_update": int(selected <= model.min_samples_for_adapt),
            "prompt_change_norm": trace_state["prompt_change_norm"],
            "gradient_norm": gradient_norms[-1] if gradient_norms else 0.0,
            "gradient_norm_mean": float(np.mean(gradient_norms)) if gradient_norms else 0.0,
            "gradient_steps": len(gradient_norms),
            "loss_raw": float(loss_raw.detach().item()), "loss_new": float(loss_new.detach().item()),
            "loss_adapt": float(loss_adapt.detach().item()),
            "loss_scale_selected_over_native": selected / max(1, int(native.sum().item())),
        }
        return merged, loss_raw, loss_new, loss_adapt, native

    model.forward = forward
    model._u1_forward_installed = True


def metrics(logits, labels):
    known = labels >= 0
    pred = logits.argmax(1)
    acc = float((pred[known] == labels[known]).mean()) if known.any() else 0.0
    energy = torch.logsumexp(torch.from_numpy(logits), dim=1).numpy()
    y = known.astype(np.int8)
    auc = float(roc_auc_score(y, energy)) if len(np.unique(y)) == 2 else 0.0
    h = 2 * acc * auc / (acc + auc) if acc + auc else 0.0
    entropy = -(torch.softmax(torch.from_numpy(logits), 1) * torch.log_softmax(torch.from_numpy(logits), 1)).sum(1).numpy()
    return {"known_acc": acc, "energy_auroc": auc, "H_E": h, "energy_mean": float(energy.mean()), "entropy_mean": float(entropy.mean())}


def run_domain(model, loader, combined, arm, domain, out_dir, max_batches=0):
    model.eval()
    batch_rows, logits_all, labels_all = [], [], []
    batch_state = getattr(model, "_u1_batch_state", {"labels": None, "trace": None})
    trace_state = getattr(model, "_u1_trace_state", {})
    if not getattr(model, "_u1_forward_installed", False):
        install_update_only(model, arm, batch_state, trace_state)
    start = time.time()
    peak_before = torch.cuda.max_memory_allocated()
    for batch, (images, labels, indices) in enumerate(loader):
        if max_batches and batch >= max_batches:
            break
        images = images.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        batch_state["labels"] = labels
        trace_state.clear()
        output = model(images)
        logits = output[0] if isinstance(output, tuple) else output
        native_mask = output[4] if isinstance(output, tuple) and len(output) >= 5 else None
        if native_mask is None:
            raise RuntimeError("native mask was not returned")
        logits_all.append(logits.detach().float().cpu().numpy())
        labels_all.append(labels.detach().cpu().numpy())
        row = dict(batch=batch, domain=domain, arm=arm, native_update_count=int(native_mask.sum().item()))
        row.update(batch_state["trace"] if batch_state["trace"] else {
            "native_count": int(native_mask.sum().item()), "known_count": int(oracle_known(labels).sum().item()),
            "unknown_count": int((~oracle_known(labels)).sum().item()), "selected_count": int(native_mask.sum().item()),
            "native_false_rejected_known": 0, "native_false_admitted_unknown": 0, "skipped_update": 0,
            "prompt_change_norm": 0.0, "gradient_norm": 0.0, "gradient_norm_mean": 0.0,
            "gradient_steps": 0, "loss_raw": 0.0, "loss_new": 0.0,
            "loss_adapt": 0.0, "loss_scale_selected_over_native": 1.0,
        })
        row["n_samples"] = int(labels.shape[0])
        batch_rows.append(row)
    elapsed = time.time() - start
    logits_cat = np.concatenate(logits_all)
    labels_cat = np.concatenate(labels_all)
    result = metrics(logits_cat, labels_cat)
    result.update({"domain": domain, "arm": arm, "n_samples": len(labels_cat), "runtime_s": elapsed,
                   "peak_vram_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
                   "batches": len(batch_rows), "mean_selected_count": float(np.mean([r["selected_count"] for r in batch_rows])),
                   "mean_native_count": float(np.mean([r["native_count"] for r in batch_rows])),
                   "skipped_updates": int(sum(r["skipped_update"] for r in batch_rows))})
    write_csv(out_dir / "batch_trace.csv", batch_rows)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def configure_args(cfg_path, data_dir, benchmark, corruption_types, severity, save_dir,
                   max_samples=None):
    cfg.defrost()
    reset_cfg()
    cfg.defrost()
    opts = ["CORRUPTION.TYPE", repr(list(corruption_types)), "CORRUPTION.SEVERITY", repr([severity]),
            "CORRUPTION.ID_BENCHMARK", benchmark, "RNG_SEED", "1", "SAVE_DIR", str(save_dir)]
    if max_samples:
        opts += ["CORRUPTION.NUM_EX", str(max_samples), "CORRUPTION.NUM_OOD_SAMPLES", str(max_samples)]
    sys.argv = ["run_u1", "--cfg", str(cfg_path), "--data_dir", str(data_dir)] + opts
    cli_args = load_cfg_from_args("U1 native update-only diagnostic")
    return cfg, cli_args


def build_model(cfg_obj, cli_args):
    base = load_model(cfg_obj.MODEL.ARCH, cfg_obj.CKPT_DIR, cfg_obj.CORRUPTION.DATASET, ThreatModel.corruptions).cuda()
    return build_adaptation_model(cfg_obj, cli_args, base)


def s3_cache_path(s3_root, benchmark, corruption, severity):
    return s3_root / "cache" / f"{benchmark}_{corruption}_places365_sev{severity}_cache.npz"


def loader_order(loader):
    # DataLoader consumes one generator draw for its worker base seed before the
    # RandomSampler creates the permutation (torch DataLoader.__iter__).
    torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
    return np.fromiter((int(i) for batch in loader.batch_sampler for i in batch), dtype=np.int64)


def validate_native_order(cfg_obj, benchmark, corruption, severity, s3_root):
    native_loader = load_eval_with_ood(cfg_obj, severity, corruption)
    native_indices = loader_order(native_loader)
    paths = np.asarray([dataset_path(native_loader.dataset, int(i)) for i in native_indices])
    labels = np.asarray([dataset_label(native_loader.dataset, int(i)) for i in native_indices], dtype=np.int64)
    pilot_loader, pilot_dataset = build_loader(cfg_obj, benchmark, severity, corruption)
    pilot_indices = loader_order(pilot_loader)
    pilot_paths = np.asarray([dataset_path(pilot_dataset, int(i)) for i in pilot_indices])
    pilot_labels = np.asarray([dataset_label(pilot_dataset, int(i)) for i in pilot_indices], dtype=np.int64)
    cache_path = s3_cache_path(s3_root, benchmark, corruption, severity)
    if not cache_path.is_file():
        return {"passed": False, "cache": str(cache_path), "reason": "S3 cache missing"}
    with np.load(cache_path, allow_pickle=False) as cached:
        cached_paths = cached["paths"]
        cached_labels = cached["labels"]
        path_equal = bool(np.array_equal(paths, cached_paths))
        label_equal = bool(np.array_equal(labels, cached_labels))
        pilot_path_equal = bool(np.array_equal(pilot_paths, cached_paths))
        pilot_label_equal = bool(np.array_equal(pilot_labels, cached_labels))
    return {
        "passed": path_equal and label_equal and pilot_path_equal and pilot_label_equal,
        "cache": str(cache_path),
        "samples": int(native_indices.size),
        "paths_exact": path_equal,
        "labels_exact": label_equal,
        "pilot_paths_exact": pilot_path_equal,
        "pilot_labels_exact": pilot_label_equal,
        "first_path": str(paths[0]) if paths.size else None,
        "last_path": str(paths[-1]) if paths.size else None,
    }


def preflight(args):
    required = [ROOT / path for path in EXPECTED_NATIVE_HASHES]
    paths = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in required}
    hash_checks = {path: paths[path] == expected for path, expected in EXPECTED_NATIVE_HASHES.items()}
    configured_cfg = sha256_file(args.cfg) if args.cfg.is_file() else None
    config_exact = args.cfg.resolve() == (IMAGENET / "cfgs" / "ood_doco.yaml").resolve()
    config_hash_exact = configured_cfg == EXPECTED_NATIVE_HASHES["imagenet/cfgs/ood_doco.yaml"]
    data = {"root": str(args.data_dir), "root_exists": Path(args.data_dir).is_dir()}
    ordering = {}
    for benchmark, info in STREAMS.items():
        data[benchmark] = {"domain_count": len(info["types"]), "domains": {}}
        ordering[benchmark] = {}
        cfg_obj, _ = configure_args(
            args.cfg, args.data_dir, benchmark, info["types"], info["severity"],
            args.out_dir / "logs" / "preflight" / benchmark)
        for corruption in info["types"]:
            if benchmark == "imagenet_c":
                root = Path(args.data_dir) / "ImageNet-C" / corruption / str(info["severity"])
                ood = (Path(args.data_dir) / "PLACES365-C" / corruption
                       / str(info["severity"]) / "val_256")
            else:
                root = Path(args.data_dir) / "ImageNet-LAION-5K" / corruption / f"intensity_level_{info['severity']}"
                ood = Path(args.data_dir) / "Places365-L-6k" / corruption / f"intensity_level_{info['severity']}"
            data[benchmark]["domains"][corruption] = {"id_root": str(root), "id_exists": root.is_dir(), "ood_root": str(ood), "ood_exists": ood.is_dir()}
            if root.is_dir() and ood.is_dir():
                ordering[benchmark][corruption] = validate_native_order(
                    cfg_obj, benchmark, corruption, info["severity"], args.s3_root)
            else:
                ordering[benchmark][corruption] = {
                    "passed": False, "reason": "data root missing"}
    data_passed = data["root_exists"] and all(
        d["id_exists"] and d["ood_exists"]
        for b in data.values() if isinstance(b, dict) and "domains" in b
        for d in b["domains"].values())
    ordering_passed = all(x["passed"] for stream in ordering.values() for x in stream.values())
    passed = data_passed and ordering_passed and all(hash_checks.values()) and config_exact and config_hash_exact
    result = {"passed": bool(passed), "native_hashes": paths, "native_hash_checks": hash_checks,
              "configured_cfg": str(args.cfg), "configured_cfg_hash": configured_cfg,
              "configured_cfg_exact": config_exact and config_hash_exact,
              "data": data, "native_loader_vs_s3": ordering, "s3_root": str(args.s3_root),
              "cuda": torch.cuda.is_available(), "torch": torch.__version__}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "preflight.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def output_arrays(output):
    return [x.detach().float().cpu().numpy() for x in output[:4]] + [
        output[4].detach().cpu().numpy()]


def model_state_arrays(model):
    adapted = model.adapted_prompt_stats
    return {
        "prompt": model.model.prompts.detach().float().cpu().numpy(),
        "adapted_mean": adapted[0].numpy() if adapted else np.array([]),
        "adapted_std": adapted[1].numpy() if adapted else np.array([]),
        "adapted_prompt": adapted[2].numpy() if adapted else np.array([]),
        "pool": np.asarray(model.ood_scores_pool),
    }


def smoke(args):
    if not torch.cuda.is_available():
        return {"passed": False, "reason": "CUDA unavailable"}
    benchmark, corruption, arm = "imagenet_c", "gaussian_noise", "U0"
    cfg_obj, cli_args = configure_args(
        args.cfg, args.data_dir, benchmark, [corruption], 5,
        args.out_dir / "logs" / "smoke_native")
    model = build_model(cfg_obj, cli_args)
    model.reset()
    loader, combined = build_loader(cfg_obj, benchmark, 5, corruption)
    images, labels, indices = next(iter(loader))
    paths = np.asarray([dataset_path(combined, int(i)) for i in indices.numpy()])
    native_trace = {}
    original_routing = model._compute_routing_features

    def capture_native_routing(x):
        raw, max_cos = original_routing(x)
        native_trace["max_cos"] = max_cos.detach().float().cpu().numpy()
        return raw, max_cos

    model._compute_routing_features = capture_native_routing
    with torch.no_grad():
        native_output = model(images.cuda())
    native_arrays = output_arrays(native_output)
    native_state = model_state_arrays(model)
    s3_path = s3_cache_path(args.s3_root, benchmark, corruption, 5)
    with np.load(s3_path, allow_pickle=False) as s3:
        s3_checks = {
            "paths_exact": bool(np.array_equal(paths, s3["paths"][:64])),
            "labels_exact": bool(np.array_equal(labels.numpy(), s3["labels"][:64])),
            "mask_exact": bool(np.array_equal(native_arrays[4], s3["id_mask"][:64].astype(bool))),
            "scores_exact": bool(np.array_equal(native_trace["max_cos"], s3["max_cos"][:64])),
            "logits_exact": bool(np.array_equal(native_arrays[0], s3["logits"][:64])),
            "loss_raw_exact": bool(np.array_equal(native_arrays[1], np.asarray(s3["losses_raw"][0], dtype=np.float32))),
            "loss_new_exact": bool(np.array_equal(native_arrays[2], np.asarray(s3["losses_new"][0], dtype=np.float32))),
            "loss_adapt_exact": bool(np.array_equal(native_arrays[3], np.asarray(s3["losses_adapt"][0], dtype=np.float32))),
        }
    del model, loader
    torch.cuda.empty_cache()

    cfg_obj, cli_args = configure_args(
        args.cfg, args.data_dir, benchmark, [corruption], 5,
        args.out_dir / "logs" / "smoke_patched")
    patched = build_model(cfg_obj, cli_args)
    patched.reset()
    batch_state = {"labels": labels.cuda(), "trace": None}
    trace_state = {}
    install_update_only(patched, arm, batch_state, trace_state, native_passthrough=False)
    trace_state.clear()
    with torch.no_grad():
        patched_output = patched(images.cuda())
    patched_arrays = output_arrays(patched_output)
    patched_state = model_state_arrays(patched)
    patch_checks = {
        f"output_{i}_exact": bool(np.array_equal(a, b))
        for i, (a, b) in enumerate(zip(native_arrays, patched_arrays))
    }
    patch_checks.update({
        f"state_{key}_exact": bool(np.array_equal(native_state[key], patched_state[key]))
        for key in native_state
    })
    patch_checks["gradient_trace_present"] = bool(
        batch_state["trace"] and batch_state["trace"]["gradient_steps"] == 50
        and batch_state["trace"]["gradient_norm"] > 0)
    result = {
        "passed": all(s3_checks.values()) and all(patch_checks.values()),
        "benchmark": benchmark, "corruption": corruption, "arm": arm,
        "n_samples": 64, "s3_cache": str(s3_path),
        "native_vs_s3": s3_checks, "patched_u0_vs_native": patch_checks,
        "gradient_trace": batch_state["trace"],
    }
    out = args.out_dir / "smoke" / arm / corruption
    out.mkdir(parents=True, exist_ok=True)
    (out / "parity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out_dir / "smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def next_attempt(root):
    root.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (root / f"a{attempt}").exists():
        attempt += 1
    path = root / f"a{attempt}"
    path.mkdir()
    return path


def run_signature(args):
    inputs = {
        "runner": sha256_file(Path(__file__)),
        "cfg": sha256_file(args.cfg),
        "preflight": sha256_file(args.out_dir / "preflight.json"),
        "smoke": sha256_file(args.out_dir / "smoke.json"),
        "native": EXPECTED_NATIVE_HASHES,
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def completed_arm(marker_path, signature, expected_domains):
    if not marker_path.is_file():
        return False
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("status") != "complete" or marker.get("run_signature") != signature:
        return False
    rows = marker.get("domains", [])
    if [row.get("domain") for row in rows] != list(expected_domains):
        return False
    attempt = Path(marker.get("attempt", ""))
    return all((attempt / domain / "metrics.json").is_file()
               and (attempt / domain / "batch_trace.csv").is_file()
               for domain in expected_domains)


def run_arm(args):
    pre = json.loads((args.out_dir / "preflight.json").read_text(encoding="utf-8"))
    smoke_result = json.loads((args.out_dir / "smoke.json").read_text(encoding="utf-8"))
    if not pre["passed"] or not smoke_result["passed"]:
        raise RuntimeError("arm blocked: preflight or smoke failed")
    info = STREAMS[args.benchmark]
    arm_root = args.out_dir / "pilot" / args.benchmark / args.arm
    complete = arm_root / "complete.json"
    signature = run_signature(args)
    if completed_arm(complete, signature, info["types"]):
        return json.loads(complete.read_text(encoding="utf-8"))["domains"]
    if complete.exists():
        raise RuntimeError(f"stale or invalid completion marker preserved: {complete}")
    attempt = next_attempt(arm_root / "attempts")
    (attempt / "status.json").write_text(json.dumps({
        "status": "running", "started_at": datetime.now().isoformat(),
        "benchmark": args.benchmark, "arm": args.arm, "run_signature": signature,
    }, indent=2), encoding="utf-8")
    cfg_obj, cli_args = configure_args(
        args.cfg, args.data_dir, args.benchmark, info["types"], info["severity"],
        attempt / "logs")
    model = build_model(cfg_obj, cli_args)
    model.reset()
    model._u1_batch_state = {"labels": None, "trace": None}
    model._u1_trace_state = {}
    install_update_only(model, args.arm, model._u1_batch_state, model._u1_trace_state)
    rows = []
    for corruption in info["types"]:
        loader, combined = build_loader(
            cfg_obj, args.benchmark, info["severity"], corruption)
        rows.append(run_domain(
            model, loader, combined, args.arm, corruption, attempt / corruption))
    if [row["domain"] for row in rows] != list(info["types"]):
        raise RuntimeError("completed domain order mismatch")
    write_csv(attempt / "domain_metrics.csv", rows)
    status = {
        "status": "complete", "completed_at": datetime.now().isoformat(),
        "benchmark": args.benchmark, "arm": args.arm,
        "attempt": str(attempt.resolve()), "run_signature": signature, "domains": rows,
    }
    (attempt / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    complete.parent.mkdir(parents=True, exist_ok=True)
    complete.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return rows


def pilot(args):
    pre = json.loads((args.out_dir / "preflight.json").read_text(encoding="utf-8"))
    smoke_result = json.loads((args.out_dir / "smoke.json").read_text(encoding="utf-8"))
    if not pre["passed"] or not smoke_result["passed"]:
        raise RuntimeError("pilot blocked: preflight or smoke failed")
    signature = run_signature(args)
    for benchmark in STREAMS:
        for arm in ARMS:
            complete = args.out_dir / "pilot" / benchmark / arm / "complete.json"
            if completed_arm(complete, signature, STREAMS[benchmark]["types"]):
                continue
            command = [str(PYTHON), "-B", "-m", "research_integration.update_utility_u1.run_u1",
                       "--phase", "arm", "--benchmark", benchmark, "--arm", arm,
                       "--data-dir", str(args.data_dir), "--cfg", str(args.cfg),
                       "--out-dir", str(args.out_dir), "--s3-root", str(args.s3_root)]
            completed = subprocess.run(command, cwd=str(ROOT), check=False)
            if completed.returncode != 0:
                raise RuntimeError(f"pilot stopped: {benchmark}/{arm} exited {completed.returncode}")
    rows = []
    for benchmark in STREAMS:
        for arm in ARMS:
            complete = args.out_dir / "pilot" / benchmark / arm / "complete.json"
            if not completed_arm(complete, signature, STREAMS[benchmark]["types"]):
                raise RuntimeError(f"pilot completion mismatch: {benchmark}/{arm}")
            marker = json.loads(complete.read_text(encoding="utf-8"))
            rows.extend(marker["domains"])
    write_csv(args.out_dir / "domain_metrics.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("preflight", "smoke", "pilot", "arm"), required=True)
    parser.add_argument("--data-dir", default=r"D:\datasets\DOCO")
    parser.add_argument("--cfg", default=str(IMAGENET / "cfgs" / "ood_doco.yaml"))
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "results" / "u1_003"))
    parser.add_argument("--s3-root", default=str(S3_ROOT))
    parser.add_argument("--benchmark", choices=tuple(STREAMS))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    args.data_dir, args.cfg = Path(args.data_dir).resolve(), Path(args.cfg).resolve()
    args.out_dir, args.s3_root = Path(args.out_dir).resolve(), Path(args.s3_root).resolve()
    os.chdir(IMAGENET)
    if args.phase == "preflight":
        print(json.dumps(preflight(args), indent=2))
    elif args.phase == "smoke":
        print(json.dumps(smoke(args), indent=2))
    elif args.phase == "arm":
        if args.benchmark is None or args.arm is None:
            parser.error("--phase arm requires --benchmark and --arm")
        print(json.dumps({"domains": len(run_arm(args))}, indent=2))
    else:
        print(json.dumps({"domains": len(pilot(args))}, indent=2))


if __name__ == "__main__":
    main()

"""Gate C: external, passive instrumentation wrapper for DOCO.

Runs one (corruption, severity) cell through the *unmodified* DOCO code path
(octta_data loader, doco.DOCO forward) while capturing, without altering any
computation:

  - raw CLS features (routing-time, full batch)
  - compensated CLS features (routing-time prompted forward, full batch)
  - routing max-cosine score (DOCO's internal OOD signal pre-scaling)
  - merged logits, prediction, id_mask, losses
  - sample paths (IDs), labels, corruption identity, adaptation step

Usage (example):
  python run_doco_instrumented.py --cfg <ood_doco.yaml> --data_dir D:\\datasets\\DOCO \
      CORRUPTION.TYPE "['gaussian_noise']" CORRUPTION.NUM_EX 5000 \
      CORRUPTION.NUM_OOD_SAMPLES 5000 RNG_SEED 1 \
      SAVE_DIR <research_integration/logs/xxx> \
      --cache_out <research_integration/cache/xxx.npz> \
      --meta_out <research_integration/cache/xxx_meta.jsonl>

Equivalence with the original harness is established by check_equivalence.py.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

REPO = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
sys.path.insert(0, str(REPO))

from conf import cfg, load_cfg_from_args  # noqa: E402
from octta_data import (  # noqa: E402
    OODImageFolder,
    RecursiveImageFolderOOD,
    _build_eval_transform,
    _resolve_eval_layout,
    _subset_ood_dataset,
    seed_worker,
)
from robustbench.data import CustomImageFolder  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402
from octta_methods import build_adaptation_model  # noqa: E402


def get_sample_path(dataset, index):
    """Resolve a global concat-index to its file path."""
    if isinstance(dataset, Subset):
        inner = dataset.dataset
        return get_sample_path(inner, dataset.indices[index])
    if isinstance(dataset, ConcatDataset):
        ds_idx = int(np.searchsorted(dataset.cumulative_sizes, index, side="right"))
        prev = 0 if ds_idx == 0 else int(dataset.cumulative_sizes[ds_idx - 1])
        return get_sample_path(dataset.datasets[ds_idx], index - prev)
    if isinstance(dataset, CustomImageFolder):
        return dataset.samples[index][0]
    if isinstance(dataset, (OODImageFolder, RecursiveImageFolderOOD)):
        return str(dataset.samples[index])
    raise TypeError(f"Unsupported dataset type: {type(dataset)}")


class _WithPaths(Dataset):
    """Module-level so Windows spawn workers can pickle it."""
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        img, label = self.base[index]
        return img, label, index


def build_instrumented_loader(cfg_obj, severity, corruption_type):
    """Replicates octta_data._load_with_ood ordering but returns paths too."""
    transforms_test = _build_eval_transform(cfg_obj)
    _, id_path, ood_cfg_map, sev_component = _resolve_eval_layout(
        cfg_obj, severity, corruption_type
    )
    id_dataset = CustomImageFolder(str(id_path), transforms_test)
    id_dataset = Subset(id_dataset, np.arange(cfg_obj.CORRUPTION.NUM_EX))

    ood_name = cfg_obj.CORRUPTION.OOD_DATASET.lower()
    config = ood_cfg_map[ood_name]
    from pathlib import Path as _P
    ood_path = (
        _P(cfg_obj.DATA_DIR) / config["path_component"] / corruption_type / sev_component
    )
    if config["sub_path"]:
        ood_path = ood_path / config["sub_path"]
    if config["type"] == "flat":
        ood_ds = OODImageFolder(str(ood_path), transforms_test)
    else:
        ood_ds = RecursiveImageFolderOOD(str(ood_path), transforms_test)
    ood_ds = _subset_ood_dataset(ood_ds, cfg_obj)

    combined = ConcatDataset([id_dataset, ood_ds])

    g = torch.Generator()
    g.manual_seed(cfg_obj.RNG_SEED)
    loader = DataLoader(
        _WithPaths(combined),
        batch_size=cfg_obj.TEST.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Windows multiprocessing pickling issue
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    return loader, combined


def install_capture(doco_model):
    """Passive capture hooks on the DOCO instance. No behavior change."""
    capture = {
        "raw_cls": [],        # per batch: np (B,768)
        "comp_cls": [],       # per batch: np (B,768) or None
        "max_cos": [],        # per batch: np (B,)
    }
    prompt_vit = doco_model.model

    orig_forward_features = prompt_vit.forward_features
    last_forward = {"x_ptr": None, "cls": None}

    def wrapped_forward_features(x):
        out = orig_forward_features(x)
        last_forward["x_ptr"] = x.data_ptr()
        last_forward["cls"] = out[:, 0].detach()
        return out

    prompt_vit.forward_features = wrapped_forward_features

    orig_routing = doco_model._compute_routing_features

    def wrapped_routing(x):
        last_forward["x_ptr"] = None
        last_forward["cls"] = None
        raw_cls, max_cos = orig_routing(x)
        capture["raw_cls"].append(raw_cls.detach().float().cpu().numpy())
        capture["max_cos"].append(max_cos.detach().float().cpu().numpy())
        if last_forward["x_ptr"] == x.data_ptr() and last_forward["cls"] is not None:
            comp = last_forward["cls"]
            if comp.shape[0] == x.shape[0]:
                capture["comp_cls"].append(comp.float().cpu().numpy())
            else:
                capture["comp_cls"].append(None)
        else:
            # no adapted prompt yet -> routing uses raw features (doco.py:79-84)
            capture["comp_cls"].append(None)
        return raw_cls, max_cos

    doco_model._compute_routing_features = wrapped_routing
    return capture


def state_fingerprint(doco_model):
    """Deterministic fingerprint of persistent DOCO state."""
    parts = {}
    if doco_model.adapted_prompt_stats is not None:
        m, s, p = doco_model.adapted_prompt_stats
        parts["prompt_mean"] = float(m.sum())
        parts["prompt_std"] = float(s.sum())
        parts["prompt_tensor_sum"] = float(p.sum())
        parts["prompt_tensor_l2"] = float((p.float() ** 2).sum())
    else:
        parts["adapted_prompt_stats"] = None
    parts["ood_pool_len"] = len(doco_model.ood_scores_pool)
    parts["prompts_l2"] = float((doco_model.model.prompts.detach().float() ** 2).sum())
    parts["prompts_sum"] = float(doco_model.model.prompts.detach().float().sum())
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--cache_out", default=None)
    parser.add_argument("--meta_out", default=None)
    parser.add_argument("--state_out", default=None)
    parser.add_argument("--prompts_out", default=None)
    parser.add_argument("--capture_features", action="store_true")
    parser.add_argument("--logits_out", default=None)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    sys.argv = [
        "run_doco_instrumented",
        "--cfg", args.cfg,
        "--data_dir", args.data_dir,
    ] + (args.opts or [])
    cli_args = load_cfg_from_args("instrumented doco cell")

    t0 = time.time()
    base_model = load_model(
        cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions
    ).cuda()
    model = build_adaptation_model(cfg, cli_args, base_model)
    build_t = time.time() - t0
    print(f"[instrumented] model built in {build_t:.1f}s", flush=True)

    capture = install_capture(model) if args.capture_features else None

    severity = cfg.CORRUPTION.SEVERITY[0]
    corruption = cfg.CORRUPTION.TYPE[0]
    loader, combined = build_instrumented_loader(cfg, severity, corruption)

    device = torch.device("cuda")
    model.eval()

    logits_all, labels_all, preds_all, idmask_all = [], [], [], []
    losses_raw, losses_new, losses_adapt = [], [], []
    paths_all = []
    step_ids = []

    t0 = time.time()
    step = 0
    with torch.no_grad():
        for imgs, labels, indices in loader:
            imgs = imgs.to(device)
            raw_out = model(imgs)
            if isinstance(raw_out, tuple):
                logits = raw_out[0]
                l_raw, l_new, l_adapt, id_mask = raw_out[1], raw_out[2], raw_out[3], raw_out[4]
            else:
                logits = raw_out
                l_raw = l_new = l_adapt = torch.tensor(0.0)
                id_mask = None
            logits_all.append(logits.detach().float().cpu().numpy())
            labels_all.append(labels.numpy())
            preds_all.append(logits.argmax(1).detach().cpu().numpy())
            if id_mask is not None:
                idmask_all.append(id_mask.detach().cpu().numpy().astype(np.int8))
            losses_raw.append(float(l_raw))
            losses_new.append(float(l_new))
            losses_adapt.append(float(l_adapt))
            idx_np = indices.numpy()
            paths_all.extend(get_sample_path(combined, int(i)) for i in idx_np)
            step_ids.extend([step] * len(idx_np))
            step += 1
    run_t = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"[instrumented] stream done in {run_t:.1f}s, peak GPU {peak:.0f} MiB, "
          f"batches={step}", flush=True)

    state = state_fingerprint(model)

    if args.logits_out:
        np.save(args.logits_out, np.concatenate(logits_all))
    if args.meta_out:
        labels_cat = np.concatenate(labels_all)
        preds_cat = np.concatenate(preds_all)
        idm_cat = np.concatenate(idmask_all) if idmask_all else None
        with open(args.meta_out, "w", encoding="utf-8") as f:
            for i in range(len(paths_all)):
                rec = {
                    "path": paths_all[i],
                    "label": int(labels_cat[i]),
                    "pred": int(preds_cat[i]),
                    "id_mask": int(idm_cat[i]) if idm_cat is not None else None,
                    "corruption": corruption,
                    "severity": int(severity),
                    "adaptation_step": int(step_ids[i]),
                }
                f.write(json.dumps(rec) + "\n")
    if args.cache_out and capture is not None:
        raw_arr = np.concatenate(capture["raw_cls"], axis=0)
        comp_parts, b0 = [], 0
        for i, c in enumerate(capture["comp_cls"]):
            bsz = capture["raw_cls"][i].shape[0]
            if c is None:
                # operational definition: before the first adapted prompt,
                # DOCO routes with raw features (doco.py:79-84) -> comp == raw
                comp_parts.append(capture["raw_cls"][i])
            else:
                comp_parts.append(c)
            b0 += bsz
        comp_arr = np.concatenate(comp_parts, axis=0)
        np.savez_compressed(
            args.cache_out,
            raw_cls=raw_arr,
            comp_cls=comp_arr,
            max_cos=np.concatenate(capture["max_cos"]),
            logits=np.concatenate(logits_all),
            labels=np.concatenate(labels_all),
            preds=np.concatenate(preds_all),
            id_mask=np.concatenate(idmask_all) if idmask_all else np.array([]),
            losses_raw=np.asarray(losses_raw),
            losses_new=np.asarray(losses_new),
            losses_adapt=np.asarray(losses_adapt),
            paths=np.asarray(paths_all),
        )
    if args.prompts_out:
        np.save(args.prompts_out, model.model.prompts.detach().float().cpu().numpy())
    if args.state_out:
        Path(args.state_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.state_out).write_text(
            json.dumps({
                "state": state,
                "build_s": build_t,
                "run_s": run_t,
                "peak_mib": peak,
                "batches": step,
                "corruption": corruption,
                "severity": int(severity),
                "num_ex": int(cfg.CORRUPTION.NUM_EX),
                "num_ood": int(cfg.CORRUPTION.NUM_OOD_SAMPLES),
                "seed": int(cfg.RNG_SEED),
            }, indent=2),
            encoding="utf-8",
        )
    print("[instrumented] done", flush=True)


if __name__ == "__main__":
    main()

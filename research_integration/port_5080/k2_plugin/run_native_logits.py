"""PART 10 (A10) native OCTTA runner with a read-only logit dump (RTX 5080). Contract as PART 6's wrapper.

The evaluation loop is imagenet/octta_main.py:evaluate, line for line (same load_model, build_adaptation_model, reset rule,
load_eval_with_ood, get_metrics, add_hscore_fields, meter, logging). The only differences:
  1. octta_metrics.unpack_model_output is wrapped: it calls the native function and keeps a CPU fp32 copy of the returned
     output tensor and native score (pure read; the returned objects are the native ones).
  2. the test loader is wrapped by a pass-through iterable that keeps a CPU copy of each label batch.
  3. per domain an npz (logits fp32, native score, labels, sample order) and the native metrics dict are written, and the
     sha256 of every Linear(768 -> 1000) head of the adaptation model is recorded at stream start and stream end (G-head).
Sample order: the native loader (octta_data.py:313-325) shuffles with a fresh torch.Generator seeded with RNG_SEED per
domain; the permutation is rebuilt here with an independent generator (no RNG consumed) and accepted only if the recorded
label sequence equals labels[perm] exactly (else the domain is flagged; sample ids are then not claimed).
Nothing in imagenet/ is edited. Run from imagenet/ exactly like octta_main.py:
  cd imagenet && K2P_OUT=<dir> python -B ../research_integration/port_5080/k2_plugin/run_native_logits.py --cfg cfgs/ood_ostta.yaml \
      --data_dir <data> RNG_SEED 1 CORRUPTION.ID_BENCHMARK imagenet_c CORRUPTION.OOD_DATASET places365 ... SAVE_DIR <dir>
"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, os.getcwd())  # imagenet/
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from conf import cfg, load_cfg_from_args  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402

import octta_metrics  # noqa: E402
from octta_data import load_eval_with_ood  # noqa: E402
from octta_metrics import (add_hscore_fields, get_metrics, init_metric_meter, log_final_summary,  # noqa: E402
                           log_step_metrics, update_metric_meter)
from octta_methods import build_adaptation_model  # noqa: E402
from octta_main import reset_model_if_needed  # noqa: E402

logger = logging.getLogger(__name__)
OUT = Path(os.environ["K2P_OUT"])
REC = {"out": [], "score": [], "labels": []}
_native_unpack = octta_metrics.unpack_model_output


def _unpack(raw_output):
    output, score = _native_unpack(raw_output)
    REC["out"].append(output.detach().float().cpu().numpy())
    REC["score"].append(score.detach().float().cpu().numpy())
    return output, score


octta_metrics.unpack_model_output = _unpack


class LabelTap:
    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for imgs, labels in self.loader:
            REC["labels"].append(labels.detach().cpu().numpy().copy())
            yield imgs, labels


def head_hashes(model):
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and m.in_features == 768 and m.out_features == 1000:
            h = hashlib.sha256(m.weight.detach().float().cpu().numpy().tobytes())
            h.update(m.bias.detach().float().cpu().numpy().tobytes() if m.bias is not None else b"")
            out[name] = h.hexdigest()
    return out


def sample_path(ds, i):
    """Path of global index i in ConcatDataset([Subset(ID), Subset(OOD)])."""
    from torch.utils.data import ConcatDataset, Subset
    while True:
        if isinstance(ds, ConcatDataset):
            j = int(np.searchsorted(ds.cumulative_sizes, i, side="right"))
            i = i - (ds.cumulative_sizes[j - 1] if j > 0 else 0)
            ds = ds.datasets[j]
        elif isinstance(ds, Subset):
            i = int(ds.indices[i]); ds = ds.dataset
        else:
            s = ds.samples[i]
            return str(s[0] if isinstance(s, (tuple, list)) else s)


def dataset_labels(ds):
    from torch.utils.data import ConcatDataset, Subset
    if isinstance(ds, ConcatDataset):
        return np.concatenate([dataset_labels(d) for d in ds.datasets])
    if isinstance(ds, Subset):
        return dataset_labels(ds.dataset)[np.asarray(ds.indices)]
    if hasattr(ds, "targets") and len(getattr(ds, "targets")) == len(ds):
        return np.asarray(ds.targets)
    return np.full(len(ds), -1)


def order_of(ds, n_used):
    """Native order (RandomSampler with the loader generator seeded RNG_SEED); verified by the caller."""
    cands = {}
    g = torch.Generator(); g.manual_seed(cfg.RNG_SEED)
    cands["randperm"] = torch.randperm(len(ds), generator=g).numpy()
    g = torch.Generator(); g.manual_seed(cfg.RNG_SEED)
    torch.empty((), dtype=torch.int64).random_(generator=g)
    cands["seed_draw_then_randperm"] = torch.randperm(len(ds), generator=g).numpy()
    return {k: v[:n_used] for k, v in cands.items()}


def evaluate(description):
    args = load_cfg_from_args(description)
    base_model = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions).cuda()
    model = build_adaptation_model(cfg, args, base_model)
    meter = init_metric_meter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id_dataset_name = getattr(cfg.CORRUPTION, "ID_BENCHMARK", "imagenet_c")
    logger.info("Evaluation ID dataset variant: %s", id_dataset_name)
    OUT.mkdir(parents=True, exist_ok=True)
    stream = {"method": cfg.MODEL.ADAPTATION, "ood": cfg.CORRUPTION.OOD_DATASET, "benchmark": id_dataset_name,
              "seed": int(cfg.RNG_SEED), "head_start": head_hashes(model), "domains": []}
    for severity in tqdm(cfg.CORRUPTION.SEVERITY, desc="Overall Severity Progress"):
        for i_x, corruption_type in enumerate(cfg.CORRUPTION.TYPE):
            logger.info("--> Starting evaluation for %s with severity %s", corruption_type, severity)
            reset_model_if_needed(model, i_x)
            test_loader = load_eval_with_ood(cfg, severity, corruption_type)
            desc_text = f"Metrics ({corruption_type} sev {severity})"
            for k in REC:
                REC[k].clear()
            metrics = get_metrics(model, LabelTap(test_loader), device=device, desc_text=desc_text, cfg=cfg)
            metrics = add_hscore_fields(metrics)
            update_metric_meter(meter, metrics)
            log_step_metrics(logger, corruption_type, severity, metrics)
            # --- read-only dump ---
            L = np.concatenate(REC["out"]); S = np.concatenate(REC["score"]); y = np.concatenate(REC["labels"])
            ds = test_loader.dataset
            lab = dataset_labels(ds)
            order, how = None, None
            for name, cand in order_of(ds, len(y)).items():
                if np.array_equal(lab[cand], y):
                    order, how = cand, name
                    break
            paths = [sample_path(ds, int(i)) for i in order] if order is not None else []
            sid = hashlib.sha256("\n".join(paths).encode()).hexdigest() if paths else None
            key = f"{i_x:02d}_{corruption_type}"
            np.savez(OUT / f"{key}.npz", logits=L.astype(np.float32), score_native=S.astype(np.float32), labels=y,
                     order=(order.astype(np.int32) if order is not None else np.zeros(0, np.int32)))
            rec = {"domain": key, "severity": severity, "n": int(len(y)), "finite": bool(np.isfinite(L).all() and np.isfinite(S).all()),
                   "order_verified": order is not None, "order_rule": how, "sample_id_sha256": sid,
                   "first_path": paths[0] if paths else None,
                   "metrics": {k: float(v) for k, v in metrics.items()}}
            (OUT / f"{key}.json").write_text(json.dumps(rec, indent=1))
            stream["domains"].append({k: rec[k] for k in ("domain", "n", "finite", "order_verified", "sample_id_sha256")})
    log_final_summary(logger, meter)
    stream["head_end"] = head_hashes(model)
    stream["head_unchanged"] = stream["head_start"] == stream["head_end"]
    stream["complete"] = True
    (OUT / "STREAM.json").write_text(json.dumps(stream, indent=1))


if __name__ == "__main__":
    evaluate(">>>>> OCTTA >>>>>> Corruption evaluation (ImageNet-C / LAION-C).")

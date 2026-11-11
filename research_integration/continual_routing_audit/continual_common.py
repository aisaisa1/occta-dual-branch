"""Shared utilities for the native continual DOCO routing audit.

Passive capture only: hooks wrap methods to observe outputs/state; they never
alter arguments, return values, RNG draws, or model parameters.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parents[0] / "code"))  # research_integration/code
sys.path.insert(0, str(_HERE.parents[1] / "imagenet"))  # DOCO/imagenet

from conf import cfg, load_cfg_from_args, reset_cfg  # noqa: E402
from octta_data import load_eval_with_ood  # noqa: E402
from octta_methods import build_adaptation_model  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402

import continual_config as CC  # noqa: E402


# ---------------------------------------------------------------------------
# config / model lifecycle
# ---------------------------------------------------------------------------

def prepare_argv(opts, save_dir):
    """sys.argv for load_cfg_from_args; mirrors official launcher argv shape."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    sys.argv = [
        "continual_audit",
        "--cfg", str(CC.CFG_PATH),
        "--data_dir", str(CC.DATA_DIR),
    ] + list(opts) + ["SAVE_DIR", str(save_dir)]


def load_cfg(opts, save_dir):
    """Returns (cfg, args): yacs cfg plus the argparse namespace (data_dir etc.).

    setup_doco needs args.data_dir for obtain_src_stat (octta_methods.py:160)."""
    os.chdir(str(CC.REPO))  # native launchers run from imagenet/ (ckpt relative paths)
    try:
        cfg.defrost()
        reset_cfg()
        cfg.defrost()
    except Exception:
        pass
    prepare_argv(opts, save_dir)
    args = load_cfg_from_args("native continual routing audit")
    return cfg, args  # global yacs cfg populated by load_cfg_from_args


def build_native_model(cfg_obj, cli_args):
    """Exactly octta_main.py:46-53 + setup_doco (incl. obtain_src_stat)."""
    t0 = time.time()
    base = load_model(
        cfg_obj.MODEL.ARCH, cfg_obj.CKPT_DIR, cfg_obj.CORRUPTION.DATASET,
        ThreatModel.corruptions,
    ).cuda()
    model = build_adaptation_model(cfg_obj, cli_args, base)
    return model, time.time() - t0


def reset_model_if_needed(model, corruption_index):
    """Identical control flow to octta_main.py:29-41 (native reset boundary)."""
    if corruption_index != 0:
        return {"event": "not_reset", "corruption_index": corruption_index}
    try:
        model.reset()
        return {"event": "reset", "corruption_index": corruption_index}
    except AttributeError:
        return {"event": "reset_skipped_no_method", "corruption_index": corruption_index}


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------

class _WithPaths(torch.utils.data.Dataset):
    """Module-level for Windows spawn pickling with num_workers>0."""
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        img, label = self.base[index]
        return img, label, index


def get_sample_path(dataset, index):
    from torch.utils.data import ConcatDataset, Subset
    from robustbench.data import CustomImageFolder
    from octta_data import OODImageFolder, RecursiveImageFolderOOD

    if isinstance(dataset, Subset):
        return get_sample_path(dataset.dataset, dataset.indices[index])
    if isinstance(dataset, ConcatDataset):
        ds_idx = int(np.searchsorted(dataset.cumulative_sizes, index, side="right"))
        prev = 0 if ds_idx == 0 else int(dataset.cumulative_sizes[ds_idx - 1])
        return get_sample_path(dataset.datasets[ds_idx], index - prev)
    if isinstance(dataset, CustomImageFolder):
        return dataset.samples[index][0]
    if isinstance(dataset, (OODImageFolder, RecursiveImageFolderOOD)):
        return str(dataset.samples[index])
    raise TypeError(f"Unsupported dataset type: {type(dataset)}")


def build_path_loader(cfg_obj, severity, corruption_type, num_workers=4):
    """Same construction as instrumented runner; optional native num_workers."""
    from torch.utils.data import ConcatDataset, DataLoader, Subset
    import numpy as _np
    from octta_data import (
        _build_eval_transform, _resolve_eval_layout, _subset_ood_dataset, seed_worker,
        OODImageFolder, RecursiveImageFolderOOD,
    )
    from robustbench.data import CustomImageFolder
    from pathlib import Path as _P

    transforms_test = _build_eval_transform(cfg_obj)
    _, id_path, ood_cfg_map, sev_component = _resolve_eval_layout(
        cfg_obj, severity, corruption_type
    )
    id_dataset = CustomImageFolder(str(id_path), transforms_test)
    id_dataset = Subset(id_dataset, _np.arange(cfg_obj.CORRUPTION.NUM_EX))

    ood_name = cfg_obj.CORRUPTION.OOD_DATASET.lower()
    config = ood_cfg_map[ood_name]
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
        num_workers=num_workers,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    return loader, combined


# ---------------------------------------------------------------------------
# passive instrumentation
# ---------------------------------------------------------------------------

def install_capture(doco_model):
    """Passive routing-feature capture (from proven Gate-C runner)."""
    capture = {"raw_cls": [], "comp_cls": [], "max_cos": [], "route_src": []}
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
                capture["route_src"].append("prompted")
            else:
                capture["comp_cls"].append(None)
                capture["route_src"].append("raw")
        else:
            capture["comp_cls"].append(None)
            capture["route_src"].append("raw")
        return raw_cls, max_cos

    doco_model._compute_routing_features = wrapped_routing
    return capture


def install_adaptation_counters(doco_model):
    """Count bootstrap/refine calls (passive wrappers)."""
    counters = {"bootstrap": 0, "refine": 0}
    orig_b = doco_model._bootstrap_new_prompt
    orig_r = doco_model._refine_existing_prompt

    def counting_b(*a, **k):
        counters["bootstrap"] += 1
        return orig_b(*a, **k)

    def counting_r(*a, **k):
        counters["refine"] += 1
        return orig_r(*a, **k)

    doco_model._bootstrap_new_prompt = counting_b
    doco_model._refine_existing_prompt = counting_r
    return counters


def pool_array(doco_model):
    return np.asarray(list(doco_model.ood_scores_pool), dtype=np.float64)


def _hash_arr(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def tensor_fp(t):
    if t is None:
        return None
    a = t.detach().float().cpu().numpy()
    return {
        "sum": float(a.sum()),
        "l2": float(np.sqrt((a ** 2).sum())),
        "sha256_1e5": _hash_arr(np.round(a, 5).astype(np.float32)),
        "shape": list(a.shape),
    }


def boundary_snapshot(doco_model, extra=None):
    """Full persistent-state snapshot at a stream boundary."""
    snap = {
        "ts": time.time(),
        "model_obj_id": id(doco_model),
        "wrapped_obj_id": id(doco_model.model),
        "adapted_prompt_stats_present": doco_model.adapted_prompt_stats is not None,
        "ood_pool_len": len(doco_model.ood_scores_pool),
        "ood_pool_sha256": _hash_arr(pool_array(doco_model)),
        "prompts": tensor_fp(doco_model.model.prompts),
        "train_info": None,
        "adapted_prompt_stats": None,
    }
    if doco_model.adapted_prompt_stats is not None:
        m, s, p = doco_model.adapted_prompt_stats
        snap["adapted_prompt_stats"] = {
            "mean": tensor_fp(m), "std": tensor_fp(s), "prompt": tensor_fp(p),
        }
    if hasattr(doco_model, "train_info"):
        ti = doco_model.train_info
        snap["train_info"] = {"std": tensor_fp(ti[0]), "mean": tensor_fp(ti[1])}
    if extra:
        snap.update(extra)
    return snap


def state_fingerprint(doco_model):
    """Compact end-of-run fingerprint (Gate-C compatible fields)."""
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


# ---------------------------------------------------------------------------
# domain execution (one corruption, passive capture)
# ---------------------------------------------------------------------------

def run_domain(model, loader, combined, device, domain_tag, capture=None):
    """Evaluate one corruption domain with full passive capture.

    Loop mirrors octta_metrics.get_metrics: model.eval(), no_grad outer,
    per-batch model(imgs). No extra forwards.
    """
    model.eval()
    logits_l, labels_l, preds_l, idm_l = [], [], [], []
    losses_raw, losses_new, losses_adapt = [], [], []
    paths_l, batch_idx_l = [], []
    peak0 = torch.cuda.max_memory_allocated()

    t0 = time.time()
    step = 0
    with torch.no_grad():
        for imgs, labels, indices in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            if isinstance(out, tuple):
                logits = out[0]
                l_raw, l_new, l_adapt, id_mask = out[1], out[2], out[3], out[4]
            else:
                logits = out
                l_raw = l_new = l_adapt = None
                id_mask = None
            logits_l.append(logits.detach().float().cpu().numpy())
            labels_l.append(labels.numpy())
            preds_l.append(logits.argmax(1).detach().cpu().numpy())
            if id_mask is not None:
                idm_l.append(id_mask.detach().cpu().numpy().astype(np.int8))
            losses_raw.append(float(l_raw) if l_raw is not None else 0.0)
            losses_new.append(float(l_new) if l_new is not None else 0.0)
            losses_adapt.append(float(l_adapt) if l_adapt is not None else 0.0)
            idx_np = indices.numpy()
            paths_l.extend(get_sample_path(combined, int(i)) for i in idx_np)
            batch_idx_l.extend([step] * len(idx_np))
            step += 1
    run_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2

    max_cos = None
    route_src = None
    if capture is not None and capture["max_cos"]:
        max_cos = np.concatenate(capture["max_cos"])
        route_src = list(capture["route_src"])

    return {
        "domain_tag": domain_tag,
        "logits": np.concatenate(logits_l),
        "labels": np.concatenate(labels_l),
        "preds": np.concatenate(preds_l),
        "id_mask": np.concatenate(idm_l) if idm_l else np.array([], dtype=np.int8),
        "losses_raw": np.asarray(losses_raw),
        "losses_new": np.asarray(losses_new),
        "losses_adapt": np.asarray(losses_adapt),
        "paths": np.asarray(paths_l),
        "batch_idx": np.asarray(batch_idx_l, dtype=np.int32),
        "max_cos": max_cos,
        "route_src_per_batch": route_src,
        "batches": step,
        "n_samples": int(len(paths_l)),
        "run_s": run_s,
        "peak_mib": peak,
        "cuda_peak_delta_mib": (peak * 1024 ** 2 - peak0) / 1024 ** 2,
    }


def save_domain_npz(path, result, extra_arrays=None):
    payload = {
        "logits": result["logits"],
        "labels": result["labels"],
        "preds": result["preds"],
        "id_mask": result["id_mask"],
        "paths": result["paths"],
        "batch_idx": result["batch_idx"],
        "losses_raw": result["losses_raw"],
        "losses_new": result["losses_new"],
        "losses_adapt": result["losses_adapt"],
    }
    if result.get("max_cos") is not None:
        payload["max_cos"] = result["max_cos"]
    if result.get("route_src_per_batch") is not None:
        payload["route_src_per_batch"] = np.asarray(result["route_src_per_batch"])
    if extra_arrays:
        payload.update(extra_arrays)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def save_continual_checkpoint(path, model, completed_domain_index, extra=None):
    """Persist only native DOCO runtime state at a completed domain boundary."""
    from collections import deque

    state = {
        "completed_domain_index": int(completed_domain_index),
        "model": model.state_dict(),
        "optimizer": model.optimizer.state_dict(),
        "adapted_prompt_stats": None if model.adapted_prompt_stats is None else [
            value.detach().cpu().clone() for value in model.adapted_prompt_stats
        ],
        "ood_scores_pool": list(model.ood_scores_pool),
        "ood_scores_pool_maxlen": model.ood_scores_pool.maxlen,
        "train_info": None if not hasattr(model, "train_info") else [
            value.detach().cpu().clone() for value in model.train_info
        ],
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(),
        },
        "extra": extra or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return path


def load_continual_checkpoint(path, model):
    """Restore a checkpoint created at a native DOCO domain boundary."""
    from collections import deque

    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model"])
    model.optimizer.load_state_dict(state["optimizer"])
    stats = state["adapted_prompt_stats"]
    model.adapted_prompt_stats = None if stats is None else [value.clone() for value in stats]
    model.ood_scores_pool = deque(state["ood_scores_pool"], maxlen=state["ood_scores_pool_maxlen"])
    if state["train_info"] is not None:
        model.train_info = tuple(value.clone() for value in state["train_info"])
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    np.random.set_state(state["rng"]["numpy"])
    return state


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# routing metrics (offline recompute from saved samples)
# ---------------------------------------------------------------------------

def routing_metrics(labels, id_mask, max_cos=None, logits=None):
    """FR_S / FA_U / BalAcc / purity / routing AUROC (analyze_audit.py defs)."""
    from sklearn.metrics import roc_auc_score, confusion_matrix

    labels = np.asarray(labels)
    id_mask = np.asarray(id_mask).astype(int)
    true_id = (labels >= 0).astype(int)
    pred_id = id_mask.copy()

    cm = confusion_matrix(true_id, pred_id, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    n_id = int(true_id.sum())
    n_ood = int(len(true_id) - n_id)

    tpr = tp / n_id if n_id else 0.0
    tnr = tn / n_ood if n_ood else 0.0
    out = {
        "n_total": int(len(labels)), "n_id": n_id, "n_ood": n_ood,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fr_s": fn, "fa_u": fp,
        "fr_s_rate": fn / n_id if n_id else 0.0,
        "fa_u_rate": fp / n_ood if n_ood else 0.0,
        "balanced_accuracy": (tpr + tnr) / 2,
        "purity": tp / (tp + fp) if (tp + fp) else 0.0,
    }
    if max_cos is not None and n_id and n_ood:
        try:
            out["routing_auroc"] = float(roc_auc_score(true_id, np.asarray(max_cos)))
        except ValueError:
            out["routing_auroc"] = 0.5
    else:
        out["routing_auroc"] = None

    if logits is not None and n_id:
        logits = np.asarray(logits)
        id_sel = true_id == 1
        out["id_acc"] = float((logits[id_sel].argmax(1) == labels[id_sel]).mean())
        m = logits.max(axis=1, keepdims=True)
        energy = (np.log(np.exp(logits - m).sum(axis=1)) + m.ravel())
        out["energy_per_sample_mean"] = float(energy.mean())
        if n_ood:
            from sklearn.metrics import roc_auc_score as _ras
            try:
                out["energy_auroc"] = float(_ras(true_id, energy))
            except ValueError:
                out["energy_auroc"] = None
        else:
            out["energy_auroc"] = None
        auc = out.get("energy_auroc")
        acc = out["id_acc"]
        if auc is not None:
            denom = acc + auc
            out["h_score_energy"] = 2 * acc * auc / denom if denom > 1e-8 else 0.0
        else:
            out["h_score_energy"] = None
    else:
        out["id_acc"] = None
        out["energy_auroc"] = None
        out["h_score_energy"] = None
        out["energy_per_sample_mean"] = None
    return out


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")

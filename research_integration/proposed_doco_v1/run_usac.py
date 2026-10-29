"""Isolated DOCO-USAC V1 runner.

Modes:
  FORCED_NATIVE: original DOCO forward path, used for bitwise M0 equivalence.
  USAC: frozen Update-Set Agreement Controller.

No target labels are threaded into the controller. Labels are collected only by
the outer artifact writer for post-run metric/alignment auditing.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

DIAG_DIR = Path(__file__).resolve().parent
REPO = Path(r"C:\Users\s2\cl try\DOCO")
CAUSAL_DIR = REPO / "research_integration" / "doco_component_audit" / "causal_update_diagnostic"
sys.path.insert(0, str(REPO / "imagenet"))
sys.path.insert(0, str(REPO / "research_integration" / "code"))
sys.path.insert(0, str(CAUSAL_DIR))

from conf import cfg, load_cfg_from_args  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402
from octta_methods import build_adaptation_model  # noqa: E402
from method.doco import (  # noqa: E402
    forward_and_adapt,
    load_model_and_optimizer,
    pairwise_cosine_matrix,
)
from run_doco_instrumented import (  # noqa: E402
    build_instrumented_loader,
    get_sample_path,
    install_capture,
    state_fingerprint,
)
from run_causal_update import (  # noqa: E402
    _forward_cls_and_logits,
    _decomposition_forward,
    preload_probe,
    run_probe,
    prompt_fingerprint,
)
from usac_core import (  # noqa: E402
    USACConfig,
    adamw_first_step_apply,
    adamw_first_step_direction,
    apply_trust_region,
    build_membership_sets,
    cosine,
    decide,
)


def _sha_tensor(tensor):
    return hashlib.sha256(tensor.detach().float().cpu().numpy().tobytes()).hexdigest()


def _raw_sim(raw):
    return pairwise_cosine_matrix(raw) if raw.shape[0] > 1 else None


def _loss_with_features(cls, raw, train_info, reg_beta):
    batch_std, batch_mean = torch.std_mean(cls, dim=0)
    src_std, src_mean = train_info[0].to(cls.device), train_info[1].to(cls.device)
    stat = torch.norm(batch_std - src_std, p=2) + torch.norm(batch_mean - src_mean, p=2)
    reg = cls.new_zeros(())
    if cls.shape[0] > 1 and reg_beta > 0:
        reg = torch.norm(pairwise_cosine_matrix(cls) - pairwise_cosine_matrix(raw), p="fro")
    return stat + reg_beta * reg, stat, reg, batch_mean, batch_std


def _loss_forward(model, x, raw, train_info, reg_beta, no_grad=True):
    context = torch.no_grad() if no_grad else torch.enable_grad()
    with context:
        feats = model.model.forward_features(x)
        cls = feats[:, 0]
        loss, stat, reg, mean, std = _loss_with_features(cls, raw, train_info, reg_beta)
    return loss, stat, reg, mean, std


def _temp_prompt(model, prompt):
    saved = model.model.prompts
    was_training = model.model.training
    model.model.prompts = nn.Parameter(prompt.to(saved.device).detach().clone().float(), requires_grad=False)
    model.model.eval()
    return saved, was_training


def _restore_prompt(model, saved, was_training):
    model.model.prompts = saved
    model.model.train(was_training)


def _loss_at_prompt(model, prompt, x, raw, train_info, reg_beta):
    saved, was_training = _temp_prompt(model, prompt)
    try:
        return _loss_forward(model, x, raw, train_info, reg_beta, no_grad=True)
    finally:
        _restore_prompt(model, saved, was_training)


def _prompted_stats(model, prompt, x):
    saved, was_training = _temp_prompt(model, prompt)
    try:
        with torch.no_grad():
            cls = model.model.forward_features(x)[:, 0]
            std, mean = torch.std_mean(cls, dim=0)
        return mean.detach().cpu(), std.detach().cpu()
    finally:
        _restore_prompt(model, saved, was_training)


def _real_adamw_step(model, x, raw, train_info, reg_beta, state=None):
    """Execute exactly one fresh DOCO AdamW step and return outputs/statistics."""
    optimizer = model._build_prompt_optimizer()
    model.optimizer = optimizer
    raw_sim = _raw_sim(raw)
    out, loss, mean, std = forward_and_adapt(
        x, model.model, optimizer, train_info, raw_cls_features=raw,
        reg_beta=reg_beta, raw_sim_matrix=raw_sim)
    if state is not None:
        state.step_counts["real_backward"] += 1
    return out, loss, mean.detach().cpu(), std.detach().cpu()


def _capture_kmeans_wrapper(doco_model, arm_state):
    original = doco_model._predict_id_mask

    def wrapped(self, scores, device):
        result = original(scores, device)
        pooled = np.asarray(self.ood_scores_pool, dtype=np.float64).reshape(-1, 1)
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(pooled)
        centers = np.asarray(km.cluster_centers_[:, 0], dtype=np.float64)
        arm_state.last_centers = tuple(sorted(float(v) for v in centers))
        arm_state.last_scores = scores.detach().clone()
        return result

    doco_model._predict_id_mask = types.MethodType(wrapped, doco_model)


class USACState:
    def __init__(self, arm):
        self.arm = arm
        self.batch_idx = 0
        self.last_centers = None
        self.last_scores = None
        self.mask_trace = []
        self.update_trace = []
        self.alignment_checks = []
        self.step_counts = {"virtual_backward": 0, "real_backward": 0,
                            "auxiliary_forwards": 0, "loss_forwards": 0}


def _align_and_merge(model, x, native_mask, outputs_id, outputs_ood, id_prompt,
                     state, batch_idx):
    n_id = int(native_mask.sum())
    if outputs_id is not None and outputs_id.shape[0] != n_id:
        raise RuntimeError(f"batch {batch_idx}: ID rows {outputs_id.shape[0]} != native {n_id}")
    n_ood = x.shape[0] - n_id
    if outputs_ood is not None and outputs_ood.shape[0] != n_ood:
        raise RuntimeError(f"batch {batch_idx}: OOD rows {outputs_ood.shape[0]} != native complement {n_ood}")
    if outputs_id is None and outputs_ood is None:
        final = torch.empty((0,), device=x.device)
    elif outputs_id is None:
        final = outputs_ood
    elif outputs_ood is None:
        final = outputs_id
    else:
        final = torch.zeros(x.shape[0], outputs_id.shape[1], device=x.device)
        final[native_mask] = outputs_id
        final[~native_mask] = outputs_ood
    if final.shape[0] != x.shape[0]:
        raise RuntimeError(f"batch {batch_idx}: merged rows != batch size")

    if outputs_id is not None and n_id:
        indices = torch.nonzero(native_mask, as_tuple=False).flatten()
        picks = [int(indices[0]), int(indices[-1])]
        diffs, arg_ok = [], True
        for p in picks:
            one, _ = _forward_cls_and_logits(model, x[p:p + 1], id_prompt)
            row = int((indices == p).nonzero(as_tuple=False)[0])
            diffs.append(float((one[0] - outputs_id[row]).abs().max()))
            arg_ok = arg_ok and bool(one[0].argmax() == outputs_id[row].argmax())
        check = {"batch": batch_idx, "branch": "id", "max_abs_diff": max(diffs),
                 "argmax_equal": arg_ok}
        state.alignment_checks.append(check)
        if check["max_abs_diff"] > 1e-4 or not arg_ok:
            raise RuntimeError(f"ID alignment failed: {check}")

    if outputs_ood is not None and n_ood:
        indices = torch.nonzero(~native_mask, as_tuple=False).flatten()
        picks = [int(indices[0]), int(indices[-1])]
        post_prompt = model.model.prompts.detach()
        diffs, arg_ok = [], True
        for p in picks:
            one, _ = _forward_cls_and_logits(model, x[p:p + 1], post_prompt)
            row = int((indices == p).nonzero(as_tuple=False)[0])
            diffs.append(float((one[0] - outputs_ood[row]).abs().max()))
            arg_ok = arg_ok and bool(one[0].argmax() == outputs_ood[row].argmax())
        check = {"batch": batch_idx, "branch": "ood", "max_abs_diff": max(diffs),
                 "argmax_equal": arg_ok}
        state.alignment_checks.append(check)
        if check["max_abs_diff"] > 1e-4 or not arg_ok:
            raise RuntimeError(f"OOD alignment failed: {check}")
    return final


def _native_forward(model, x, native_mask, raw, train_info, state, batch_idx):
    """Original DOCO bootstrap/refine logic, with no controller decisions."""
    x_id, x_ood, raw_id = x[native_mask], x[~native_mask], raw[native_mask]
    zero = torch.tensor(0.0, device=x.device)
    if x_id.shape[0] <= model.min_samples_for_adapt:
        model.model.eval()
        with torch.no_grad():
            out_id = model.model(x_id) if x_id.shape[0] else None
        id_prompt = model.model.prompts.detach().clone()
        out_ood = model._infer_ood(x_ood)
        final = _align_and_merge(model, x, native_mask, out_id, out_ood, id_prompt, state, batch_idx)
        return final, zero, zero, zero, None, None, None

    if model._has_adapted_prompt():
        raw_sim = _raw_sim(raw_id)
        model.model.train()
        model.model.prompts = nn.Parameter(model._get_saved_prompt_tensor())
        model.model.prompts.requires_grad_(True)
        pre = model.model.prompts.detach().clone()
        out_id, loss, mean, std = _real_adamw_step(model, x_id, raw_id, train_info, model.reg_beta, state)
        id_prompt = pre
    else:
        raw_sim = _raw_sim(raw_id)
        model.model.train()
        pre = model.model.prompts.detach().clone()
        load_model_and_optimizer(model.model, model.optimizer, model.model_state, model.optimizer_state)
        model.model.prompts.requires_grad_(True)
        model.optimizer = model._build_prompt_optimizer()
        out_id, loss, mean, std, id_prompt = None, None, None, None, None
        for i in range(model.warmup_step):
            if i == model.warmup_step - 1:
                id_prompt = model.model.prompts.detach().clone()
            out_id, loss, _, _ = forward_and_adapt(
                x_id, model.model, model.optimizer, train_info,
                raw_cls_features=raw_id, reg_beta=model.reg_beta, raw_sim_matrix=raw_sim)
            state.step_counts["real_backward"] += 1
        model.adapted_prompt_stats = [mean if mean is not None else _prompted_stats(model, model.model.prompts, x_id)[0],
                                      std if std is not None else _prompted_stats(model, model.model.prompts, x_id)[1],
                                      model.model.prompts.detach().cpu().clone()]
    if model._has_adapted_prompt() and mean is not None:
        model._update_prompt_stats(mean, std)
    out_ood = model._infer_ood(x_ood)
    final = _align_and_merge(model, x, native_mask, out_id, out_ood, id_prompt, state, batch_idx)
    return final, zero if loss is None else loss, zero, zero if loss is None else loss, pre, model.model.prompts.detach().clone(), None


def _controller_forward(model, x, native_mask, scores, centers, raw, state, forced_native=False):
    """USAC forward. Labels are intentionally absent from this signature."""
    x_id, x_ood = x[native_mask], x[~native_mask]
    raw_id = raw[native_mask]
    zero = torch.tensor(0.0, device=x.device)
    # Native bootstrap is exact and controller-free.
    if not model._has_adapted_prompt():
        return _native_forward(model, x, native_mask, raw, model.train_info, state, state.batch_idx)

    model.model.train()
    model.model.prompts = nn.Parameter(model._get_saved_prompt_tensor())
    model.model.prompts.requires_grad_(True)
    pre_prompt = model.model.prompts.detach().clone()
    if forced_native:
        # This is intentionally the original single-step path, not a shortcut
        # through the controller, so equivalence includes optimizer semantics.
        out_id, loss, mean, std = _real_adamw_step(model, x_id, raw_id, model.train_info, model.reg_beta, state)
        model._update_prompt_stats(mean, std)
        out_ood = model._infer_ood(x_ood)
        final = _align_and_merge(model, x, native_mask, out_id, out_ood, pre_prompt, state, state.batch_idx)
        return final, loss, loss, loss, pre_prompt, model.model.prompts.detach().clone(), "forced_native"

    cfg_usac = USACConfig()
    c_id, c_ood = centers
    sets = build_membership_sets(scores, c_id, c_ood, native_mask, cfg_usac)
    masks = {"strict": sets.strict, "native": sets.native, "expanded": sets.expanded}
    sizes = {key: int(mask.sum()) for key, mask in masks.items()}
    losses, grads, dirs = {}, {}, {}
    nonfinite = False
    # Candidate losses are independent forwards so each autograd graph is clean.
    for name, mask in masks.items():
        if sizes[name] < cfg_usac.min_hypothesis_size:
            continue
        x_w, raw_w = x[mask], raw[mask]
        loss, _, _, _, _ = _loss_forward(model, x_w, raw_w, model.train_info, model.reg_beta, no_grad=False)
        state.step_counts["auxiliary_forwards"] += 1
        model.model.prompts.grad = None
        loss.backward()
        state.step_counts["virtual_backward"] += 1
        grad = model.model.prompts.grad.detach().clone()
        losses[name] = float(loss.detach())
        grads[name] = grad
        dirs[name] = adamw_first_step_direction(grad, pre_prompt, cfg_usac)
        model.model.prompts.grad = None
        nonfinite = nonfinite or not bool(torch.isfinite(loss)) or not bool(torch.isfinite(grad).all())

    transfers = {}
    if not nonfinite and "native" in dirs:
        targets = ("native", "strict", "expanded")
        for source in ("native", "strict"):
            if source not in dirs:
                continue
            target_names = targets if source == "native" else ("strict", "native")
            candidate_prompt = pre_prompt + cfg_usac.adam_lr * dirs[source]
            for target in target_names:
                if target not in masks or sizes[target] < cfg_usac.min_hypothesis_size:
                    continue
                _, _, _, _, _ = _loss_at_prompt(
                    model, candidate_prompt, x[masks[target]], raw[masks[target]],
                    model.train_info, model.reg_beta)
                state.step_counts["auxiliary_forwards"] += 1
                target_loss, _, _, _, _ = _loss_at_prompt(
                    model, candidate_prompt, x[masks[target]], raw[masks[target]],
                    model.train_info, model.reg_beta)
                state.step_counts["auxiliary_forwards"] += 1
                transfers[(source, target)] = losses[target] - float(target_loss)
                state.step_counts["loss_forwards"] += 2

    agreement = None
    if "strict" in dirs and "native" in dirs and "expanded" in dirs:
        agreement = min(cosine(dirs["strict"], dirs["native"]), cosine(dirs["native"], dirs["expanded"]))
    decision = decide(agreement, transfers, sizes, cfg_usac, forced_native=False)
    action = decision.action
    chosen = decision.chosen
    s1_fired = False
    s2_fired = False
    guard_reason = ""
    if nonfinite:
        action, chosen, decision = "ABSTAIN", None, type(decision)("ABSTAIN", None, "nonfinite")

    out_id = None
    loss_adapt = zero
    mean = std = None
    post_prompt = pre_prompt
    if action in ("NATIVE_STEP", "STRICT_STEP") and chosen in masks:
        mask = masks[chosen]
        x_w, raw_w = x[mask], raw[mask]
        direction = dirs.get(chosen)
        if direction is None:
            action, chosen, decision = "ABSTAIN", None, type(decision)("ABSTAIN", None, "missing_direction")
        else:
            step = cfg_usac.adam_lr * direction
            step, s1_fired = apply_trust_region(pre_prompt, step, cfg_usac)
            candidate = pre_prompt + step
            if "expanded" in masks and sizes["expanded"] >= cfg_usac.min_hypothesis_size:
                base_stat = _loss_forward(model, x[masks["expanded"]], raw[masks["expanded"]],
                                          model.train_info, model.reg_beta, no_grad=True)[1]
                state.step_counts["auxiliary_forwards"] += 1
                new_stat = _loss_at_prompt(model, candidate, x[masks["expanded"]], raw[masks["expanded"]],
                                           model.train_info, model.reg_beta)[1]
                state.step_counts["auxiliary_forwards"] += 1
                state.step_counts["loss_forwards"] += 2
                if float(new_stat) > float(base_stat):
                    step = step / 2.0
                    candidate = pre_prompt + step
                    s2_fired = True
                    new_stat = _loss_at_prompt(model, candidate, x[masks["expanded"]], raw[masks["expanded"]],
                                               model.train_info, model.reg_beta)[1]
                    state.step_counts["auxiliary_forwards"] += 1
                    state.step_counts["loss_forwards"] += 1
                    if float(new_stat) > float(base_stat):
                        action, chosen, decision = "ABSTAIN", None, type(decision)("ABSTAIN", None, "source_anchor_failed")
                        guard_reason = "source_anchor_failed"
            if action in ("NATIVE_STEP", "STRICT_STEP"):
                # No guard altered the candidate: use the actual AdamW path. If a
                # guard altered it, install the exact guarded candidate directly;
                # this is the only permitted deviation from optimizer.step().
                if s1_fired or s2_fired:
                    with torch.no_grad():
                        model.model.prompts.copy_(candidate)
                    model.optimizer = model._build_prompt_optimizer()
                    mean, std = _prompted_stats(model, candidate, x_w)
                    loss_adapt = _loss_forward(model, x_w, raw_w, model.train_info, model.reg_beta, no_grad=True)[0]
                else:
                    out_w, loss_adapt, mean, std = _real_adamw_step(
                        model, x_w, raw_w, model.train_info, model.reg_beta, state)
                model._update_prompt_stats(mean, std)
                post_prompt = model.model.prompts.detach().clone()
                out_id, _ = _forward_cls_and_logits(model, x_id, pre_prompt) if x_id.shape[0] else (None, None)

    if action == "ABSTAIN":
        model.model.eval()
        with torch.no_grad():
            out_id = model.model(x_id) if x_id.shape[0] else None
        out_ood = model.model(x_ood) if x_ood.shape[0] else None
    else:
        out_ood = model._infer_ood(x_ood)

    final = _align_and_merge(model, x, native_mask, out_id, out_ood, pre_prompt, state, state.batch_idx)
    trace = {
        "batch": state.batch_idx, "n_strict": sizes.get("strict", 0),
        "n_native": sizes.get("native", 0), "n_expanded": sizes.get("expanded", 0),
        "agreement": float(agreement) if agreement is not None else np.nan,
        "action": action, "chosen": chosen or "none", "reason": decision.reason,
        "s1_fired": bool(s1_fired), "s2_fired": bool(s2_fired),
        "d_nn": transfers.get(("native", "native"), np.nan),
        "d_ns": transfers.get(("native", "strict"), np.nan),
        "d_ne": transfers.get(("native", "expanded"), np.nan),
        "d_ss": transfers.get(("strict", "strict"), np.nan),
        "d_sn": transfers.get(("strict", "native"), np.nan),
        "pre_prompt_l2": float((pre_prompt.float() ** 2).sum()),
        "post_prompt_l2": float((post_prompt.float() ** 2).sum()),
        "delta_l2": float(torch.linalg.vector_norm((post_prompt - pre_prompt).float())),
    }
    state.update_trace.append(trace)
    return final, zero, zero, loss_adapt, pre_prompt, post_prompt, action


def install_usac_patch(model, state, forced_native=False):
    def patched_forward(self, x):
        with torch.no_grad():
            raw, max_cos = self._compute_routing_features(x)
            scores = (1 - max_cos) * 100
            native = self._predict_id_mask(scores, x.device)
        if state.last_centers is None:
            raise RuntimeError("KMeans centers were not captured")
        result = _controller_forward(self, x, native, scores, state.last_centers, raw, state, forced_native)
        state.mask_trace.append({
            "batch": state.batch_idx,
            "native": native.detach().cpu().numpy().astype(np.int8),
            "strict": (native if state.last_centers is None else
                       build_membership_sets(scores, *state.last_centers, native).strict).detach().cpu().numpy().astype(np.int8),
            "expanded": (native if state.last_centers is None else
                         build_membership_sets(scores, *state.last_centers, native).expanded).detach().cpu().numpy().astype(np.int8),
            "scores": scores.detach().cpu().numpy().astype(np.float32),
        })
        state.batch_idx += 1
        final, l_raw, l_new, l_adapt, _, _, _ = result
        return final, l_raw, l_new, l_adapt, native

    model.forward = types.MethodType(patched_forward, model)
    _capture_kmeans_wrapper(model, state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=("USAC", "FORCED_NATIVE"))
    parser.add_argument("--cell", required=True, choices=("gaussian_noise", "brightness"))
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--smoke_batches", type=int, default=0)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.argv = ["run_usac", "--cfg", args.cfg, "--data_dir", args.data_dir] + (args.opts or [])
    cli_args = load_cfg_from_args("DOCO-USAC")
    assert cfg.CORRUPTION.TYPE[0] == args.cell and int(cfg.CORRUPTION.SEVERITY[0]) == 5
    assert int(cfg.CORRUPTION.NUM_EX) == 5000 and int(cfg.CORRUPTION.NUM_OOD_SAMPLES) == 5000
    assert int(cfg.TEST.BATCH_SIZE) == 64 and int(cfg.RNG_SEED) == 1
    t_build = time.time()
    base = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions).cuda()
    model = build_adaptation_model(cfg, cli_args, base)
    build_s = time.time() - t_build
    state = USACState(args.arm)
    install_usac_patch(model, state, forced_native=args.arm == "FORCED_NATIVE")
    install_capture(model)
    loader, combined = build_instrumented_loader(cfg, int(cfg.CORRUPTION.SEVERITY[0]), args.cell)
    probe_imgs = probe_labels = probe_paths = probe_indices = None
    positions = set()
    if args.probe:
        probe_imgs, probe_labels, probe_paths, probe_indices = preload_probe(combined, 16)
        positions = {args.smoke_batches - 1} if args.smoke_batches else {0, 38, 77, 116, 155}

    all_logits, all_labels, all_preds, all_masks, all_paths = [], [], [], [], []
    losses = [[], [], []]
    probes = []
    t_run = time.time()
    step = 0
    model.eval()
    with torch.no_grad():
        for imgs, labels, indices in loader:
            imgs = imgs.cuda()
            if args.probe and step in positions:
                rec = run_probe(model, probe_imgs, torch.device("cuda"), "pre")
                rec["position"], rec["which"] = step, "pre"
                probes.append(rec)
            out = model(imgs)
            logits, l0, l1, l2, mask = out
            all_logits.append(logits.detach().float().cpu().numpy())
            all_labels.append(labels.numpy())
            all_preds.append(logits.argmax(1).detach().cpu().numpy())
            all_masks.append(mask.detach().cpu().numpy().astype(np.int8))
            all_paths.extend(get_sample_path(combined, int(i)) for i in indices.numpy())
            losses[0].append(float(l0)); losses[1].append(float(l1)); losses[2].append(float(l2))
            step += 1
            if args.probe and step - 1 in positions:
                rec = run_probe(model, probe_imgs, torch.device("cuda"), "post")
                rec["position"], rec["which"] = step - 1, "post"
                probes.append(rec)
            if args.smoke_batches and step >= args.smoke_batches:
                break
    run_s = time.time() - t_run
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    z = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    preds = np.concatenate(all_preds)
    masks = np.concatenate(all_masks)
    np.savez_compressed(out_dir / "cache.npz", logits=z, labels=labels, preds=preds,
                        id_mask=masks, paths=np.asarray(all_paths),
                        losses_raw=np.asarray(losses[0]), losses_new=np.asarray(losses[1]),
                        losses_adapt=np.asarray(losses[2]))
    np.savez_compressed(out_dir / "mask_trace.npz",
                        batches=np.asarray([x["batch"] for x in state.mask_trace]),
                        native=np.stack([x["native"] for x in state.mask_trace]),
                        strict=np.stack([x["strict"] for x in state.mask_trace]),
                        expanded=np.stack([x["expanded"] for x in state.mask_trace]),
                        scores=np.stack([x["scores"] for x in state.mask_trace]))
    traces = state.update_trace
    np.savez_compressed(out_dir / "usac_trace.npz",
                        batches=np.asarray([x["batch"] for x in traces]),
                        n_strict=np.asarray([x["n_strict"] for x in traces]),
                        n_native=np.asarray([x["n_native"] for x in traces]),
                        n_expanded=np.asarray([x["n_expanded"] for x in traces]),
                        agreement=np.asarray([x["agreement"] for x in traces]),
                        d_nn=np.asarray([x["d_nn"] for x in traces]),
                        d_ns=np.asarray([x["d_ns"] for x in traces]),
                        d_ne=np.asarray([x["d_ne"] for x in traces]),
                        d_ss=np.asarray([x["d_ss"] for x in traces]),
                        d_sn=np.asarray([x["d_sn"] for x in traces]),
                        action=np.asarray([x["action"] for x in traces]),
                        chosen=np.asarray([x["chosen"] for x in traces]),
                        reason=np.asarray([x["reason"] for x in traces]),
                        s1_fired=np.asarray([x["s1_fired"] for x in traces]),
                        s2_fired=np.asarray([x["s2_fired"] for x in traces]),
                        pre_prompt_l2=np.asarray([x["pre_prompt_l2"] for x in traces]),
                        post_prompt_l2=np.asarray([x["post_prompt_l2"] for x in traces]),
                        delta_l2=np.asarray([x["delta_l2"] for x in traces]))
    if probes:
        pre = [x for x in probes if x["which"] == "pre"]
        post = [x for x in probes if x["which"] == "post"]
        np.savez_compressed(out_dir / "probe.npz",
                            positions=np.asarray([x["position"] for x in post]),
                            post_logits=np.stack([x["logits"] for x in post]),
                            post_preds=np.stack([x["preds"] for x in post]),
                            pre_logits=np.stack([x["logits"] for x in pre]),
                            pre_preds=np.stack([x["preds"] for x in pre]),
                            pre_positions=np.asarray([x["position"] for x in pre]),
                            probe_labels=probe_labels, probe_paths=probe_paths,
                            probe_indices=probe_indices,
                            live_before_sha=np.asarray([x["live_before"]["sha256"] for x in probes]),
                            live_after_sha=np.asarray([x["live_after"]["sha256"] for x in probes]))
    np.savez_compressed(out_dir / "final_prompt.npz",
                        prompt=model.model.prompts.detach().float().cpu().numpy())
    train_info = torch.cat([model.train_info[0].float().cpu().flatten(), model.train_info[1].float().cpu().flatten()])
    payload = {
        "arm": args.arm, "cell": args.cell, "batches": step, "build_s": build_s,
        "run_s": run_s, "peak_mib": peak, "train_info_sha256": _sha_tensor(train_info),
        "state": state_fingerprint(model), "step_counts": state.step_counts,
        "alignment_checks": state.alignment_checks,
        "controller_actions": {k: sum(x["action"] == k for x in traces) for k in ("NATIVE_STEP", "STRICT_STEP", "ABSTAIN")},
        "probe": bool(args.probe), "probe_positions": sorted(positions) if args.probe else [],
        "target_labels_used_by_controller": False,
    }
    (out_dir / "state.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()

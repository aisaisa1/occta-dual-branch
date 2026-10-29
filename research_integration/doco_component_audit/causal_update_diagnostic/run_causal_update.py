"""Matched causal prompt-update diagnostic runner (NATIVE / CONTROL / UORACLE arms).

Implements the separated-mask contract (contract_patch.md, protocol_frozen_v2.json)
as an instance-level monkey-patch of DOCO.forward:

  native_mask := original _predict_id_mask output (score pool + KMeans, ALWAYS
      executed unchanged). Controls inference-branch membership and _merge_outputs.
  update_mask := true shifted-known (UORACLE) or native_mask (CONTROL).
      Controls gradient steps, raw alignment loss, structural regularizer.

Native-ID logits are produced under the PRE-update prompt timing of the original
method (saved prompt at batch start; bootstrap: prompt before the final warmup
step). CONTROL reuses forward_and_adapt's own returned outputs (bitwise original
path). Oracle labels enter ONLY update_mask. Originals are never modified.

Usage:
  python run_causal_update.py --arm CONTROL --cell gaussian_noise \
      --data_dir D:\\datasets\\DOCO --out_dir <dir> \
      --cfg <repo>/imagenet/cfgs/ood_doco.yaml [--probe] [--smoke_batches N] \
      CORRUPTION.TYPE "['gaussian_noise']" CORRUPTION.SEVERITY "[5]" RNG_SEED 1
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

DIAG_DIR = Path(__file__).resolve().parent
REPO = Path(r"C:\Users\s2\cl try\DOCO")
CODE_DIR = REPO / "research_integration" / "code"
sys.path.insert(0, str(REPO / "imagenet"))
sys.path.insert(0, str(CODE_DIR))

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

NUM_CLASSES = 1000
PROBE_STRIDE = 16
PROBE_POSITIONS = (0, 38, 77, 116, 155)
ARMS = ("NATIVE", "CONTROL", "UORACLE")


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()


def prompt_fingerprint(p: torch.Tensor):
    pf = p.detach().float()
    return {"l2": float((pf ** 2).sum().item()),
            "sum": float(pf.sum().item()),
            "sha256": sha256_tensor(p)}


class ArmState:
    def __init__(self, arm: str):
        self.arm = arm
        self.current_labels = None
        self.batch_idx = 0
        self.mask_trace = []
        self.update_trace = []
        self.alignment_checks = []


def _load_prompt_temp(model, prompt_tensor):
    """Temporarily load a prompt tensor; returns (saved_param, was_training)."""
    saved = model.model.prompts
    was_training = model.model.training
    model.model.prompts = nn.Parameter(
        prompt_tensor.to(saved.device).clone().float(), requires_grad=False)
    model.model.eval()
    return saved, was_training


def _restore_prompt(model, saved, was_training):
    model.model.prompts = saved
    model.model.train(was_training)


def _forward_cls_and_logits(model, x, prompt_tensor):
    """Eval/no_grad forward under a given prompt -> (logits, cls_features)."""
    saved, was_training = _load_prompt_temp(model, prompt_tensor)
    with torch.no_grad():
        feats = model.model.forward_features(x)
        logits = model.model.vit.forward_head(feats)
    _restore_prompt(model, saved, was_training)
    return logits, feats[:, 0]


def _decomposition_forward(model, x, prompt_tensor, train_info, reg_beta, raw_sim_upd):
    """No_grad stat/reg decomposition under prompt_tensor (instrumentation only)."""
    saved, was_training = _load_prompt_temp(model, prompt_tensor)
    with torch.no_grad():
        feats = model.model.forward_features(x)
        cls = feats[:, 0]
        b_std, b_mean = torch.std_mean(cls, dim=0)
        stat = (torch.norm(b_std - train_info[0].cuda(), p=2)
                + torch.norm(b_mean - train_info[1].cuda(), p=2))
        reg = torch.tensor(0.0, device=stat.device)
        if x.shape[0] > 1 and reg_beta > 0:
            if raw_sim_upd is None:
                raise RuntimeError("raw_sim_upd required when reg_beta>0 and batch>1")
            sim_p = pairwise_cosine_matrix(cls)
            reg = torch.norm(sim_p - raw_sim_upd, p="fro")
    _restore_prompt(model, saved, was_training)
    return float(stat), float(reg)


def install_forward_patch(model, arm_state: ArmState):
    """Instance-level patch of DOCO.forward implementing the separated-mask contract."""

    def patched_forward(self, x):
        labels = arm_state.current_labels
        if labels is None or labels.shape[0] != x.shape[0]:
            raise RuntimeError("runner did not thread aligned current-batch labels")
        bidx = arm_state.batch_idx

        # ---- 1. routing: ORIGINAL (raw features, scores, native KMeans mask) ----
        with torch.no_grad():
            raw_cls_features, max_cos_sim = self._compute_routing_features(x)
            ood_scores = (1 - max_cos_sim) * 100
            native_mask = self._predict_id_mask(ood_scores, x.device)

        true_s = ((labels >= 0) & (labels < NUM_CLASSES)).to(native_mask.device)
        update_mask = true_s if arm_state.arm == "UORACLE" else native_mask

        x_id_native = x[native_mask]
        x_ood = x[~native_mask]
        x_upd = x[update_mask]
        raw_upd = raw_cls_features[update_mask]
        n_nat = int(native_mask.sum())
        n_upd = int(update_mask.sum())
        n_both = int((native_mask & update_mask).sum())

        outputs_id, outputs_ood = None, None
        final_loss_raw = torch.tensor(0.0).cuda()
        final_loss_new = torch.tensor(0.0).cuda()
        final_loss_adapt = torch.tensor(0.0).cuda()
        stat_adapt, reg_adapt, delta_l2, delta = 0.0, 0.0, None, None
        id_infer_prompt = None
        pre_fp = post_fp = None

        # ---- 2. adaptation on UPDATE set (original sub-methods, separated inputs) ----
        if x_upd.shape[0] > self.min_samples_for_adapt:
            loss_raw, batch_mean, batch_std = self._compute_raw_id_alignment_loss(raw_upd)
            final_loss_raw = final_loss_new = loss_raw

            raw_sim_upd = None
            if x_upd.shape[0] > 1 and self.reg_beta > 0:
                with torch.no_grad():
                    raw_sim_upd = pairwise_cosine_matrix(raw_upd)

            if self._has_adapted_prompt():
                # ===== refine: original structure, update-set inputs =====
                self.model.train()
                self.model.prompts = torch.nn.Parameter(self._get_saved_prompt_tensor())
                self.model.prompts.requires_grad_(True)
                self.optimizer = self._build_prompt_optimizer()

                pre_step_prompt = self.model.prompts.detach().clone()
                pre_fp = prompt_fingerprint(pre_step_prompt)
                id_infer_prompt = pre_step_prompt

                stat_adapt, reg_adapt = _decomposition_forward(
                    self, x_upd, pre_step_prompt, self.train_info,
                    self.reg_beta, raw_sim_upd)

                out_upd, loss, bm, bs = forward_and_adapt(
                    x_upd, self.model, self.optimizer, self.train_info,
                    raw_cls_features=raw_upd, reg_beta=self.reg_beta,
                    raw_sim_matrix=raw_sim_upd)

                delta = (self.model.prompts.detach() - pre_step_prompt).float()
                delta_l2 = float(delta.pow(2).sum().item())

                if arm_state.arm == "CONTROL":
                    outputs_id = out_upd  # bitwise original path
                else:
                    if x_id_native.shape[0] > 0:
                        outputs_id, _ = _forward_cls_and_logits(
                            self, x_id_native, pre_step_prompt)
                    else:
                        outputs_id = None

                self._update_prompt_stats(bm.detach().cpu(), bs.detach().cpu())
                final_loss_adapt = loss
                post_fp = prompt_fingerprint(self.model.prompts)
            else:
                # ===== bootstrap (batch 0): original structure, update-set inputs =====
                self.model.train()
                load_model_and_optimizer(
                    self.model, self.optimizer, self.model_state, self.optimizer_state)
                self.model.prompts.requires_grad_(True)
                self.optimizer = self._build_prompt_optimizer()

                pre_step_prompt = self.model.prompts.detach().clone()  # initial prompt
                pre_fp = prompt_fingerprint(pre_step_prompt)

                outputs_upd, loss, pre_final_prompt = None, None, None
                for i in range(self.warmup_step):
                    if i == self.warmup_step - 1:
                        pre_final_prompt = self.model.prompts.detach().clone()
                        stat_adapt, reg_adapt = _decomposition_forward(
                            self, x_upd, pre_final_prompt, self.train_info,
                            self.reg_beta, raw_sim_upd)
                    outputs_upd, loss, _, _ = forward_and_adapt(
                        x_upd, self.model, self.optimizer, self.train_info,
                        raw_cls_features=raw_upd, reg_beta=self.reg_beta,
                        raw_sim_matrix=raw_sim_upd)

                delta = (self.model.prompts.detach() - pre_step_prompt).float()
                delta_l2 = float(delta.pow(2).sum().item())
                id_infer_prompt = pre_final_prompt

                if arm_state.arm == "CONTROL":
                    outputs_id = outputs_upd  # last warmup forward, bitwise original
                else:
                    if x_id_native.shape[0] > 0:
                        outputs_id, _ = _forward_cls_and_logits(
                            self, x_id_native, pre_final_prompt)
                    else:
                        outputs_id = None

                self.adapted_prompt_stats = [
                    batch_mean.clone().detach().cpu(),
                    batch_std.clone().detach().cpu(),
                    self.model.prompts.clone().detach().cpu(),
                ]
                final_loss_adapt = loss
                post_fp = prompt_fingerprint(self.model.prompts)
        else:
            # degenerate (update set <= min_samples_for_adapt): inference only
            outputs_id = self._infer_id_without_adaptation(x_id_native)
            id_infer_prompt = self.model.prompts.detach()

        # ---- 3. OOD branch: ORIGINAL (_infer_ood, post-update prompt) ----
        outputs_ood = self._infer_ood(x_ood)

        # ---- 4. merge: ORIGINAL, always native_mask ----
        final_outputs = self._merge_outputs(outputs_id, outputs_ood, native_mask)

        # ---- 5. dimension/alignment assertions ----
        if outputs_id is not None and outputs_id.shape[0] != n_nat:
            raise RuntimeError(
                f"batch {bidx}: outputs_id rows {outputs_id.shape[0]} != native {n_nat}")
        n_ood = x.shape[0] - n_nat
        if outputs_ood is not None and outputs_ood.shape[0] != n_ood:
            raise RuntimeError(
                f"batch {bidx}: outputs_ood rows {outputs_ood.shape[0]} != ood {n_ood}")
        if final_outputs.shape[0] != x.shape[0]:
            raise RuntimeError(f"batch {bidx}: merged rows != batch size")

        # ---- 6. single-sample logit-to-sample alignment (in-run) ----
        if outputs_id is not None and n_nat > 0:
            nat_idx = torch.nonzero(native_mask, as_tuple=False).flatten()
            picks = [int(nat_idx[0]), int(nat_idx[-1])]
            diffs, arg_ok = [], True
            for p in picks:
                single, _ = _forward_cls_and_logits(self, x[p : p + 1], id_infer_prompt)
                j = int((nat_idx == p).nonzero(as_tuple=False)[0])
                row = outputs_id[j].detach()
                d = float((single[0] - row).abs().max().item())
                diffs.append(d)
                arg_ok = arg_ok and bool(single[0].argmax() == row.argmax())
            chk = {"batch": bidx, "branch": "id", "samples": picks,
                   "max_abs_diff": max(diffs), "argmax_equal": arg_ok}
            arm_state.alignment_checks.append(chk)
            if max(diffs) > 1e-4 or not arg_ok:
                raise RuntimeError(f"batch {bidx}: ID alignment failed {chk}")
        if outputs_ood is not None and n_ood > 0:
            ood_idx = torch.nonzero(~native_mask, as_tuple=False).flatten()
            picks = [int(ood_idx[0]), int(ood_idx[-1])]
            diffs, arg_ok = [], True
            post_prompt = self.model.prompts.detach()
            for p in picks:
                single, _ = _forward_cls_and_logits(self, x[p : p + 1], post_prompt)
                j = int((ood_idx == p).nonzero(as_tuple=False)[0])
                row = outputs_ood[j].detach()
                d = float((single[0] - row).abs().max().item())
                diffs.append(d)
                arg_ok = arg_ok and bool(single[0].argmax() == row.argmax())
            chk = {"batch": bidx, "branch": "ood", "samples": picks,
                   "max_abs_diff": max(diffs), "argmax_equal": arg_ok}
            arm_state.alignment_checks.append(chk)
            if max(diffs) > 1e-4 or not arg_ok:
                raise RuntimeError(f"batch {bidx}: OOD alignment failed {chk}")

        arm_state.mask_trace.append({
            "batch": bidx,
            "native": native_mask.detach().cpu().numpy().astype(np.int8),
            "update": update_mask.detach().cpu().numpy().astype(np.int8),
            "true_s": true_s.detach().cpu().numpy().astype(np.int8),
            "scores": ood_scores.detach().cpu().numpy().astype(np.float32),
        })
        arm_state.update_trace.append({
            "batch": bidx,
            "n_native": n_nat, "n_update": n_upd, "n_both": n_both,
            "n_update_only": n_upd - n_both, "n_native_only": n_nat - n_both,
            "loss_raw": float(final_loss_raw),
            "loss_adapt": float(final_loss_adapt),
            "stat_adapt": stat_adapt, "reg_adapt": reg_adapt,
            "delta_l2": delta_l2,
            "delta": delta.detach().cpu().numpy().astype(np.float32) if delta is not None else None,
            "pre_prompt_l2": pre_fp["l2"] if pre_fp else None,
            "post_prompt_l2": post_fp["l2"] if post_fp else None,
        })
        arm_state.batch_idx += 1

        if outputs_id is None and outputs_ood is None:
            return final_outputs
        return (final_outputs, final_loss_raw, final_loss_new, final_loss_adapt, native_mask)

    model.forward = types.MethodType(patched_forward, model)


def preload_probe(combined, stride: int):
    indices = np.arange(0, len(combined), stride)
    imgs, labels, paths = [], [], []
    for i in indices:
        img, lab = combined[int(i)]
        imgs.append(img)
        labels.append(int(lab))
        paths.append(get_sample_path(combined, int(i)))
    return (torch.stack(imgs), np.asarray(labels, dtype=np.int64),
            np.asarray(paths), indices.astype(np.int64))


def run_probe(model, probe_imgs, device, which: str):
    """Inference-only probe under a specified prompt; live-prompt non-mutation asserted."""
    vit = model.model
    if which == "post":
        if model.adapted_prompt_stats is None:
            raise RuntimeError("no adapted prompt; post-probe invalid")
        prompt = model.adapted_prompt_stats[2]
    else:  # pre: prompt state at start of batch (initial prompts at batch 0)
        prompt = (vit.prompts.detach().cpu() if model.adapted_prompt_stats is None
                  else model.adapted_prompt_stats[2])
    live_before = prompt_fingerprint(vit.prompts)
    was_training = vit.training
    orig_param = vit.prompts
    vit.prompts = nn.Parameter(prompt.to(device).clone().float(), requires_grad=False)
    vit.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, probe_imgs.shape[0], 64):
            out = vit(probe_imgs[i : i + 64].to(device))
            parts.append(out.detach().float().cpu().numpy())
    vit.prompts = orig_param
    vit.train(was_training)
    if prompt_fingerprint(vit.prompts) != live_before:
        raise RuntimeError("probe mutated live prompt state")
    logits = np.concatenate(parts)
    return {"logits": logits, "preds": logits.argmax(1),
            "prompt": prompt_fingerprint(prompt),
            "live_before": live_before, "live_after": prompt_fingerprint(vit.prompts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--cell", required=True, choices=["gaussian_noise", "brightness"])
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--smoke_batches", type=int, default=0)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["run_causal_update", "--cfg", args.cfg, "--data_dir", args.data_dir] + (
        args.opts or [])
    cli_args = load_cfg_from_args("causal update doco cell")

    assert cfg.CORRUPTION.TYPE[0] == args.cell
    assert int(cfg.CORRUPTION.SEVERITY[0]) == 5
    assert int(cfg.CORRUPTION.NUM_EX) == 5000 and int(cfg.CORRUPTION.NUM_OOD_SAMPLES) == 5000
    assert int(cfg.TEST.BATCH_SIZE) == 64 and int(cfg.RNG_SEED) == 1

    t0 = time.time()
    base_model = load_model(
        cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions
    ).cuda()
    model = build_adaptation_model(cfg, cli_args, base_model)
    build_t = time.time() - t0
    print(f"[{args.arm}] model built in {build_t:.1f}s", flush=True)

    trace_arm = "CONTROL" if args.arm == "NATIVE" else args.arm
    arm_state = ArmState(trace_arm)
    if args.arm != "NATIVE":
        install_forward_patch(model, arm_state)
    capture = install_capture(model)

    severity = int(cfg.CORRUPTION.SEVERITY[0])
    loader, combined = build_instrumented_loader(cfg, severity, args.cell)

    probe_imgs = probe_labels = probe_paths = probe_indices = None
    positions = set()
    if args.probe:
        t_p = time.time()
        probe_imgs, probe_labels, probe_paths, probe_indices = preload_probe(
            combined, PROBE_STRIDE)
        print(f"[{args.arm}] probe preloaded ({probe_imgs.shape[0]} samples, "
              f"{time.time()-t_p:.1f}s)", flush=True)
        positions = ({args.smoke_batches - 1} if args.smoke_batches
                     else set(PROBE_POSITIONS))

    device = torch.device("cuda")
    model.eval()

    train_info_fp = None
    if getattr(model, "train_info", None) is not None:
        ti = torch.cat([model.train_info[0].float().cpu().flatten(),
                        model.train_info[1].float().cpu().flatten()])
        train_info_fp = {"sha256": sha256_tensor(ti), "l2": float((ti ** 2).sum())}

    logits_all, labels_all, preds_all, idmask_all, updmask_all = [], [], [], [], []
    losses_raw, losses_new, losses_adapt = [], [], []
    paths_all, step_ids = [], []
    probe_records = []

    t0 = time.time()
    step = 0
    with torch.no_grad():
        for imgs, labels, indices in loader:
            imgs = imgs.to(device)
            arm_state.current_labels = labels

            if args.probe and (step in positions):
                rec = run_probe(model, probe_imgs, device, "pre")
                rec["position"], rec["which"] = step, "pre"
                probe_records.append(rec)

            raw_out = model(imgs)
            if isinstance(raw_out, tuple):
                logits = raw_out[0]
                l_raw, l_new, l_adapt = raw_out[1], raw_out[2], raw_out[3]
                id_mask = raw_out[4]
            else:
                logits = raw_out
                l_raw = l_new = l_adapt = torch.tensor(0.0)
                id_mask = None

            if args.arm == "NATIVE" and id_mask is not None:
                arm_state.mask_trace.append({
                    "batch": step,
                    "native": id_mask.detach().cpu().numpy().astype(np.int8),
                    "update": id_mask.detach().cpu().numpy().astype(np.int8),
                    "true_s": ((labels >= 0) & (labels < NUM_CLASSES)).numpy().astype(np.int8),
                    "scores": None,
                })

            logits_all.append(logits.detach().float().cpu().numpy())
            labels_all.append(labels.numpy())
            preds_all.append(logits.argmax(1).detach().cpu().numpy())
            if id_mask is not None:
                idmask_all.append(id_mask.detach().cpu().numpy().astype(np.int8))
                if args.arm != "NATIVE":
                    updmask_all.append(arm_state.mask_trace[-1]["update"])
            losses_raw.append(float(l_raw))
            losses_new.append(float(l_new))
            losses_adapt.append(float(l_adapt))
            idx_np = indices.numpy()
            paths_all.extend(get_sample_path(combined, int(i)) for i in idx_np)
            step_ids.extend([step] * len(idx_np))
            step += 1

            if args.probe and (step - 1) in positions:
                rec = run_probe(model, probe_imgs, device, "post")
                rec["position"], rec["which"] = step - 1, "post"
                probe_records.append(rec)

            if args.smoke_batches and step >= args.smoke_batches:
                break
    run_t = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    print(f"[{args.arm}] stream done in {run_t:.1f}s, peak GPU {peak:.0f} MiB, "
          f"batches={step}", flush=True)

    # ---- saves ----
    raw_arr = np.concatenate(capture["raw_cls"], axis=0)
    comp_parts = [capture["raw_cls"][i] if c is None else c
                  for i, c in enumerate(capture["comp_cls"])]
    comp_arr = np.concatenate(comp_parts)
    labels_cat = np.concatenate(labels_all)
    preds_cat = np.concatenate(preds_all)
    idm_cat = np.concatenate(idmask_all) if idmask_all else np.array([])
    upd_cat = np.concatenate(updmask_all) if updmask_all else np.array([])

    np.savez_compressed(
        out_dir / "cache.npz",
        raw_cls=raw_arr, comp_cls=comp_arr,
        max_cos=np.concatenate(capture["max_cos"]),
        logits=np.concatenate(logits_all), labels=labels_cat, preds=preds_cat,
        id_mask=idm_cat, update_mask=upd_cat,
        losses_raw=np.asarray(losses_raw), losses_new=np.asarray(losses_new),
        losses_adapt=np.asarray(losses_adapt), paths=np.asarray(paths_all),
    )

    with open(out_dir / "meta.jsonl", "w", encoding="utf-8") as f:
        for i in range(len(paths_all)):
            f.write(json.dumps({
                "path": paths_all[i], "label": int(labels_cat[i]),
                "pred": int(preds_cat[i]),
                "id_mask": int(idm_cat[i]) if idm_cat.size else None,
                "update_mask": int(upd_cat[i]) if upd_cat.size else None,
                "corruption": args.cell, "severity": severity,
                "adaptation_step": int(step_ids[i]),
            }) + "\n")

    mt = arm_state.mask_trace
    np.savez_compressed(
        out_dir / "mask_trace.npz",
        batches=np.asarray([m["batch"] for m in mt], dtype=np.int64),
        native=np.stack([m["native"] for m in mt]) if mt else np.array([]),
        update=np.stack([m["update"] for m in mt]) if mt else np.array([]),
        true_s=np.stack([m["true_s"] for m in mt]) if mt else np.array([]),
        scores=(np.stack([m["scores"] for m in mt])
                if mt and mt[0]["scores"] is not None else np.array([])),
    )

    ut = arm_state.update_trace
    deltas = [u["delta"] for u in ut if u["delta"] is not None]
    np.savez_compressed(
        out_dir / "update_trace.npz",
        batches=np.asarray([u["batch"] for u in ut], dtype=np.int64),
        n_native=np.asarray([u["n_native"] for u in ut], dtype=np.int64),
        n_update=np.asarray([u["n_update"] for u in ut], dtype=np.int64),
        n_both=np.asarray([u["n_both"] for u in ut], dtype=np.int64),
        n_update_only=np.asarray([u["n_update_only"] for u in ut], dtype=np.int64),
        n_native_only=np.asarray([u["n_native_only"] for u in ut], dtype=np.int64),
        loss_raw=np.asarray([u["loss_raw"] for u in ut], dtype=np.float64),
        loss_adapt=np.asarray([u["loss_adapt"] for u in ut], dtype=np.float64),
        stat_adapt=np.asarray([u["stat_adapt"] for u in ut], dtype=np.float64),
        reg_adapt=np.asarray([u["reg_adapt"] for u in ut], dtype=np.float64),
        delta_l2=np.asarray([u["delta_l2"] if u["delta_l2"] is not None else np.nan
                             for u in ut], dtype=np.float64),
        deltas=np.stack(deltas) if deltas else np.array([]),
        pre_prompt_l2=np.asarray([u["pre_prompt_l2"] if u["pre_prompt_l2"] is not None
                                  else np.nan for u in ut], dtype=np.float64),
        post_prompt_l2=np.asarray([u["post_prompt_l2"] if u["post_prompt_l2"] is not None
                                   else np.nan for u in ut], dtype=np.float64),
    )

    if probe_records:
        pre_recs = [r for r in probe_records if r["which"] == "pre"]
        post_recs = [r for r in probe_records if r["which"] == "post"]
        np.savez_compressed(
            out_dir / "probe.npz",
            positions=np.asarray([r["position"] for r in post_recs], dtype=np.int64),
            post_logits=np.stack([r["logits"] for r in post_recs]),
            post_preds=np.stack([r["preds"] for r in post_recs]),
            pre_logits=np.stack([r["logits"] for r in pre_recs]),
            pre_preds=np.stack([r["preds"] for r in pre_recs]),
            pre_positions=np.asarray([r["position"] for r in pre_recs], dtype=np.int64),
            probe_labels=probe_labels, probe_paths=probe_paths, probe_indices=probe_indices,
            post_prompt_sha=np.asarray([r["prompt"]["sha256"] for r in post_recs]),
            post_prompt_l2=np.asarray([r["prompt"]["l2"] for r in post_recs], dtype=np.float64),
            pre_prompt_sha=np.asarray([r["prompt"]["sha256"] for r in pre_recs]),
            pre_prompt_l2=np.asarray([r["prompt"]["l2"] for r in pre_recs], dtype=np.float64),
            live_before_sha=np.asarray([r["live_before"]["sha256"] for r in probe_records]),
            live_after_sha=np.asarray([r["live_after"]["sha256"] for r in probe_records]),
        )

    state = state_fingerprint(model)
    (out_dir / "state.json").write_text(json.dumps({
        "arm": args.arm, "cell": args.cell, "state": state,
        "train_info": train_info_fp,
        "build_s": build_t, "run_s": run_t, "peak_mib": peak, "batches": step,
        "probe": bool(args.probe),
        "probe_positions": sorted(positions) if args.probe else [],
        "alignment_checks": arm_state.alignment_checks if args.arm != "NATIVE" else [],
        "num_ex": int(cfg.CORRUPTION.NUM_EX), "num_ood": int(cfg.CORRUPTION.NUM_OOD_SAMPLES),
        "seed": int(cfg.RNG_SEED), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
    }, indent=2), encoding="utf-8")
    print(f"[{args.arm}] done -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

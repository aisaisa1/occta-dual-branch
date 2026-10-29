"""Oracle-routing diagnostic runner (Readout A + Readout B).

Wraps the passive instrumentation of research_integration/code/run_doco_instrumented.py
and monkey-patches ONLY the mask-selection boundary

    method.doco.DOCO._predict_id_mask(self, ood_scores, device)

so that the native score pool + KMeans execute unchanged and their output mask is
combined with the true shifted-known mask according to the frozen arm rule:

    A1 : mask := true_S
    A2a: mask := native | true_S
    A2b: mask := native & true_S
    A0 : mask := native            (inert patch, equivalence control)

Target labels enter ONLY this mask construction. Original imagenet/ files are never
modified. Readout B probes re-infer a fixed sample set through PromptViT.forward
under no_grad with the arm's saved prompt, restoring all state afterwards.

Usage:
  python run_oracle_arm.py --arm A1 --cell gaussian_noise \
      --data_dir D:\\datasets\\DOCO --out_dir <dir> --probe \
      --cfg <repo>/imagenet/cfgs/ood_doco.yaml \
      CORRUPTION.TYPE "['gaussian_noise']" CORRUPTION.SEVERITY "[5]" RNG_SEED 1
"""
import argparse
import hashlib
import json
import os
import sys
import time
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
from method import doco as doco_mod  # noqa: E402
from run_doco_instrumented import (  # noqa: E402
    build_instrumented_loader,
    get_sample_path,
    install_capture,
    state_fingerprint,
)

NUM_CLASSES = 1000
PROBE_STRIDE = 16
PROBE_POSITIONS = (0, 38, 77, 116, 155)
VALID_ARMS = ("A0", "A1", "A2a", "A2b")


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()


def prompt_fingerprint(p: torch.Tensor):
    pf = p.detach().float()
    return {
        "l2": float((pf ** 2).sum().item()),
        "sum": float(pf.sum().item()),
        "sha256": sha256_tensor(p),
    }


class ArmState:
    def __init__(self, arm: str):
        self.arm = arm
        self.current_labels = None
        self.batch_idx = 0
        self.mask_trace = []


def install_mask_patch(arm_state: ArmState):
    """Patch ONLY _predict_id_mask; original executes first (pool + KMeans)."""
    orig = doco_mod.DOCO._predict_id_mask

    def patched(self, ood_scores, device):
        native = orig(self, ood_scores, device)
        labels = arm_state.current_labels
        if labels is None:
            raise RuntimeError("runner did not thread current-batch labels")
        if labels.shape[0] != ood_scores.shape[0]:
            raise RuntimeError("label/score batch misalignment")
        true_s = ((labels >= 0) & (labels < NUM_CLASSES)).to(device)
        arm = arm_state.arm
        if arm == "A1":
            final = true_s
        elif arm == "A2a":
            final = native | true_s
        elif arm == "A2b":
            final = native & true_s
        else:
            final = native
        arm_state.mask_trace.append(
            {
                "batch": arm_state.batch_idx,
                "native": native.detach().cpu().numpy().astype(np.int8),
                "final": final.detach().cpu().numpy().astype(np.int8),
                "true_s": true_s.detach().cpu().numpy().astype(np.int8),
                "scores": ood_scores.detach().cpu().numpy().astype(np.float32),
            }
        )
        arm_state.batch_idx += 1
        return final

    doco_mod.DOCO._predict_id_mask = patched
    return orig


def preload_probe(combined, stride: int):
    indices = np.arange(0, len(combined), stride)
    imgs, labels, paths = [], [], []
    for i in indices:
        img, lab = combined[int(i)]
        imgs.append(img)
        labels.append(int(lab))
        paths.append(get_sample_path(combined, int(i)))
    return (
        torch.stack(imgs),
        np.asarray(labels, dtype=np.int64),
        np.asarray(paths),
        indices.astype(np.int64),
    )


def run_probe(model, probe_imgs, device):
    """Readout B: inference-only pass of all probe samples with the saved prompt.

    Loads adapted_prompt_stats[2] into PromptViT, runs PromptViT.forward under
    no_grad, then restores the exact previous Parameter object and train flag.
    No optimizer, no DOCO.forward, no mask logic, no persistent-state mutation.
    """
    vit = model.model
    if model.adapted_prompt_stats is None:
        raise RuntimeError("no adapted prompt yet; probe invalid at this position")
    saved = model.adapted_prompt_stats[2]
    live_before = prompt_fingerprint(vit.prompts)
    was_training = vit.training
    orig_param = vit.prompts
    vit.prompts = nn.Parameter(saved.to(device).clone().float(), requires_grad=False)
    vit.eval()
    logits_parts, pred_parts = [], []
    with torch.no_grad():
        for i in range(0, probe_imgs.shape[0], 64):
            x = probe_imgs[i : i + 64].to(device)
            out = vit(x)
            logits_parts.append(out.detach().float().cpu().numpy())
            pred_parts.append(out.argmax(1).detach().cpu().numpy())
    vit.prompts = orig_param
    vit.train(was_training)
    live_after = prompt_fingerprint(vit.prompts)
    if live_before != live_after:
        raise RuntimeError("probe mutated live prompt state")
    return {
        "logits": np.concatenate(logits_parts),
        "preds": np.concatenate(pred_parts),
        "probe_prompt": prompt_fingerprint(saved),
        "live_prompt_before": live_before,
        "live_prompt_after": live_after,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=VALID_ARMS)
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

    sys.argv = [
        "run_oracle_arm",
        "--cfg", args.cfg,
        "--data_dir", args.data_dir,
    ] + (args.opts or [])
    cli_args = load_cfg_from_args("oracle diagnostic doco cell")

    assert cfg.CORRUPTION.TYPE[0] == args.cell, (
        f"cell mismatch: cfg={cfg.CORRUPTION.TYPE[0]} vs --cell={args.cell}"
    )
    assert int(cfg.CORRUPTION.SEVERITY[0]) == 5
    assert int(cfg.CORRUPTION.NUM_EX) == 5000 and int(cfg.CORRUPTION.NUM_OOD_SAMPLES) == 5000
    assert int(cfg.TEST.BATCH_SIZE) == 64 and int(cfg.RNG_SEED) == 1

    t0 = time.time()
    base_model = load_model(
        cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions
    ).cuda()
    model = build_adaptation_model(cfg, cli_args, base_model)
    build_t = time.time() - t0
    print(f"[oracle:{args.arm}] model built in {build_t:.1f}s", flush=True)

    arm_state = ArmState(args.arm)
    install_mask_patch(arm_state)
    capture = install_capture(model)

    severity = int(cfg.CORRUPTION.SEVERITY[0])
    loader, combined = build_instrumented_loader(cfg, severity, args.cell)

    probe_imgs = probe_labels = probe_paths = probe_indices = None
    if args.probe:
        t_p = time.time()
        probe_imgs, probe_labels, probe_paths, probe_indices = preload_probe(
            combined, PROBE_STRIDE
        )
        print(f"[oracle:{args.arm}] probe set preloaded "
              f"({probe_imgs.shape[0]} samples, {time.time()-t_p:.1f}s)", flush=True)
        positions = (args.smoke_batches - 1,) if args.smoke_batches else PROBE_POSITIONS
        positions = set(int(p) for p in positions)
    else:
        positions = set()

    device = torch.device("cuda")
    model.eval()

    train_info_fp = None
    if getattr(model, "train_info", None) is not None:
        ti = torch.cat([model.train_info[0].float().cpu().flatten(),
                        model.train_info[1].float().cpu().flatten()])
        train_info_fp = {"sha256": sha256_tensor(ti), "l2": float((ti ** 2).sum())}

    logits_all, labels_all, preds_all, idmask_all = [], [], [], []
    losses_raw, losses_new, losses_adapt = [], [], []
    paths_all, step_ids = [], []
    probe_records = []

    t0 = time.time()
    step = 0
    with torch.no_grad():
        for imgs, labels, indices in loader:
            imgs = imgs.to(device)
            arm_state.current_labels = labels
            raw_out = model(imgs)
            if isinstance(raw_out, tuple):
                logits = raw_out[0]
                l_raw, l_new, l_adapt = raw_out[1], raw_out[2], raw_out[3]
                id_mask = raw_out[4]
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

            if args.probe and (step - 1) in positions:
                rec = run_probe(model, probe_imgs, device)
                rec["position_after_batch"] = step - 1
                probe_records.append(rec)
                print(f"[oracle:{args.arm}] probe at batch {step-1}", flush=True)

            if args.smoke_batches and step >= args.smoke_batches:
                break
    run_t = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    print(f"[oracle:{args.arm}] stream done in {run_t:.1f}s, peak GPU {peak:.0f} MiB, "
          f"batches={step}", flush=True)

    # ---- saves (same schema as gateD/p2 controls) ----
    raw_arr = np.concatenate(capture["raw_cls"], axis=0)
    comp_parts = []
    for i, c in enumerate(capture["comp_cls"]):
        comp_parts.append(capture["raw_cls"][i] if c is None else c)
    comp_arr = np.concatenate(comp_parts, axis=0)
    labels_cat = np.concatenate(labels_all)
    preds_cat = np.concatenate(preds_all)
    idm_cat = np.concatenate(idmask_all) if idmask_all else np.array([])

    np.savez_compressed(
        out_dir / "cache.npz",
        raw_cls=raw_arr,
        comp_cls=comp_arr,
        max_cos=np.concatenate(capture["max_cos"]),
        logits=np.concatenate(logits_all),
        labels=labels_cat,
        preds=preds_cat,
        id_mask=idm_cat,
        losses_raw=np.asarray(losses_raw),
        losses_new=np.asarray(losses_new),
        losses_adapt=np.asarray(losses_adapt),
        paths=np.asarray(paths_all),
    )

    with open(out_dir / "meta.jsonl", "w", encoding="utf-8") as f:
        for i in range(len(paths_all)):
            rec = {
                "path": paths_all[i],
                "label": int(labels_cat[i]),
                "pred": int(preds_cat[i]),
                "id_mask": int(idm_cat[i]) if idm_cat.size else None,
                "corruption": args.cell,
                "severity": severity,
                "adaptation_step": int(step_ids[i]),
            }
            f.write(json.dumps(rec) + "\n")

    np.savez_compressed(
        out_dir / "mask_trace.npz",
        batches=np.asarray([m["batch"] for m in arm_state.mask_trace], dtype=np.int64),
        native=np.stack([m["native"] for m in arm_state.mask_trace]) if arm_state.mask_trace else np.array([]),
        final=np.stack([m["final"] for m in arm_state.mask_trace]) if arm_state.mask_trace else np.array([]),
        true_s=np.stack([m["true_s"] for m in arm_state.mask_trace]) if arm_state.mask_trace else np.array([]),
        scores=np.stack([m["scores"] for m in arm_state.mask_trace]) if arm_state.mask_trace else np.array([]),
    )

    if probe_records:
        np.savez_compressed(
            out_dir / "probe.npz",
            positions=np.asarray([r["position_after_batch"] for r in probe_records], dtype=np.int64),
            logits=np.stack([r["logits"] for r in probe_records]),
            preds=np.stack([r["preds"] for r in probe_records]),
            probe_labels=probe_labels,
            probe_paths=probe_paths,
            probe_indices=probe_indices,
            probe_prompt_sha=np.asarray([r["probe_prompt"]["sha256"] for r in probe_records]),
            probe_prompt_l2=np.asarray([r["probe_prompt"]["l2"] for r in probe_records], dtype=np.float64),
            live_before_sha=np.asarray([r["live_prompt_before"]["sha256"] for r in probe_records]),
            live_after_sha=np.asarray([r["live_prompt_after"]["sha256"] for r in probe_records]),
        )

    state = state_fingerprint(model)
    (out_dir / "state.json").write_text(
        json.dumps(
            {
                "arm": args.arm,
                "cell": args.cell,
                "state": state,
                "train_info": train_info_fp,
                "build_s": build_t,
                "run_s": run_t,
                "peak_mib": peak,
                "batches": step,
                "probe": bool(args.probe),
                "probe_positions": sorted(positions) if args.probe else [],
                "num_ex": int(cfg.CORRUPTION.NUM_EX),
                "num_ood": int(cfg.CORRUPTION.NUM_OOD_SAMPLES),
                "seed": int(cfg.RNG_SEED),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[oracle:{args.arm}] done -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

"""Minimal GPU parity smoke for isolated pre-update score capture.

This is intentionally separate from the D1 runner. It builds a plain native
DOCO model and an instrumented native DOCO model, then replays three identical
batches. The instrumented instance only records tensors/state; it does not
replace native routing or adaptation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import importlib.util
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
AUDIT = REPO / "research_integration" / "continual_routing_audit"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(AUDIT))
if importlib.util.find_spec("iopath") is None:
    sys.path.append(
        r"C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\Lib\site-packages"
    )


def fifo_digest(values):
    """Deterministic SHA-256 digest of an exact FIFO state as little-endian float32 bytes."""
    array = np.asarray(values, dtype="<f4").reshape(-1)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def snapshot_prompted_tokens(out, pending):
    """Record prompted tokens immediately after the routing-time forward call."""
    pending["prompted_tokens"] = out.detach().float().cpu().numpy().copy()


def install_capture(doco_model, stream_id, domain_id):
    import torch
    from sklearn.cluster import KMeans

    capture = {"batches": [], "pending": None, "batch_number": 0}
    native_model = doco_model.model
    orig_raw = native_model.forward_raw_features
    orig_prompted = native_model.forward_features
    orig_routing = doco_model._compute_routing_features
    orig_predict = doco_model._predict_id_mask

    def wrapped_raw(x):
        out = orig_raw(x)
        pending = capture["pending"]
        if pending is not None:
            pending["raw_tokens"] = out.detach().float().cpu().numpy()
        return out

    def wrapped_prompted(x):
        pending = capture["pending"]
        capture_guard = (
            pending is not None
            and pending.get("in_routing_forward")
            and pending.get("routing_input_ptr") == x.data_ptr()
        )
        out = orig_prompted(x)
        if capture_guard:
            snapshot_prompted_tokens(out, pending)
        return out

    def wrapped_routing(x):
        pending_prompted = capture["pending"] is not None and capture["pending"].get("in_routing_forward")
        if pending_prompted:
            raise RuntimeError("nested native routing forward is not supported")
        pending = {
            "batch_number": capture["batch_number"],
            "stream_id": stream_id,
            "domain_id": domain_id,
            "n": int(x.shape[0]),
            "in_routing_forward": True,
            "routing_input_ptr": x.data_ptr(),
        }
        capture["pending"] = pending
        raw_cls, max_cos = orig_routing(x)
        pending = capture["pending"]
        pending.pop("in_routing_forward", None)
        pending.pop("routing_input_ptr", None)
        pending["raw_cls"] = raw_cls.detach().float().cpu().numpy()
        pending["max_cos"] = max_cos.detach().float().cpu().numpy()
        pending["ood_score"] = ((1 - max_cos) * 100).detach().float().cpu().numpy()
        pending["head_weight"] = native_model.vit.head.weight.detach().float().cpu().numpy()
        raw_tokens = pending.get("raw_tokens")
        prompted_tokens = pending.get("prompted_tokens")
        expected_source = "prompted" if prompted_tokens is not None else "raw"
        routed_tokens = prompted_tokens if prompted_tokens is not None else raw_tokens
        if raw_tokens is None or routed_tokens is None:
            raise RuntimeError("routing-time feature capture is incomplete")
        if pending["batch_number"] > 0 and prompted_tokens is None:
            raise RuntimeError("post-adaptation routing did not capture prompted tokens")
        pending["routing_feature_source"] = np.asarray(expected_source)
        pending["raw_routing_cls"] = raw_tokens[:, 0, :]
        pending["routed_cls"] = routed_tokens[:, 0, :]
        with torch.no_grad():
            raw_logits = native_model.vit.forward_head(torch.from_numpy(raw_tokens).cuda())
            routed_logits = native_model.vit.forward_head(torch.from_numpy(routed_tokens).cuda())
        pending["pre_raw_logits"] = raw_logits.detach().float().cpu().numpy()
        pending["pre_routed_logits"] = routed_logits.detach().float().cpu().numpy()
        return raw_cls, max_cos

    def wrapped_predict(scores, device):
        before = list(doco_model.ood_scores_pool)
        result = orig_predict(scores, device)
        pending = capture["pending"]
        pending["id_mask"] = result.detach().cpu().numpy().astype(np.int8)
        pending["fifo_before"] = np.asarray(before, dtype=np.float32)
        pending["fifo_after"] = np.asarray(list(doco_model.ood_scores_pool), dtype=np.float32)
        pending["fifo_before_sha256"] = np.asarray(fifo_digest(pending["fifo_before"]))
        pending["fifo_after_sha256"] = np.asarray(fifo_digest(pending["fifo_after"]))
        pool = pending["fifo_after"].reshape(-1, 1)
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(pool)
        pending["cluster_centers"] = km.cluster_centers_.ravel().astype(np.float32)
        pending["id_cluster"] = int(np.argmin(pending["cluster_centers"]))
        return result

    native_model.forward_raw_features = wrapped_raw
    native_model.forward_features = wrapped_prompted
    doco_model._compute_routing_features = wrapped_routing
    doco_model._predict_id_mask = wrapped_predict

    def attach_metadata(indices, paths, labels):
        pending = capture["pending"]
        if pending is None:
            raise RuntimeError("no pending captured batch")
        pending["sample_indices"] = np.asarray(indices, dtype=np.int64)
        pending["sample_paths"] = np.asarray(paths)
        pending["labels"] = np.asarray(labels, dtype=np.int64)
        pending["batch_number"] = np.asarray(capture["batch_number"], dtype=np.int64)
        pending["stream_id_scalar"] = np.asarray(stream_id)
        pending["domain_id_scalar"] = np.asarray(domain_id)
        capture["batches"].append(pending)
        capture["pending"] = None
        capture["batch_number"] += 1

    capture["attach_metadata"] = attach_metadata
    return capture


def collect_three_batches(loader, combined):
    from continual_common import get_sample_path
    batches = []
    for step, (images, labels, indices) in enumerate(loader):
        if step >= 3:
            break
        paths = [get_sample_path(combined, int(i)) for i in indices.numpy()]
        batches.append({"images": images, "labels": labels.numpy(),
                        "indices": indices.numpy(), "paths": np.asarray(paths)})
    if len(batches) != 3:
        raise RuntimeError("smoke loader produced fewer than three batches")
    return batches


def run_three_batches(model, batches, capture=None):
    import torch

    outputs = []
    model.eval()
    with torch.no_grad():
        for batch in batches:
            images = batch["images"].cuda()
            out = model(images)
            logits, id_mask = out[0], out[4]
            if capture is not None:
                capture["attach_metadata"](batch["indices"], batch["paths"], batch["labels"])
            outputs.append({"logits": logits.detach().float().cpu().numpy(),
                            "id_mask": id_mask.detach().cpu().numpy().astype(np.int8),
                            "labels": batch["labels"], "indices": batch["indices"],
                            "paths": batch["paths"]})
    return outputs


def save_capture(capture, output):
    output.mkdir(parents=True, exist_ok=True)
    for i, batch in enumerate(capture["batches"]):
        arrays = {k: v for k, v in batch.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(output / ("batch_%02d.npz" % i), **arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=0)
    parser.add_argument("--stream-id", default="imagenet_c__places365__sev5")
    parser.add_argument("--domain-id", default="gaussian_noise__sev5")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if (args.output_dir / "parity.json").exists():
        raise SystemExit("refusing to overwrite existing parity.json; choose a new output directory")
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        raise SystemExit("CUDA_VISIBLE_DEVICES must expose one GPU for this smoke")
    import torch
    import continual_config as CC
    from continual_common import build_native_model, build_path_loader, load_cfg

    torch.manual_seed(1)
    stream = {
        "benchmark": "imagenet_c", "ood_dataset": "places365", "severity": 5,
        "corruptions": ["gaussian_noise", "shot_noise", "impulse_noise"],
    }
    opts = CC.base_opts(stream["benchmark"], stream["ood_dataset"], stream["severity"],
                        stream["corruptions"], 5000, 5000)
    cfg, cli_args = load_cfg(opts, args.output_dir)
    loader, combined = build_path_loader(cfg, 5, "gaussian_noise",
                                         num_workers=args.max_workers)
    batches = collect_three_batches(loader, combined)

    torch.manual_seed(1)
    plain, plain_build_s = build_native_model(cfg, cli_args)
    plain_outputs = run_three_batches(plain, batches)
    del plain
    torch.cuda.empty_cache()

    torch.manual_seed(1)
    instrumented, capture_build_s = build_native_model(cfg, cli_args)
    capture = install_capture(instrumented, args.stream_id, args.domain_id)
    captured_outputs = run_three_batches(instrumented, batches, capture)

    mask_equal = all(np.array_equal(a["id_mask"], b["id_mask"])
                     for a, b in zip(plain_outputs, captured_outputs))
    max_logit_abs = max(float(np.max(np.abs(a["logits"] - b["logits"])))
                        for a, b in zip(plain_outputs, captured_outputs))
    sample_equal = all(np.array_equal(a["indices"], b["indices"])
                       for a, b in zip(plain_outputs, captured_outputs))
    save_capture(capture, args.output_dir / "capture")
    report = {
        "status": "PASS" if mask_equal and sample_equal and max_logit_abs == 0.0 else "FAIL",
        "mask_exact": mask_equal, "sample_order_exact": sample_equal,
        "max_logit_abs_diff": max_logit_abs,
        "logit_diff_exact_zero": max_logit_abs == 0.0,
        "plain_build_s": plain_build_s, "capture_build_s": capture_build_s,
        "stream_id": args.stream_id, "domain_id": args.domain_id,
        "n_batches": len(capture["batches"]),
        "n_samples": int(sum(len(x["labels"]) for x in capture["batches"])),
        "fifo_digest": "SHA-256 over contiguous little-endian float32 bytes",
        "prompted_tokens_snapshot": "captured inside wrapped forward_features only while native routing is active; batch 0 uses raw routing by native design",
        "prompted_tokens_required_after_adaptation": True,
        "routing_feature_source_by_batch": [
            str(np.asarray(x["routing_feature_source"]).item()) for x in capture["batches"]
        ],
        "score_readouts": {
            "cosine_native": "native max_cos-derived ood_score",
            "raw_euclidean": "raw_routing_cls versus head_weight",
            "maxlogit": "pre_routed_logits (pre-update prompted readout)",
            "energy": "pre_routed_logits (pre-update prompted readout)",
        },
        "baseline_untouched": True,
        "capture_contract": "instance wrappers only; native routing/adaptation untouched",
    }
    (args.output_dir / "parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

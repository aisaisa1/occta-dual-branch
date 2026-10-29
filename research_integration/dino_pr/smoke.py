"""Deferred three-batch GPU smoke, NOT a benchmark or a D0 certification.

Never run during S3. All files/weights are explicit local inputs. No downloader.
The only adapting algorithm executed is the original imagenet/method/doco.py.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

from .artifacts import REPO_ROOT, read_json, sha256_file, verify_file

HERE = Path(__file__).resolve().parent
BASELINE_FILES = [REPO_ROOT / p for p in (
    "imagenet/method/doco.py", "imagenet/method/vpt.py", "imagenet/octta_data.py",
    "imagenet/cfgs/ood_doco.yaml", "imagenet/robustbench/data/imagenet_class_to_id_map.json",
)]


def output_path(value):
    path = Path(value).resolve()
    if HERE not in path.parents or path.exists():
        raise ValueError("Output must be a NEW directory underneath research_integration/dino_pr/")
    return path


def native_reference_response(path, normalized_images):
    """Optional matched prompt-response comparator from local native ViT weights."""
    import torch
    import timm
    from .diagnostics import prompt_response
    from .loading import import_native_doco
    from .preprocessing import IMAGENET_MEAN, IMAGENET_STD

    path = Path(path).resolve()
    spec = read_json(path)
    if spec.get("architecture") != "vit_base_patch16_224":
        raise ValueError("Native reference must be vit_base_patch16_224")
    weights = verify_file(spec["checkpoint"], path.parent)
    # Construction must not perturb DINO's CPU/CUDA RNG timeline.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1)
        vit = timm.create_model("vit_base_patch16_224", pretrained=False)
        if weights.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(weights), device="cpu")
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        vit.load_state_dict(state, strict=True)
        del state
        model = import_native_doco().PromptViT(vit, 8)
        model.requires_grad_(False)
        model.prompts.requires_grad_(True)
        model.cuda().eval()
        mean = normalized_images.new_tensor(IMAGENET_MEAN)[None, :, None, None]
        std = normalized_images.new_tensor(IMAGENET_STD)[None, :, None, None]
        # Native target inputs are [0,1], without Normalize. Use same pixels.
        result = prompt_response(model, normalized_images * std + mean)
        result["checkpoint_sha256"] = sha256_file(weights)
        del model, vit
    return result


def run_once(args):
    import torch
    from torch.utils.data import DataLoader
    from .diagnostics import check_raw_head_parity, prompt_response
    from .inputs import ManifestImages, check_smoke_size, check_source_disjoint
    from .loading import build_native_doco, load_local_model
    from .source import compute_source_statistics

    torch.manual_seed(1)
    model, evidence = load_local_model(args.manifest)
    model.cuda().eval()
    source_ds = ManifestImages(args.source_candidates, source=True)
    smoke_ds = ManifestImages(args.smoke_batches)
    check_smoke_size(smoke_ds)
    check_source_disjoint(source_ds, smoke_ds)
    # Isolate DataLoader base-seed draws from native CPU RNG; no S3 loader state.
    source_loader = DataLoader(source_ds, batch_size=64, shuffle=False, num_workers=0,
                               generator=torch.Generator().manual_seed(1))
    info, selected = compute_source_statistics(model, source_loader, count=300)
    loader = DataLoader(smoke_ds, batch_size=64, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(1))
    first_images, _ = next(iter(loader))
    first_images = first_images.cuda()
    parity = check_raw_head_parity(model, first_images[:2])
    response = prompt_response(model, first_images[:2])
    layer_scales = {name: {"min": float(p.min()), "max": float(p.max()), "mean_abs": float(p.abs().mean())}
                    for name, p in model.backbone.named_parameters() if name.endswith(".gamma")}
    if response["prompt_gradient_norm"] <= 0 or response["response_rms_per_unit_prompt"] <= 0:
        raise ValueError("Prompt has no measured influence on pretrained features")
    comparison = {"status": "PENDING_NATIVE_REFERENCE"}
    if args.native_manifest:
        native = native_reference_response(args.native_manifest, first_images[:2])
        denominator = native["response_rms_per_unit_prompt"]
        comparison = {"status": "MEASURED_NOT_AN_ADAPTATION_VERDICT", "native": native,
                      "response_ratio": response["response_rms_per_unit_prompt"] / denominator if denominator else None}
    del first_images
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    doco = build_native_doco(model, info)
    counts = {"bootstrap": 0, "refine": 0}
    for label, method in (("bootstrap", "_bootstrap_new_prompt"), ("refine", "_refine_existing_prompt")):
        original = getattr(doco, method)

        def counted(*a, _label=label, _original=original, **kw):
            counts[_label] += 1
            return _original(*a, **kw)

        setattr(doco, method, counted)
    gradients = []
    original_builder = doco._build_prompt_optimizer

    def observe_optimizer():
        # Native rebuilds the Parameter per update; attach to that current leaf.
        def observe(gradient):
            if not torch.isfinite(gradient).all():
                raise ValueError("Nonfinite native prompt gradient")
            gradients.append(float(gradient.norm()))
        doco.model.prompts.register_hook(observe)
        return original_builder()

    doco._build_prompt_optimizer = observe_optimizer
    logits, masks, telemetry = [], [], []
    for index, (images, _) in enumerate(loader):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            # DOCO re-enables grad inside its original forward_and_adapt.
            output = doco(images.cuda())
        torch.cuda.synchronize()
        if not torch.isfinite(output[0]).all():
            raise ValueError("Nonfinite native merged logits")
        logits.append(output[0].cpu())
        masks.append(output[4].cpu())
        telemetry.append({"batch": index, "seconds": time.perf_counter() - start,
                          "accepted": int(output[4].sum()), "pool_length": len(doco.ood_scores_pool)})
    if counts["bootstrap"] != 1 or doco.adapted_prompt_stats is None:
        raise ValueError("Smoke did not exercise exactly one native bootstrap")
    if not gradients or max(gradients) == 0:
        raise ValueError("No nonzero prompt gradients observed during native compensation")
    for name, value in model.state_dict().items():
        if name != "prompts" and not torch.equal(value, doco.model_state[name]):
            raise ValueError(f"Frozen backbone/head changed: {name}")
    if any(not torch.equal(a, b) for a, b in zip(doco.train_info, info)):
        raise ValueError("Source reference statistics changed during adaptation")
    if any(p.grad is not None for p in model.vit.parameters()):
        raise ValueError("Frozen parameter received a gradient")
    report = {"evidence": evidence, "source": selected, "raw_head_parity": parity,
              "prompt_response": response, "native_comparison": comparison, "trained_layer_scales": layer_scales,
              "counts": counts, "prompt_gradient_norms": gradients, "batches": telemetry,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
              "source_space": "1536-D raw classifier input; fixed after initialization"}
    report["memory_gate_passed"] = report["peak_reserved_mib"] <= 11 * 1024
    arrays = {"logits": torch.cat(logits), "id_mask": torch.cat(masks),
              "saved_prompt": doco.adapted_prompt_stats[2].clone(), "source_std": info[0], "source_mean": info[1]}
    del doco, model
    gc.collect()
    torch.cuda.empty_cache()
    return report, arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-s3", action="store_true", help="Explicitly acknowledge S3 has finished")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-candidates", required=True)
    parser.add_argument("--smoke-batches", required=True)
    parser.add_argument("--native-manifest", help="Optional local native checkpoint for G-P comparison")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if not args.after_s3:
        parser.error("STOP: GPU smoke is deferred until S3 has finished; require --after-s3")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.dont_write_bytecode = True
    import torch
    from .artifacts import verify_manifest
    verify_manifest(args.manifest)  # block missing files before touching CUDA
    output = output_path(args.output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("This deferred smoke requires CUDA; use unittest for CPU verification")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    before = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in BASELINE_FILES}
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "STARTED", "scope": "D0 three-batch smoke, not benchmark", "torch": torch.__version__,
              "s3_finished_acknowledged": True, "manifest_sha256": sha256_file(args.manifest),
              "source_manifest_sha256": sha256_file(args.source_candidates),
              "smoke_manifest_sha256": sha256_file(args.smoke_batches), "baseline_before": before}
    try:
        first, tensors = run_once(args)
        report["runs"] = [first]
        if not first["memory_gate_passed"]:
            raise ValueError("Observed smoke exceeds the 11 GiB reserved-memory gate")
        # Observation wrappers form cycles with native bound methods. Release them
        # before constructing the repeat, not midway through its source fitting.
        gc.collect()
        torch.cuda.empty_cache()
        second, repeated = run_once(args)
        report["runs"].append(second)
        if not second["memory_gate_passed"]:
            raise ValueError("Repeat exceeds the reserved-memory gate")
        if any(not torch.equal(tensors[key], repeated[key]) for key in tensors):
            raise ValueError("Two-run determinism failed (logits/masks/prompt/source stats)")
        torch.save(tensors, output / "smoke_tensors.pt")
        pending = ["clean top-1 under matched evaluation protocol", "paired ViT/DINO continual pilot"]
        if not args.native_manifest:
            pending.append("G-P paired native ViT prompt-response comparator")
        report.update(status="SMOKE_PASSED_D0_STILL_PARTIAL", exact_repeat=True, pending=pending)
    except Exception as exc:
        report.update(status="FAILED", error=repr(exc))
        raise
    finally:
        report["baseline_after"] = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in BASELINE_FILES}
        report["baseline_unchanged"] = report["baseline_after"] == before
        (output / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["baseline_unchanged"]:
        raise RuntimeError("Baseline checksum changed during smoke")
    print(json.dumps({"status": report["status"], "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

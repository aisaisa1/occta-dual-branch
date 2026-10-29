"""CPU artifact preflight. Optional strict CPU loading/data checks, NEVER CUDA."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .artifacts import REPO_ROOT, sha256_file, verify_manifest


def native_metadata_check(python, data_root, smoke):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    script = Path(__file__).with_name("native_metadata.py")
    output = subprocess.check_output([str(python), "-B", str(script), "--data-root", str(data_root)],
                                     cwd=REPO_ROOT / "imagenet", env=env, text=True, encoding="utf-8", timeout=120)
    markers = [line for line in output.splitlines() if line.startswith("D0_NATIVE_METADATA=")]
    if len(markers) != 1:
        raise ValueError("Native metadata subprocess did not return one reference result")
    reference = json.loads(markers[-1].split("=", 1)[1])
    actual = [{"combined_index": r["combined_index"], "path": r["path"], "label": r["label"]} for r in smoke.samples]
    if reference.pop("rows") != actual:
        raise ValueError("Smoke index/path/label prefix differs from native environment metadata")
    return {**reference, "all_192_rows_exact": True, "status": "PASS"}


def check_inputs(source_path, smoke_path, decode=False):
    from .inputs import ManifestImages, check_smoke_size, check_source_disjoint
    source, smoke = ManifestImages(source_path, source=True), ManifestImages(smoke_path)
    check_smoke_size(smoke)
    check_source_disjoint(source, smoke)
    if len(source) < 300:
        raise ValueError("Source candidate list cannot supply 300 accepted images")
    digest_count = 0
    for row in smoke.samples:
        if row.get("sha256"):
            if sha256_file(row["path"]) != row["sha256"]:
                raise ValueError(f"Smoke image digest mismatch: {row['sample_id']}")
            digest_count += 1
    decoded = 0
    if decode:
        import torch
        torch.set_num_threads(1)
        for dataset in (source, smoke):
            for image, _ in dataset:
                if image.shape != (3, 224, 224) or not torch.isfinite(image).all():
                    raise ValueError("Preprocessed image is not finite RGB 224")
                decoded += 1
    return {"source_candidates": len(source), "smoke_samples": len(smoke), "disjoint": True,
            "smoke_image_digests_verified": digest_count, "images_decoded_preprocessed": decoded,
            "source_manifest_sha256": sha256_file(source_path), "smoke_manifest_sha256": sha256_file(smoke_path)}, smoke


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-candidates")
    parser.add_argument("--smoke-batches")
    parser.add_argument("--decode-images", action="store_true")
    parser.add_argument("--load-model-cpu", action="store_true")
    parser.add_argument("--native-python", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--report", type=Path, help="Optional NEW report file under dino_pr only")
    args = parser.parse_args(argv)
    if bool(args.source_candidates) != bool(args.smoke_batches):
        parser.error("Source and smoke manifests must be supplied together")
    if args.decode_images and not args.smoke_batches:
        parser.error("--decode-images requires source and smoke manifests")
    if args.native_python and (not args.smoke_batches or not args.data_root):
        parser.error("--native-python requires manifests and --data-root")
    if args.report:
        report = args.report.resolve()
        if Path(__file__).resolve().parent not in report.parents or report.exists():
            parser.error("Report must be a NEW file under dino_pr")
    result = {"status": "BLOCKED", "gpu_used": False, "model_forward_executed": False}
    try:
        _, paths, checkout, mapping = verify_manifest(args.manifest)
        result.update(paths={k: str(v) for k, v in paths.items()}, checkout=str(checkout), mapping=mapping)
        if args.source_candidates:
            result["inputs"], smoke = check_inputs(args.source_candidates, args.smoke_batches, args.decode_images)
        if args.native_python:
            result["native_order"] = native_metadata_check(args.native_python, args.data_root, smoke)
        if args.load_model_cpu:
            import torch
            from .loading import load_local_model
            torch.set_num_threads(1)
            sys.dont_write_bytecode = True
            model, _ = load_local_model(args.manifest)
            if any(p.device.type != "cpu" for p in model.parameters()):
                raise ValueError("CPU preflight refuses a non-CPU parameter")
            if [n for n, p in model.named_parameters() if p.requires_grad] != ["prompts"]:
                raise ValueError("Only the visual prompt may be trainable")
            result["cpu_loader"] = {"status": "PASS", "strict_state_dict": True, "torch": torch.__version__,
                "head_shape": list(model.vit.head.weight.shape), "parameter_count": sum(p.numel() for p in model.parameters()),
                "trainable": [n for n, p in model.named_parameters() if p.requires_grad]}
            del model
        result["status"] = "CPU_PREFLIGHT_PASS" if args.load_model_cpu or args.source_candidates else "LOCAL_ARTIFACTS_VERIFIED"
    except (ValueError, KeyError, OSError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        result["reason"] = str(exc)
    if args.report:
        with report.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    print(json.dumps(result, indent=2))
    return 2 if result["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())

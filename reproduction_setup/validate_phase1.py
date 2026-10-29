"""Evidence-producing technical validation; never starts a benchmark or downloads assets."""
import argparse
import ast
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

SETUP = Path(__file__).resolve().parent
REPO = SETUP.parent
IMAGENET = REPO / "imagenet"
sys.path.insert(0, str(IMAGENET))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_OFFLINE"] = "1"


def integrity():
    import site
    import yaml
    expected = SETUP / ".runtime" / "mamba" / "envs" / "doco"
    assert Path(sys.prefix).resolve() == expected.resolve()
    assert Path(os.environ["CONDA_PREFIX"]).resolve() == expected.resolve()
    assert not site.ENABLE_USER_SITE
    print(json.dumps({"executable": sys.executable, "python": sys.version,
                      "prefix": sys.prefix, "platform": platform.platform(),
                      "machine": platform.machine(), "user_site_enabled": site.ENABLE_USER_SITE}, indent=2))
    official = yaml.safe_load((REPO / "environment.yml").read_text())
    for dependency in official["dependencies"]:
        if isinstance(dependency, dict):
            for requirement in dependency["pip"]:
                name, separator, pinned = requirement.partition("==")
                installed = importlib.metadata.version(name)
                assert not separator or installed.split("+")[0] == pinned, (name, installed, pinned)
                print(name, installed, "official pin matches" if separator else "official unpinned")
    for source in REPO.rglob("*.py"):
        if SETUP not in source.parents and ".git" not in source.parts:
            ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    print("All upstream Python files parse under Python 3.9")


def cuda():
    import torch
    import torchvision
    from torchvision.ops import nms
    assert torch.__version__ == "2.0.1+cu117"
    assert torchvision.__version__ == "0.15.2+cu117"
    assert torch.cuda.is_available()
    print("torch", torch.__version__, "torchvision", torchvision.__version__,
          "CUDA build", torch.version.cuda, "cuDNN", torch.backends.cudnn.version())
    gpu = torch.cuda.get_device_properties(0)
    print("GPU", gpu.name, "VRAM bytes", gpu.total_memory, "compute capability", (gpu.major, gpu.minor))
    torch.manual_seed(1)
    torch.use_deterministic_algorithms(True)
    a = torch.randn(64, 64, device="cuda")
    b = torch.randn(64, 64, device="cuda")
    result = a @ b
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), a.cpu() @ b.cpu(), atol=1e-4, rtol=1e-4)
    for device in ("cpu", "cuda"):
        boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9], [20, 20, 30, 30]], dtype=torch.float32, device=device)
        kept = nms(boxes, torch.tensor([0.9, 0.8, 0.7], device=device), 0.5)
        assert kept.tolist() == [0, 2]
        print("torchvision compiled NMS", device, kept.tolist())
    image = torch.zeros(3, 8, 8, dtype=torch.uint8)
    encoded = torchvision.io.encode_jpeg(image)
    assert torchvision.io.decode_jpeg(encoded).shape == image.shape
    torch.cuda.synchronize()
    print("CUDA GEMM, synchronization, deterministic mode and torchvision image extension PASS")


def imports():
    names = ["torch", "torchvision", "numpy", "scipy", "pandas", "matplotlib",
             "sklearn", "skimage", "PIL", "openpyxl", "yaml", "requests", "tqdm",
             "sentencepiece", "cv2", "transformers", "timm", "einops", "gdown",
             "webdataset", "imagecorruptions", "pytorch_grad_cam", "gradio", "fastapi",
             "uvicorn", "yacs", "iopath", "submitit", "addict", "yapf", "glitch_this",
             "wand.image", "conf", "robustbench", "robustbench.utils", "robustbench.data",
             "octta_data", "octta_data_closed", "octta_metrics", "octta_methods",
             "octta_main", "octta_closed_main"]
    names += ["method." + path.stem for path in sorted((IMAGENET / "method").glob("*.py"))
              if path.stem != "__init__"]
    sys.path.insert(0, str(REPO / "make_L_corruption" / "distortions"))
    names += ["make_C_corruption.corruption_data_preparation",
              "make_L_corruption.prerun_create_webdataset",
              "make_L_corruption.run_laionc_synthetic_ImageNet",
              "make_L_corruption.run_laionc_synthetic_sixOOD", "modified_apply_distortions"]
    sys.path.insert(0, str(REPO))
    for name in names:
        module = importlib.import_module(name)
        print("IMPORTED", name, getattr(module, "__file__", None))
    from sklearn.cluster import KMeans
    clusters = KMeans(n_clusters=2, random_state=0, n_init=10).fit([[0.], [1.], [90.], [100.]])
    assert sorted(clusters.cluster_centers_.ravel().tolist()) == [0.5, 95.0]
    from wand.image import Image
    from wand.version import MAGICK_VERSION
    with Image(width=8, height=8) as image:
        image.motion_blur(radius=0, sigma=1, angle=45)
    print("KMeans native numerical libraries and Wand motion blur PASS", MAGICK_VERSION)


def config():
    from conf import cfg, load_cfg_from_args
    from octta_data import _resolve_eval_layout
    from octta_data_closed import _load_imagenet_class_to_idx, _resolve_aux_file
    data_root = Path(os.environ.get("DATA_ROOT", str(REPO / "datasets"))).resolve()
    sys.argv = ["octta_main.py", "--cfg", str(IMAGENET / "cfgs" / "ood_doco.yaml"),
                "--data_dir", str(data_root), "RNG_SEED", "1", "SAVE_DIR", str(SETUP / "config_validation")]
    args = load_cfg_from_args("Phase 1 config parsing only")
    assert cfg.MODEL.ARCH == "Standard_VITB" and cfg.MODEL.ADAPTATION == "doco"
    assert cfg.OPTIM.DOCO_BETA == 0.5 and cfg.OPTIM.DOCO_PROMPT_NUM == 8
    assert cfg.OPTIM.STEPS == 50 and cfg.OPTIM.LR == 0.1
    assert cfg.is_frozen() and args.data_dir == str(data_root)
    for path in sorted((IMAGENET / "cfgs").rglob("*.yaml")):
        node = cfg.clone()
        node.defrost()
        node.merge_from_file(str(path))
        print("YACS LOADED", path.relative_to(REPO))
    paths = {"ImageNet train": str(data_root / "ImageNet" / "train"),
             "ImageNet devkit": str(data_root / "ImageNet" / "ILSVRC2012_devkit_t12.tar.gz"),
             "ImageNet validation": str(data_root / "ImageNet" / "val"),
             "ViDA checkpoint": args.checkpoint}
    for variant, severity in (("imagenet_c", 5), ("laion_c", 1), ("laion_c", 3)):
        node = cfg.clone()
        node.defrost()
        node.CORRUPTION.ID_BENCHMARK = variant
        corruption = "gaussian_noise" if variant == "imagenet_c" else "mosaic"
        _, id_path, ood_configs, sev = _resolve_eval_layout(node, severity, corruption)
        paths[variant + " ID severity " + str(severity)] = str(id_path)
        for name, entry in ood_configs.items():
            path = data_root / entry["path_component"] / corruption / sev
            if entry["sub_path"]:
                path /= entry["sub_path"]
            paths[variant + " " + name + " severity " + str(severity)] = str(path)
    mapping = _load_imagenet_class_to_idx()
    assert len(mapping) == 1000
    print("ImageNet label map: 1000 classes; Sketch list:", _resolve_aux_file("robustbench", "data", "sketchPath_no_labels_validated.txt"))
    availability = {name: {"path": path, "exists": Path(path).exists()} for name, path in paths.items()}
    (SETUP / "asset_availability.json").write_text(json.dumps(availability, indent=2), encoding="utf-8")
    print(json.dumps(availability, indent=2))
    print("CLI/YACS configuration and dataset path resolution PASS; absent asset loading BLOCKED")


def forward():
    import torch
    import timm
    from timm.models import get_pretrained_cfg
    from conf import cfg
    from method import doco
    from octta_methods import setup_optimizer
    node = cfg.clone()
    node.merge_from_file(str(IMAGENET / "cfgs" / "ood_doco.yaml"))
    torch.manual_seed(1)
    torch.use_deterministic_algorithms(True)
    pretrained_config = get_pretrained_cfg("vit_base_patch16_224").to_dict()
    (SETUP / "pretrained_model_resolution.json").write_text(json.dumps(pretrained_config, indent=2), encoding="utf-8")
    # Exact official architecture, UNTRAINED: technical test only, not an evaluation.
    base = timm.create_model("vit_base_patch16_224", pretrained=False).eval().cuda()
    wrapped = doco.configure_model(base, node)
    assert wrapped.prompts.shape == (1, 8, 768)
    assert sum(p.numel() for p in wrapped.parameters() if p.requires_grad) == 6144
    optimizer = setup_optimizer(doco.collect_params(wrapped), node)
    algorithm = doco.DOCO(wrapped, optimizer, ema_alpha=node.OPTIM.DOCO_EMA_ALPHA,
                          warmup_step=node.OPTIM.STEPS, gmm_pool_size=node.OPTIM.DOCO_GMM_POOL_SIZE,
                          reg_beta=node.OPTIM.DOCO_BETA, lr=node.OPTIM.LR)
    wrapped.eval()
    synthetic = torch.randn(2, 3, 224, 224, device="cuda")
    with torch.no_grad():
        raw = wrapped.forward_raw_features(synthetic)
        logits = wrapped(synthetic)
    torch.cuda.synchronize()
    assert raw.shape == (2, 197, 768) and logits.shape == (2, 1000)
    assert torch.isfinite(raw).all() and torch.isfinite(logits).all()
    print("TECHNICAL ONLY: untrained official ViT-B/16 + original PromptViT, synthetic input")
    print("Raw features", list(raw.shape), "prompted logits", list(logits.shape), "prompt parameters", 6144)
    print("Original DOCO constructor and original AdamW optimizer PASS; no adaptation or source statistics fabricated")
    print("Exact pretrained config:", json.dumps(pretrained_config))
    print("CUDA peak allocated MiB", torch.cuda.max_memory_allocated() / 1024 ** 2)


def checkpoint():
    """Recheck the actually acquired exact checkpoint without network access."""
    subprocess.run([sys.executable, str(SETUP / "verify_exact_checkpoint.py"), "--offline"],
                   cwd=str(IMAGENET), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", choices=["integrity", "cuda", "imports", "config", "forward", "checkpoint"])
    args = parser.parse_args()
    if args.section:
        globals()[args.section]()
        return
    sections = ["integrity", "cuda", "imports", "config", "forward"]
    if (SETUP / "checkpoint_validation.json").is_file():
        sections.append("checkpoint")
    results = []
    for section in sections:
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--section", section],
                                 cwd=str(IMAGENET), capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("\nSECTION", section, "EXIT", process.returncode, flush=True)
        print(process.stdout, flush=True)
        print(process.stderr, flush=True)
        results.append({"test": section, "status": "PASS" if process.returncode == 0 else "FAIL",
                        "exit_code": process.returncode, "stdout": process.stdout, "stderr": process.stderr})
    for entry in ("octta_main.py", "octta_closed_main.py"):
        process = subprocess.run([sys.executable, entry, "--help"], cwd=str(IMAGENET),
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(entry, "--help EXIT", process.returncode, process.stdout, process.stderr, flush=True)
        results.append({"test": entry + " --help", "status": "PASS" if process.returncode == 0 else "FAIL",
                        "exit_code": process.returncode, "stdout": process.stdout, "stderr": process.stderr})
    if "checkpoint" not in sections:
        results.append({"test": "pretrained weight loading", "status": "BLOCKED",
                        "reason": "No exact checkpoint acquisition record; verify_exact_checkpoint.py must load and verify the original factory first."})
    for test, reason in [("real dataset loading / source statistics", "Not executed by this technical harness. Re-audit current DATA_ROOT with audit_data_assets.py and complete original-flow real-data validation."),
                         ("scientific smoke test", "Not executed by this technical harness. Exact-checkpoint validation is not reproduction; real source and ID/OOD pipeline checks are still required.")]:
        results.append({"test": test, "status": "BLOCKED", "reason": reason})
    (SETUP / "validation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if any(result["status"] == "FAIL" for result in results):
        raise SystemExit(1)
    print("PHASE 1 OUTCOME: PARTIAL (technical checks passed; scientific runtime asset checks BLOCKED)")


if __name__ == "__main__":
    main()

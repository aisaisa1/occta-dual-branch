"""Load the original pretrained factory and verify checkpoint bytes and CUDA inference.

This is checkpoint validation with a test tensor, never reproduction evidence.
"""
import argparse
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

SETUP = Path(__file__).resolve().parent
REPO_ID = "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k"
parser = argparse.ArgumentParser()
parser.add_argument("--offline", action="store_true")
args = parser.parse_args()
if args.offline:
    os.environ["HF_HUB_OFFLINE"] = "1"
else:
    os.environ.pop("HF_HUB_OFFLINE", None)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(SETUP.parent / "imagenet"))

import torch
import timm
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from timm.models import get_pretrained_cfg
from robustbench.model_zoo.enums import ThreatModel
from robustbench.utils import load_model

logging.basicConfig(level=logging.INFO)
assert Path(sys.prefix).resolve() == (SETUP / ".runtime" / "mamba" / "envs" / "doco").resolve()
assert timm.__version__ == "1.0.3"
resolved = get_pretrained_cfg("vit_base_patch16_224").to_dict()
assert resolved["hf_hub_id"] == REPO_ID
assert resolved["num_classes"] == 1000
prior = SETUP / "checkpoint_validation.json"
if args.offline:
    previous = json.loads(prior.read_text(encoding="utf-8"))
    revision = previous["hf_revision"]
    expected_sha = previous["checkpoint_sha256"]
else:
    info = HfApi().model_info(REPO_ID, files_metadata=True)
    revision = info.sha
    weight_info = next(s for s in info.siblings if s.rfilename == "model.safetensors")
    expected_sha = weight_info.lfs.sha256
    print("Remote exact model", REPO_ID, "revision", revision,
          "file", weight_info.rfilename, "bytes", weight_info.size, "LFS SHA256", expected_sha, flush=True)
    (SETUP / "checkpoint_remote_metadata.json").write_text(json.dumps({
        "repo_id": REPO_ID, "revision": revision, "filename": weight_info.rfilename,
        "bytes": weight_info.size, "lfs_sha256": expected_sha}, indent=2), encoding="utf-8")

started = time.perf_counter()
torch.manual_seed(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
# Same unmodified factory invoked by octta_main.py. No alternate checkpoint/config.
model = load_model("Standard_VITB", "./ckpt", "imagenet", ThreatModel.corruptions)
assert model.pretrained_cfg["hf_hub_id"] == REPO_ID
assert model.num_classes == model.head.out_features == 1000
cached = Path(hf_hub_download(REPO_ID, "model.safetensors", local_files_only=True))
assert cached.parent.name == revision, "Remote main changed during acquisition; audit revision before proceeding"
digest = hashlib.sha256()
with cached.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
assert digest.hexdigest() == expected_sha, "Checkpoint bytes do not match published LFS checksum"
state = load_file(str(cached), device="cpu")
actual = model.state_dict()
assert set(state) == set(actual), "Factory/state-dict key mismatch"
assert all(torch.equal(state[name], actual[name].cpu()) for name in state), "Loaded parameters differ from checkpoint"
del state, actual
model = model.eval().cuda()
assert torch.cuda.is_available()
data_config = timm.data.resolve_model_data_config(model)
transform = timm.data.create_transform(**data_config, is_training=False)
# Seeded synthetic tensor is ONLY evidence of loaded-checkpoint runtime compatibility.
test_tensor = torch.rand(2, 3, 224, 224, device="cuda")
with torch.no_grad():
    logits = model(test_tensor)
torch.cuda.synchronize()
assert logits.shape == (2, 1000) and torch.isfinite(logits).all().item()
record = {
    "status": "PASS", "purpose": "CHECKPOINT VALIDATION ONLY, synthetic test tensor; not reproduction",
    "timestamp": datetime.datetime.now().astimezone().isoformat(),
    "offline": args.offline, "executable": sys.executable,
    "repository_model_name": "Standard_VITB", "timm_model_name": "vit_base_patch16_224",
    "timm_version": timm.__version__, "torch_version": torch.__version__,
    "parameter_count": sum(p.numel() for p in model.parameters()),
    "classifier_output_dimension": model.head.out_features,
    "input_size": list(data_config["input_size"]),
    "checkpoint_source": REPO_ID, "checkpoint_filename": cached.name,
    "hf_revision": revision, "checkpoint_path": str(cached),
    "checkpoint_bytes": cached.stat().st_size, "checkpoint_sha256": digest.hexdigest(),
    "published_lfs_sha256_match": True, "all_loaded_state_tensors_equal_checkpoint": True,
    "pretrained_cfg": model.pretrained_cfg, "source_data_config": data_config,
    "source_transform": str(transform),
    "benchmark_transform": "CenterCrop(224), ToTensor(); no Normalize in original octta_data._build_eval_transform",
    "forward_shape": list(logits.shape), "forward_all_finite": True,
    "forward_min": logits.min().item(), "forward_max": logits.max().item(),
    "device": torch.cuda.get_device_name(0),
    "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
    "elapsed_seconds": time.perf_counter() - started,
}
filename = "checkpoint_offline_validation.json" if args.offline else "checkpoint_validation.json"
(SETUP / filename).write_text(json.dumps(record, indent=2), encoding="utf-8")
print(json.dumps(record, indent=2), flush=True)

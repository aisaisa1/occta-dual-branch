"""Construction uses only an explicitly supplied local official checkout and files."""
import contextlib
import importlib
import inspect
import sys
from pathlib import Path

import torch
from torch import nn

from .adapter import PromptDINOv2
from .artifacts import REPO_ROOT, verify_manifest


@contextlib.contextmanager
def no_bytecode_imports():
    # Imports must not create __pycache__ under the baseline or external checkout.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = previous


def load_local_model(manifest_path):
    spec, paths, checkout, mapping = verify_manifest(manifest_path)
    with no_bytecode_imports():
        # source='local' and pretrained=False: never fetch source or weights.
        backbone = torch.hub.load(str(checkout), "dinov2_vitb14", source="local",
                                  pretrained=False, block_chunks=0)
    if checkout not in Path(inspect.getfile(type(backbone))).resolve().parents:
        raise ValueError("Imported backbone did not originate in the pinned local checkout")
    state = torch.load(paths["backbone"], map_location="cpu", weights_only=True)
    backbone.load_state_dict(state, strict=True)
    del state
    if len(backbone.blocks) != 12 or getattr(backbone, "chunked_blocks", True):
        raise ValueError("Expected 12 unchunked official B/14 transformer blocks")
    head = nn.Linear(1536, 1000)
    head.load_state_dict(torch.load(paths["head"], map_location="cpu", weights_only=True), strict=True)
    model = PromptDINOv2(backbone, head, num_prompts=8)
    return model, {"manifest": spec, "class_mapping": mapping, "source_commit": spec["source_repository"]["commit"]}


def import_native_doco():
    """Import original method code without executing its CUDA-only forward."""
    imagenet = str(REPO_ROOT / "imagenet")
    old_path = list(sys.path)
    try:
        sys.path.insert(0, imagenet)
        with no_bytecode_imports():
            module = importlib.import_module("method.doco")
        if module.__file__ is None or Path(imagenet) not in Path(module.__file__).resolve().parents:
            raise RuntimeError("Unexpected method.doco import; refusing unrelated implementation")
        return module
    finally:
        sys.path[:] = old_path


def build_native_doco(model, train_info):
    """Native routing, loss, optimizer rebuild, timing, FIFO and lifecycle unchanged.

    Native DOCO hardcodes .cuda(); only its routing/reset can be tested on CPU.
    Do not call forward() until S3 is finished and GPU smoke is explicitly run.
    Source moments are set once here; no source loader/preprocessing is monkey-patched.
    """
    if len(train_info) != 2 or any(t.shape != (1536,) or not torch.isfinite(t).all() for t in train_info):
        raise ValueError("Expected finite DINO source (std, mean), each [1536]")
    if (train_info[0] < 0).any():
        raise ValueError("Source standard deviations cannot be negative")
    native = import_native_doco()
    optimizer = torch.optim.AdamW([model.prompts], lr=0.1)
    doco = native.DOCO(model, optimizer, ema_alpha=0.999, warmup_step=50,
                       gmm_pool_size=512, reg_beta=0.5, lr=0.1)
    doco.train_info = tuple(t.detach().cpu().clone() for t in train_info)
    return doco

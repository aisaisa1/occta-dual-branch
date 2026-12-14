"""PART 18 (A18): run a target script (k2_plugin/run_native_logits.py or baselines18/eff_native.py) with the timm ViT
gradient-checkpointing patch of baselines_3060/gc_main.py (identical numerics, memory only; non-reentrant checkpoint, RNG
state preserved). Used only for a method whose plain run OOMs on the 16 GB 5080 twice (CoTTA). cwd = imagenet/.
  python -B gc_run.py <target.py> <octta_main.py args>
"""
import functools
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
import torch.utils.checkpoint as tuc  # noqa: E402
import timm.models._manipulate as M  # noqa: E402
import timm.models.vision_transformer as V  # noqa: E402

M.checkpoint = functools.partial(tuc.checkpoint, use_reentrant=False)
_init = V.VisionTransformer.__init__


def _init_gc(self, *a, **k):
    _init(self, *a, **k)
    self.set_grad_checkpointing(True)


V.VisionTransformer.__init__ = _init_gc
target = sys.argv[1]
sys.argv = [target] + sys.argv[2:]
runpy.run_path(target, run_name="__main__")

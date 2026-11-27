"""Launch imagenet/octta_main.py unchanged, with timm ViT gradient checkpointing ON (memory only; RTX 3060 12 GB cannot
hold full-ViT backward at batch 64). Math is identical: activations are recomputed in backward. The non-reentrant
checkpoint is forced, because torch 2.0's default reentrant checkpoint returns no gradient when the block input does
not require grad (Tent/EATA/SAR train only norm params) and would silently freeze the adaptation.
Equivalence with the plain run is gated by run_native.py --gc-gate (bitwise identical native log metrics at batch 16).
Usage (cwd = imagenet/): python gc_main.py <octta_main.py args>
"""
import functools
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())   # same import root as `python octta_main.py` run from imagenet/
if os.environ.get("DOCO_HANG_DUMP"):   # diagnostics only: dump all thread stacks to stderr every N s
    import faulthandler
    faulthandler.dump_traceback_later(int(os.environ["DOCO_HANG_DUMP"]), repeat=True)

import torch.utils.checkpoint as tuc
import timm.models._manipulate as M
import timm.models.vision_transformer as V

M.checkpoint = functools.partial(tuc.checkpoint, use_reentrant=False)
_init = V.VisionTransformer.__init__


def _init_gc(self, *a, **k):
    _init(self, *a, **k)
    self.set_grad_checkpointing(True)


V.VisionTransformer.__init__ = _init_gc
sys.argv = ["octta_main.py"] + sys.argv[1:]
runpy.run_path("octta_main.py", run_name="__main__")

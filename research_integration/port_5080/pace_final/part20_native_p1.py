"""PART 20 X5 wrapper: k2_plugin/run_native_logits.py (unchanged, run with runpy) with the P1 input normalisation as the
only change when PART20_P1=1. Run from imagenet/ exactly like run_native_logits.py.

P1 injection points (read from the code, nothing in imagenet/ is edited):
  1. target images: octta_data._build_eval_transform (octta_data.py:31-42, CenterCrop 224 + ToTensor) -> same Compose +
     Normalize((0.5,)*3, (0.5,)*3). STAMP (multi-view) is refused (not in X5).
  2. EATA-UniEnt Fisher source images (octta_methods.py:280-292, ImageFolder with Normalize(ImageNet mean/std)): only
     octta_methods' `datasets` reference is shimmed so that the Normalize of that Compose becomes Normalize(0.5, 0.5);
     the Fisher information is then recomputed through the native code path with the P1 transform.
  3. DPCore source statistics (dpcore.py:85-115) use timm.data.create_transform(resolve_model_data_config(vit_base_patch16_224)),
     whose Normalize is already mean = std = 0.5 for this checkpoint: unchanged (checked at run time and recorded).
  4. OSTTA uses no source images.
With PART20_P1 unset or 0 this wrapper is run_native_logits.py exactly (wrapper gate vs PART 18 / PART 10).
"""
import json
import os
import runpy
import sys
import types
from pathlib import Path

sys.path.insert(0, os.getcwd())  # imagenet/
from torchvision import transforms as T  # noqa: E402

P1 = os.environ.get("PART20_P1", "0") == "1"
REC = {"p1": P1, "target_transform": None, "fisher_transform": None, "dpcore_src_normalize": None}
OUT = Path(os.environ["K2P_OUT"])
WRAPPED = Path(__file__).resolve().parents[1] / "k2_plugin" / "run_native_logits.py"
NORM_P1 = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

if P1:
    import octta_data  # noqa: E402
    import octta_methods  # noqa: E402

    _build = octta_data._build_eval_transform

    def _build_p1(cfg):
        t = _build(cfg)
        if not isinstance(t, T.Compose) or any(isinstance(x, T.Normalize) for x in t.transforms):
            raise SystemExit("P1 injection: unexpected eval transform (STAMP or already normalised)")
        t = T.Compose(list(t.transforms) + [T.Normalize(*NORM_P1)])
        REC["target_transform"] = repr(t)
        return t

    octta_data._build_eval_transform = _build_p1
    _tv_datasets = octta_methods.datasets

    class _FisherImageFolder(_tv_datasets.ImageFolder):
        def __init__(self, root, transform=None, *a, **k):
            if isinstance(transform, T.Compose):
                tr = [T.Normalize(*NORM_P1) if isinstance(x, T.Normalize) else x for x in transform.transforms]
                transform = T.Compose(tr)
                REC["fisher_transform"] = repr(transform)
            super().__init__(root, transform, *a, **k)

    shim = types.SimpleNamespace(**{k: getattr(_tv_datasets, k) for k in dir(_tv_datasets) if not k.startswith("__")})
    shim.ImageFolder = _FisherImageFolder
    octta_methods.datasets = shim
    try:
        import timm
        net = timm.create_model("vit_base_patch16_224", pretrained=False)
        dc = timm.data.resolve_model_data_config(net)
        REC["dpcore_src_normalize"] = {"mean": list(dc["mean"]), "std": list(dc["std"])}
    except Exception as e:  # recorded, not fatal
        REC["dpcore_src_normalize"] = f"unresolved: {e}"

OUT.mkdir(parents=True, exist_ok=True)
try:
    runpy.run_path(str(WRAPPED), run_name="__main__")
finally:
    (OUT / "PART20_P1.json").write_text(json.dumps(REC, indent=1))

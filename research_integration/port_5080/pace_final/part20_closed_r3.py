"""PART 20 closed-set R3 (amendment_A20_closed_resize): run a Part 3 script unchanged with the ViT target transform
Resize(256) + CenterCrop(224) + ToTensor + P1 for IN-A / IN-R / IN-Sketch. In-memory patches only:
  1. p1_build_eval_transform in every loaded module (one factory builds the target transform of the P1 cache, the source run and the harness);
  2. TRANSFORM_SPEC["P1"]["target"] (recorded in the config identity);
  3. p3_common.roots -> $VRDD_5080_ROOT/work_closed_p3_resize.
R3_GEO=crop keeps the old geometry (wrapper gate: must reproduce the Part 3 cache bitwise).
  python -B -m research_integration.port_5080.pace_final.part20_closed_r3 build_p1_closed_p3 --dataset imagenet_a ...
"""
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
GEO = os.environ.get("R3_GEO", "resize")
SCRIPTS = ("build_p1_closed_p3", "closed_source_p3", "run_sm_closed_p3")
CALLS = []


def install():
    from torchvision import transforms as T
    from research_integration.port_5080 import p3_common as C
    from research_integration.port_5080 import build_p1 as B  # installs the archived runtime
    from research_integration.hguc_e0 import update_e0  # noqa: F401  (binds the factory by name)
    geo = {"resize": [T.Resize(256), T.CenterCrop(224)], "crop": [T.CenterCrop(224)]}[GEO]
    rt = B.rt

    def p1_build_eval_transform(cfg):
        if str(getattr(cfg.MODEL, "ADAPTATION", "")).lower() == "stamp":
            raise RuntimeError("A0/P1 Table 1 does not support STAMP multi-view transforms")
        CALLS.append(GEO)
        # nested Compose: the archived runtime checks for exactly 3 steps
        return T.Compose([T.Compose(geo), T.ToTensor(), T.Normalize(rt.NATIVE_MEAN, rt.NATIVE_STD)])

    old, n = rt.p1_build_eval_transform, 0
    for m in list(sys.modules.values()):
        if getattr(m, "__dict__", {}).get("p1_build_eval_transform") is old:
            m.p1_build_eval_transform = p1_build_eval_transform
            n += 1
    if n < 2:
        raise SystemExit(f"transform factory patched in {n} modules, expected runtime + update_e0")
    if GEO == "resize":
        rt.TRANSFORM_SPEC["P1"]["target"] = "Resize(256) + " + rt.TRANSFORM_SPEC["P1"]["target"]
    base = Path(os.environ["VRDD_5080_ROOT"]) / "work_closed_p3_resize"
    C.roots = lambda ds: (base / f"P1CLOSED_{ds}" / "P1", base / ds)


if __name__ == "__main__":
    name = sys.argv[1]
    ds = sys.argv[sys.argv.index("--dataset") + 1]
    if name not in SCRIPTS or ds not in ("imagenet_a", "imagenet_r", "imagenet_sketch"):
        raise SystemExit(f"R3 does not cover {name} {ds}")
    install()
    sys.argv = [name] + sys.argv[2:]
    runpy.run_module(f"research_integration.port_5080.{name}", run_name="__main__")
    if not CALLS:
        raise SystemExit("R3: the patched transform was never used")
    print(f"R3 geometry {GEO}, factory calls {len(CALLS)}")

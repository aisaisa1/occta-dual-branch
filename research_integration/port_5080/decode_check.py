"""CPU check: do both machines decode and transform the same images to identical tensors? (no GPU)

  python -B -m research_integration.port_5080.decode_check --write   # on the 3060: writes decode_ref_3060.json
  python -B -m research_integration.port_5080.decode_check           # on the 5080: compares with decode_ref_3060.json

Covers 64 samples of the Places365 stream domain 00, batch 0 (ImageNet-C known + Places365-C unknown, incl. smoke if
present), plus 16 ImageNet-train images through DOCO's source transform (timm eval transform).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE / "decode_ref_3060.json"


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    sys.argv = sys.argv[:1]
    from research_integration.port_5080 import build_p1 as B  # installs archived runtime; needs VRDD_DATA_ROOT
    import octta_data
    import timm
    import PIL
    from PIL import Image

    rt, LP = B.rt, B.LP
    rt.install_target_transform("P1")
    cfg, _ = rt.load_native_config("places365", "P1", Path(B.REPO / "_decode_check_cfg"), LP.DATA_ROOT, False)
    tf = octta_data._build_eval_transform(cfg)
    lists = B.load_lists("places365")["gaussian_noise"]
    eval_rows = []
    for p in lists["paths"][:64]:
        f = LP.to_linux(p)
        with Image.open(f) as im:
            rgb = np.asarray(im.convert("RGB"))
        x = tf(octta_data.default_loader(f)).numpy()
        eval_rows.append({"id": p, "file_sha256": LP.sha256(f), "rgb": h(rgb), "tensor": h(x)})

    # DOCO source transform (method/doco.py obtain_src_stat): timm eval transform of the model data config
    model = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    src_tf = timm.data.create_transform(**timm.data.resolve_model_data_config(model), is_training=False)
    train = LP.DATA_ROOT / "ImageNet" / "train"
    classes = sorted(d.name for d in train.iterdir() if d.is_dir())[:16]
    src_rows = []
    for c in classes:
        f = sorted((train / c).iterdir())[0]
        src_rows.append({"id": f"{c}/{f.name}", "file_sha256": LP.sha256(f), "tensor": h(src_tf(octta_data.default_loader(f)).numpy())})

    out = {"pillow": PIL.__version__, "eval": eval_rows, "source": src_rows}
    import shutil
    shutil.rmtree(B.REPO / "_decode_check_cfg", ignore_errors=True)
    if a.write:
        REF.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("wrote", REF)
        return 0
    ref = json.loads(REF.read_text(encoding="utf-8"))
    res = {}
    for part in ("eval", "source"):
        r3 = {r["id"]: r for r in ref[part]}
        rows = out[part]
        res[part] = {k: sum(r[k] == r3[r["id"]][k] for r in rows) for k in rows[0] if k != "id"}
        res[part]["n"] = len(rows)
    print(json.dumps({"pillow_3060": ref["pillow"], "pillow_here": out["pillow"], "equal_counts": res}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Part 3 closed-set Source baseline (no adaptation, inference only) on the Part 3 lists (PART3_5080_PROMPT.md, Tahap 2.2).

closed_source.py (Part 1) for IN-A / IN-R / IN-Sketch / IN-L: native `source` method (cfgs/ood_source.yaml), same archived
runtime, pinned checkpoint, P1 target transform and replay order as the Part 3 DOCO+P1 cache; the loader keeps the
dataset's native drop_last (IN-A/R/Sketch: 79 batches incl. the last 8; IN-L: 78 x 64). Per-domain logits + ACC.
  python -B -m research_integration.port_5080.closed_source_p3 --dataset imagenet_a --output-root <root>/P1CLOSED_SOURCE_imagenet_a
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def archived_source(rt, name):
    """Source text of a top-level function of the archived runtime file (works after the laion patch recompiled it)."""
    text = Path(rt.__file__).read_text(encoding="utf-8-sig")
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise RuntimeError(name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["imagenet_a", "imagenet_r", "imagenet_sketch", "imagenet_l"])
    ap.add_argument("--output-root", required=True)
    a = ap.parse_args(argv)
    from research_integration.port_5080 import p3_common as C
    if C.DS[a.dataset]["laion"]:
        from research_integration.laion_c import patch as _lp  # noqa: F401
        from research_integration.port_5080 import laion_linux as LL
        LL.use_laion_prefix()
    from research_integration.port_5080 import build_p1 as B
    from research_integration.port_5080 import linux_paths as LP
    import numpy as np
    import torch
    import octta_data

    rt = C.rebind_domains(a.dataset)
    if LP.sha256(B.CHECKPOINT) != B.CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    out = Path(a.output_root)
    if str(out.resolve()).startswith("/mnt/data_recovery"):
        raise SystemExit("output root on the read-only SSD: refuse")
    out.mkdir(parents=True, exist_ok=False)
    lists = C.load_lists(a.dataset)
    C.check_lists(a.dataset, lists, LP.to_linux)
    _, p1_ok = rt.install_target_transform("P1")
    if not p1_ok:
        raise SystemExit("P1 transform not installed")
    LP.install_source_stats()
    src = archived_source(rt, "load_native_config")
    reps = [('"ood_doco.yaml"', '"ood_source.yaml"'), ('cfg.MODEL.ADAPTATION != "doco"', 'cfg.MODEL.ADAPTATION != "source"'),
            ("def load_native_config(", "def load_source_config(")]
    if C.DS[a.dataset]["laion"]:
        reps.append(('"CORRUPTION.ID_BENCHMARK", "imagenet_c"', '"CORRUPTION.ID_BENCHMARK", "laion_c"'))
    for old, new in reps:
        if src.count(old) != 1:
            raise RuntimeError(f"source config copy: {old!r} not found exactly once")
        src = src.replace(old, new)
    exec(compile(src, rt.__file__ + ":p3_load_source_config", "exec"), rt.__dict__)
    cfg, args = rt.load_source_config(C.STORAGE_STREAM, "P1", out / "config", LP.DATA_ROOT, False)
    cfg.defrost()
    cfg.CORRUPTION.NUM_OOD_SAMPLES = 0
    model, _ = rt.build_native_model(cfg, args)
    model.eval()
    from octta_metrics import unpack_model_output
    tf = octta_data._build_eval_transform(cfg)
    drop = C.DS[a.dataset]["drop_last"]
    summary = {}
    for i, c in enumerate(C.DS[a.dataset]["domains"]):
        v = lists[c]
        ds = B.ReplayDataset(v["paths"], v["labels"], tf)
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, drop_last=drop)
        L, Y, t0, nb = [], [], time.perf_counter(), 0
        with torch.no_grad():
            for x, y in dl:
                lo = unpack_model_output(model(x.cuda()))[0]
                L.append(lo.float().cpu().numpy())
                Y.append(y.numpy())
                nb += 1
        L, Y = np.concatenate(L), np.concatenate(Y)
        if not np.array_equal(Y, v["labels"]) or nb != C.DS[a.dataset]["nb"]:
            raise SystemExit(f"label order / batch count mismatch {c}")
        d = out / f"{i:02d}_{c}"
        d.mkdir()
        np.savez_compressed(d / "outputs.npz", logits=L.astype(np.float16), labels=Y)
        summary[c] = {"acc": float((L.argmax(1) == Y).mean()), "n": int(len(Y)), "batches": nb,
                      "seconds": time.perf_counter() - t0, "sample_id_sha256": rt.paths_hash(v["paths"])}
        print(f"{a.dataset} {c} acc {100 * summary[c]['acc']:.2f}", flush=True)
    LP.write_json(out / "SOURCE_MANIFEST.json", {"method": "source", "dataset": a.dataset, "transform": "P1",
                                                 "checkpoint": B.CHECKPOINT_SHA256, "torch": torch.__version__,
                                                 "device": torch.cuda.get_device_name(0), "domains": summary,
                                                 "mean_acc": float(np.mean([s["acc"] for s in summary.values()]))})


if __name__ == "__main__":
    main()

"""PACE final E1 M0: open-set Source-only ViT logits (inference only, no adaptation) on the stored P1 sample lists.

Native `source` method (cfgs/ood_source.yaml) on the same archived runtime, pinned checkpoint, P1 target transform and
sample order as the P1 caches (closed_source_p3.py generalised to the open-set lists; frozen files untouched).
IN-C: 6 streams x 15 domains; LAION-C (--benchmark laion_c): laion_c patch + LAION prefix, 6 x 6. Resume-safe per domain.
Check: known-sample logits are compared, by sample ID, with the closed-set Source run of Part 1 where the IDs overlap (IN-C).
Output: $VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/01_main/source/<benchmark>/<stream>/<NN_domain>.npz (logits fp16, labels)
  python -B -m research_integration.port_5080.pace_final.source_open --benchmark imagenet_c
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=["imagenet_c", "laion_c"])
    a = ap.parse_args(argv)
    laion = a.benchmark == "laion_c"
    if laion:
        from research_integration.laion_c import patch as _lp  # noqa: F401
        from research_integration.port_5080 import laion_linux as LL
        LL.use_laion_prefix()
    from research_integration.port_5080 import build_p1 as B
    from research_integration.port_5080 import linux_paths as LP
    from research_integration.port_5080.closed_source_p3 import archived_source
    import numpy as np
    import torch
    import octta_data
    from octta_metrics import unpack_model_output

    rt = B.rt
    if LP.sha256(B.CHECKPOINT) != B.CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    exp = Path(os.environ["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS" / "01_main" / "source" / a.benchmark
    p1 = Path(os.environ["VRDD_5080_ROOT"]) / "LAION_P1/P1" if laion else Path(os.environ["VRDD_P1_ROOT"])
    exp.mkdir(parents=True, exist_ok=True)
    _, ok = rt.install_target_transform("P1")
    if not ok:
        raise SystemExit("P1 transform not installed")
    LP.install_source_stats()
    src = archived_source(rt, "load_native_config")
    reps = [('"ood_doco.yaml"', '"ood_source.yaml"'), ('cfg.MODEL.ADAPTATION != "doco"', 'cfg.MODEL.ADAPTATION != "source"'),
            ("def load_native_config(", "def load_source_config(")]
    if laion:
        reps.append(('"CORRUPTION.ID_BENCHMARK", "imagenet_c"', '"CORRUPTION.ID_BENCHMARK", "laion_c"'))
    for old, new in reps:
        if src.count(old) != 1:
            raise RuntimeError(f"source config copy: {old!r} not found exactly once")
        src = src.replace(old, new)
    exec(compile(src, rt.__file__ + ":pace_m0_load_source_config", "exec"), rt.__dict__)
    cfgdir = exp / "config"
    if cfgdir.exists():
        cfgdir = exp / f"config_{time.strftime('%Y%m%d%H%M%S')}"
    cfg, args = rt.load_source_config("places365", "P1", cfgdir, LP.DATA_ROOT, False)
    model, _ = rt.build_native_model(cfg, args)
    model.eval()
    tf = octta_data._build_eval_transform(cfg)
    torch.cuda.reset_peak_memory_stats()
    man_f = exp / "SOURCE_MANIFEST.json"
    man = json.loads(man_f.read_text()) if man_f.is_file() else {"method": "source", "benchmark": a.benchmark, "transform": "P1",
                                                                   "checkpoint": B.CHECKPOINT_SHA256, "torch": torch.__version__, "domains": {}}
    for st in ST:
        for d in sorted((p1 / st / "domains").iterdir()):
            f = exp / st / f"{d.name}.npz"
            if f.is_file():
                continue
            with np.load(d / "samples.npz", allow_pickle=False) as z:
                paths, labels = z["paths"], z["labels"]
            ds = B.ReplayDataset(paths, labels, tf)
            dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, drop_last=False)
            L, Y, t0 = [], [], time.perf_counter()
            with torch.no_grad():
                for x, y in dl:
                    lo = unpack_model_output(model(x.cuda()))[0]
                    L.append(lo.float().cpu().numpy()); Y.append(y.numpy())
            L, Y = np.concatenate(L), np.concatenate(Y)
            if not np.array_equal(Y, labels) or not np.isfinite(L).all():
                raise SystemExit(f"label order / non-finite {st} {d.name}")
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, logits=L.astype(np.float16), labels=Y)
            kn = Y >= 0
            man["domains"][f"{st}/{d.name}"] = {"acc_known": float((L.argmax(1)[kn] == Y[kn]).mean()), "n": int(len(Y)),
                                                "seconds": time.perf_counter() - t0, "sample_id_sha256": rt.paths_hash([str(p) for p in paths])}
            man["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
            LP.write_json(man_f, man)
            print(f"M0 {a.benchmark} {st} {d.name} acc {100 * man['domains'][f'{st}/{d.name}']['acc_known']:.2f}", flush=True)
    print("M0 COMPLETE", a.benchmark, len(man["domains"]))


if __name__ == "__main__":
    main()

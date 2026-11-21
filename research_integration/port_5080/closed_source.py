"""Closed-set source baseline (no adaptation) under the P1 preprocessing, on the closed replay lists (PROTOCOL_CLOSED.md).

Native `source` method (imagenet/cfgs/ood_source.yaml), same archived runtime, same pinned augreg2 checkpoint, same P1 target
transform as the DOCO+P1 cache, same per-domain replay order. The native config loader is reused with the config file
and the expected adaptation name swapped (source copy, otherwise identical). Inference only; per-domain logits + ACC.
  python -B -m research_integration.port_5080.closed_source --output-root /path/P1CLOSED/SOURCE [--smoke-domains 1]
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

from research_integration.port_5080 import build_p1_closed as BC  # installs the archived runtime (rt) on import

rt, LP = BC.rt, BC.LP
import numpy as np  # noqa: E402
import torch  # noqa: E402
import octta_data  # noqa: E402


def load_source_cfg(save_dir):
    src = inspect.getsource(rt.load_native_config)
    src = src.replace('"ood_doco.yaml"', '"ood_source.yaml"').replace('cfg.MODEL.ADAPTATION != "doco"', 'cfg.MODEL.ADAPTATION != "source"')
    src = src.replace("def load_native_config(", "def load_source_config(")
    if src.count("ood_source.yaml") != 1 or src.count('!= "source"') != 1:
        raise RuntimeError("source config copy did not apply exactly once")
    exec(compile(src, rt.__file__ + ":closed_load_source_config", "exec"), rt.__dict__)
    cfg, args = rt.load_source_config("places365", "P1", Path(save_dir), LP.DATA_ROOT, False)
    cfg.defrost()
    cfg.CORRUPTION.NUM_OOD_SAMPLES = 0
    return cfg, args


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--smoke-domains", type=int)
    a = ap.parse_args(argv)
    if LP.sha256(BC.CHECKPOINT) != BC.CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    out = Path(a.output_root)
    out.mkdir(parents=True, exist_ok=False)
    lists = BC.load_lists()
    _, p1_ok = rt.install_target_transform("P1")
    if not p1_ok:
        raise SystemExit("P1 transform not installed")
    LP.install_source_stats()
    cfg, args = load_source_cfg(out / "config")
    model, _ = rt.build_native_model(cfg, args)
    model.eval()
    from octta_metrics import unpack_model_output
    tf = octta_data._build_eval_transform(cfg)
    corr = list(rt.CORRUPTIONS)[: a.smoke_domains] if a.smoke_domains else list(rt.CORRUPTIONS)
    summary = {}
    for i, c in enumerate(corr):
        v = lists[c]
        ds = BC.ReplayDataset(v["paths"], v["labels"], tf)
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, drop_last=True)
        L, Y, t0 = [], [], time.perf_counter()
        with torch.no_grad():
            for x, y in dl:
                lo = unpack_model_output(model(x.cuda()))[0]
                L.append(lo.float().cpu().numpy())
                Y.append(y.numpy())
        L, Y = np.concatenate(L), np.concatenate(Y)
        if not np.array_equal(Y, v["labels"]):
            raise SystemExit(f"label order mismatch {c}")
        d = out / f"{i:02d}_{c}"
        d.mkdir()
        np.savez_compressed(d / "outputs.npz", logits=L.astype(np.float16), labels=Y)
        summary[c] = {"acc": float((L.argmax(1) == Y).mean()), "seconds": time.perf_counter() - t0,
                      "sample_id_sha256": rt.paths_hash(v["paths"])}
        print(f"{c} acc {100 * summary[c]['acc']:.2f}", flush=True)
    LP.write_json(out / "SOURCE_MANIFEST.json", {"method": "source", "transform": "P1", "checkpoint": BC.CHECKPOINT_SHA256,
                                                 "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
                                                 "domains": summary, "mean_acc": float(np.mean([s["acc"] for s in summary.values()]))})


if __name__ == "__main__":
    main()

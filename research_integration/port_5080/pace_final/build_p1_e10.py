"""E10 S1 DOCO+P1 cache (seed 1, IN-C, reversed domain order: jpeg_compression ... gaussian_noise), one OOD stream per call.

Same archived runtime and code path as build_p1.py, with only these in-memory changes (frozen/upstream files untouched):
1. Domain order: protocol / runtime CORRUPTIONS (and FROZEN_CONFIG.corruptions) = reversed official order, as p3_common.
   rebind_domains does for Part 3. The harness wrapper run_sm_e10.py applies the identical rebinding (config identity).
2. Replay loader per corruption over the recorded 3060 lists (p1_samples/<stream>.npz, original keys NN_c of the official
   order): each domain keeps exactly its official sample list (native lists depend on corruption and seed only, not on the
   position); every list is hash-checked against the 3060 sample_id_sha256 as in build_p1.py.
  python -B -m research_integration.port_5080.pace_final.build_p1_e10 --stream places365 --output-root <root> [--resume]
Writes <root>/P1/<stream>/domains/00_jpeg_compression ... 14_gaussian_noise and <root>/P1_5080_MANIFEST_<stream>.json.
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

from research_integration.port_5080 import build_p1 as B  # noqa: E402  (installs the archived runtime)
from research_integration.port_5080 import linux_paths as LP  # noqa: E402

rt = B.rt
import numpy as np  # noqa: E402
import torch  # noqa: E402
import octta_data  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

OFFICIAL = tuple(rt.CORRUPTIONS)
S1 = tuple(reversed(OFFICIAL))


def rebind(G=None):
    from research_integration.preprocessing_table1 import protocol as P
    import research_integration.preprocessing_table1.runtime as rtm
    if tuple(P.CORRUPTIONS) not in (OFFICIAL, S1):
        raise SystemExit("unexpected protocol corruption list")
    for m in (P, rtm, rt):
        m.CORRUPTIONS = S1
    P.FROZEN_CONFIG = dict(P.FROZEN_CONFIG, benchmark="imagenet_c_E10_S1_reversed", corruptions=list(S1))
    for m in (rtm, rt):
        if hasattr(m, "FROZEN_CONFIG"):
            m.FROZEN_CONFIG = P.FROZEN_CONFIG
    if G is not None:
        G.DOMAINS = S1
    return {"order": "S1 reversed", "domains": list(S1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True, choices=["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"])
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    if str(Path(a.output_root).resolve()).startswith("/mnt/data_recovery"):
        raise SystemExit("output root on the read-only SSD: refuse")
    if LP.sha256(B.CHECKPOINT) != B.CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    lists = B.load_lists(a.stream)  # keyed by corruption, original NN_c keys (official order)
    rows = []
    for c, v in lists.items():
        ref = json.loads((B.REF / a.stream / "domains" / v["key"] / "metrics.json").read_text(encoding="utf-8"))
        h = rt.paths_hash(v["paths"])
        if h != ref["sample_id_sha256"] or len(v["paths"]) != 9984:
            raise SystemExit(f"{a.stream}/{v['key']}: recorded list does not hash to the 3060 sample_id_sha256")
        rows.append({"corruption": c, "sample_id_sha256": h})
    info = rebind()

    def replay(cfg, severity, corruption_type):
        v = lists[corruption_type]
        ds = B.ReplayDataset(v["paths"], v["labels"], octta_data._build_eval_transform(cfg))
        g = torch.Generator()
        g.manual_seed(int(cfg.RNG_SEED))
        return DataLoader(ds, batch_size=int(cfg.TEST.BATCH_SIZE), shuffle=False, num_workers=4, drop_last=True,
                          worker_init_fn=octta_data.seed_worker, generator=g)

    octta_data.load_eval_with_ood = replay
    source_stats = LP.install_source_stats()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    report = {"status": "SYNTHESISED_FROM_3060_SAMPLE_LISTS_E10_S1", "checkpoint": {"sha256": B.CHECKPOINT_SHA256},
              "sample_manifest": {a.stream: [r for c in S1 for r in rows if r["corruption"] == c]}, "a0_reuse": {},
              "protocol_identity_sha256": None}
    out = Path(a.output_root)
    t0 = time.perf_counter()
    res = rt.run_stream(out, LP.DATA_ROOT, "P1", a.stream, a.resume, report)
    root = out / "P1" / a.stream
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix == ".json")
    LP.write_json(out / f"P1_5080_MANIFEST_{a.stream}.json", {
        "stream": a.stream, "e10": info, "result": res, "runtime_s": time.perf_counter() - t0, "torch": torch.__version__,
        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0), "data_root": str(LP.DATA_ROOT),
        "amendment_A1_source_stats": source_stats,
        "sha256": {str(p.relative_to(out / "P1")).replace("\\", "/"): LP.sha256(p) for p in files}})
    print(json.dumps({"e10": "S1", "stream": a.stream, "result": res.get("status")}))


if __name__ == "__main__":
    main()

"""Part 3 closed-set DOCO+P1 cache (= DOCO+P1 seed 1) for IN-A / IN-R / IN-Sketch / IN-L (PART3_5080_PROMPT.md, Tahap 2.1).

build_p1_closed.py (Part 1) for the new lists (closed_lists_p3.py, Gate 1) with the p3_common patch: same archived runtime
`run_stream`, same checkpoint, transported source statistics (A1), DOCO untouched. IN-L uses the laion_c patch first
(intensity 3, 6 ORDER_1 corruptions, ID_BENCHMARK laion_c) and the E:\\DOCO sample prefix, as Part 2.
The replay loader keeps the native drop_last of the dataset (IN-A/R/Sketch False: last batch of 8; IN-L True).
  python -B -m research_integration.port_5080.build_p1_closed_p3 --dataset imagenet_a --output-root <root> [--resume] [--smoke-domains 1]
Writes <output-root>/P1/places365/... and <output-root>/P1_5080_MANIFEST_places365.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["imagenet_a", "imagenet_r", "imagenet_sketch", "imagenet_l"])
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-domains", type=int)
    a = ap.parse_args(argv)
    from research_integration.port_5080 import p3_common as C
    if str(Path(a.output_root).resolve()).startswith("/mnt/data_recovery"):
        raise SystemExit("output root on the read-only SSD: refuse")
    if C.DS[a.dataset]["laion"]:
        from research_integration.laion_c import patch as _lp  # noqa: F401  archived runtime + LAION constants (as build_p1_laion)
        from research_integration.port_5080 import laion_linux as LL
        LL.use_laion_prefix()
    from research_integration.port_5080 import build_p1 as B  # archived runtime (idempotent), ReplayDataset, checkpoint pin
    from research_integration.port_5080 import linux_paths as LP
    import numpy as np
    import torch
    import octta_data
    from torch.utils.data import DataLoader

    rt = C.rebind_domains(a.dataset)
    if rt is not B.rt:
        raise SystemExit("runtime module mismatch")
    if LP.sha256(B.CHECKPOINT) != B.CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    lists = C.load_lists(a.dataset)
    C.check_lists(a.dataset, lists, LP.to_linux)
    rows = [{"corruption": c, "sample_id_sha256": rt.paths_hash(v["paths"])} for c, v in lists.items()]
    patch_info = C.patch_runtime(a.dataset, rt)
    drop = C.DS[a.dataset]["drop_last"]

    def replay(cfg, severity, corruption_type):
        v = lists[corruption_type]
        ds = B.ReplayDataset(v["paths"], v["labels"], octta_data._build_eval_transform(cfg))
        g = torch.Generator()
        g.manual_seed(int(cfg.RNG_SEED))
        return DataLoader(ds, batch_size=int(cfg.TEST.BATCH_SIZE), shuffle=False, num_workers=4, drop_last=drop,
                          worker_init_fn=octta_data.seed_worker, generator=g)

    octta_data.load_eval_with_ood = replay
    source_stats = LP.install_source_stats()
    if a.smoke_domains:
        rt.CORRUPTIONS = tuple(rt.CORRUPTIONS[: a.smoke_domains])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    report = {"status": "SYNTHESISED_FROM_CLOSED_P3_SAMPLE_LISTS", "checkpoint": {"sha256": B.CHECKPOINT_SHA256},
              "sample_manifest": {C.STORAGE_STREAM: rows}, "a0_reuse": {}, "protocol_identity_sha256": None}
    out = Path(a.output_root)
    t0 = time.perf_counter()
    res = rt.run_stream(out, LP.DATA_ROOT, "P1", C.STORAGE_STREAM, a.resume, report)
    root = out / "P1" / C.STORAGE_STREAM
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix == ".json")
    LP.write_json(out / f"P1_5080_MANIFEST_{C.STORAGE_STREAM}.json", {
        "stream": C.STORAGE_STREAM, "dataset": a.dataset, "closed_set": True, "lists": str(C.list_path(a.dataset)),
        "lists_sha256": LP.sha256(C.list_path(a.dataset)), "patch": patch_info, "result": res,
        "runtime_s": time.perf_counter() - t0, "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0), "data_root": str(LP.DATA_ROOT), "smoke_domains": a.smoke_domains,
        "amendment_A1_source_stats": source_stats,
        "sha256": {str(p.relative_to(out / "P1")).replace("\\", "/"): LP.sha256(p) for p in files}})
    print(json.dumps({"dataset": a.dataset, "closed_set": True, "result": res.get("status")}))


if __name__ == "__main__":
    main()

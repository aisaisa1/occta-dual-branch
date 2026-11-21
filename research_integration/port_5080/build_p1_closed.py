"""Build a closed-set DOCO+P1 cache (ImageNet-C, no OOD) in the same layout as the OCTTA P1 cache (PROTOCOL_CLOSED.md).

Same archived runtime and code path as build_p1.py (`e0028_compat` run_stream), with these in-memory changes only:
1. `octta_data.load_eval_with_ood` -> replay loader over p1_samples/closed_imagenet_c.npz (the native closed-set order,
   verified by closed_lists.py verify), 78 batches x 64 known samples per domain.
2. Count gates: EXPECTED_SAMPLES = EXPECTED_EVALUATED_ID = 4992, EXPECTED_EVALUATED_OOD = 0; the literal 156-batch checks
   in run_official_domain / validate_domain_complete become 78 (closed copies below, otherwise line-for-line identical).
3. Metric parity: ACC only (the native evaluator returns auc = 0.0 when there is no unknown, octta_metrics.get_metrics).
4. cfg.CORRUPTION.NUM_OOD_SAMPLES = 0 after the native config is loaded (DOCO code never reads it; naming only).
DOCO's adaptation, routing and reset semantics are untouched. Upstream files are not modified.
  python -B -m research_integration.port_5080.build_p1_closed --output-root /path/P1CLOSED [--resume] [--smoke-domains 1]
Writes <output-root>/P1/places365/... (storage key only: no OOD file is read) and P1_5080_MANIFEST_places365.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_integration import e0028_compat  # noqa: E402
from research_integration.port_5080 import linux_paths as LP  # noqa: E402
from research_integration.port_5080.build_p1 import CHECKPOINT, CHECKPOINT_SHA256, ReplayDataset  # noqa: E402

rt = e0028_compat.install_runtime()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import octta_data  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

LISTS = LP.HERE / "p1_samples" / "closed_imagenet_c.npz"
N, NB = 4992, 78
STORAGE_STREAM = "places365"


def patch_runtime():
    rt.EXPECTED_SAMPLES, rt.EXPECTED_EVALUATED_ID, rt.EXPECTED_EVALUATED_OOD = N, N, 0
    src_run, src_val = rt.run_official_domain, rt.validate_domain_complete

    def parity_closed(metrics, logits, labels, scores):
        if int((labels >= 0).sum()) != N or int((labels < 0).sum()) != 0:
            raise RuntimeError("closed-set evaluator must receive 4992 known and 0 unknown")
        acc = float((logits.argmax(axis=1) == labels).mean())
        if abs(acc - float(metrics["acc"])) > 1e-7:
            raise RuntimeError(f"captured ACC {acc} != official {metrics['acc']}")
        return acc
    rt._official_metric_parity = parity_closed

    # closed copies: only the literal batch count differs; bodies are fetched from the archived source to stay identical
    import inspect
    code_run = inspect.getsource(src_run).replace("batches != 156", f"batches != {NB}")
    code_val = inspect.getsource(src_val).replace('"batches": 156', f'"batches": {NB}')
    if code_run.count(f"batches != {NB}") != 1 or code_val.count(f'"batches": {NB}') != 1:
        raise RuntimeError("closed patch did not find exactly one 156-batch literal per function")
    ns = rt.__dict__
    exec(compile(code_run, rt.__file__ + ":closed_run_official_domain", "exec"), ns)
    exec(compile(code_val, rt.__file__ + ":closed_validate_domain_complete", "exec"), ns)

    orig_cfg = rt.load_native_config

    def load_cfg_closed(*a, **kw):
        cfg, args = orig_cfg(*a, **kw)
        cfg.defrost()
        cfg.CORRUPTION.NUM_OOD_SAMPLES = 0
        return cfg, args
    rt.load_native_config = load_cfg_closed
    return {"patched": ["EXPECTED_*", "run_official_domain(156->78)", "validate_domain_complete(156->78)",
                        "_official_metric_parity(ACC only)", "load_native_config(NUM_OOD=0)"],
            "run_official_domain_src_sha256": hashlib.sha256(inspect.getsource(src_run).encode()).hexdigest(),
            "validate_domain_complete_src_sha256": hashlib.sha256(inspect.getsource(src_val).encode()).hexdigest()}


def load_lists():
    z = np.load(LISTS, allow_pickle=False)
    out = {}
    for i, c in enumerate(rt.CORRUPTIONS):
        k = f"{i:02d}_{c}"
        out[c] = {"key": k, "paths": z[f"{k}__paths"].tolist(), "labels": z[f"{k}__labels"], "batch_idx": z[f"{k}__batch_idx"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-domains", type=int)
    a = ap.parse_args(argv)
    if LP.sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    lists = load_lists()
    rows = []
    for c, v in lists.items():
        if len(v["paths"]) != N or not np.array_equal(v["batch_idx"], np.repeat(np.arange(NB), 64)) or (v["labels"] < 0).any():
            raise SystemExit(f"{v['key']}: bad closed list")
        rows.append({"corruption": c, "sample_id_sha256": rt.paths_hash(v["paths"])})
    missing = [p for v in lists.values() for p in v["paths"][:64] if not LP.to_linux(p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} first-batch files missing, e.g. {missing[0]}")
    patch_info = patch_runtime()

    def replay(cfg, severity, corruption_type):
        v = lists[corruption_type]
        ds = ReplayDataset(v["paths"], v["labels"], octta_data._build_eval_transform(cfg))
        g = torch.Generator()
        g.manual_seed(int(cfg.RNG_SEED))
        return DataLoader(ds, batch_size=int(cfg.TEST.BATCH_SIZE), shuffle=False, num_workers=4, drop_last=True,
                          worker_init_fn=octta_data.seed_worker, generator=g)

    octta_data.load_eval_with_ood = replay
    source_stats = LP.install_source_stats()
    if a.smoke_domains:
        rt.CORRUPTIONS = tuple(rt.CORRUPTIONS[: a.smoke_domains])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    report = {"status": "SYNTHESISED_FROM_CLOSED_SAMPLE_LISTS", "checkpoint": {"sha256": CHECKPOINT_SHA256},
              "sample_manifest": {STORAGE_STREAM: rows}, "a0_reuse": {}, "protocol_identity_sha256": None}
    out = Path(a.output_root)
    t0 = time.perf_counter()
    res = rt.run_stream(out, LP.DATA_ROOT, "P1", STORAGE_STREAM, a.resume, report)
    root = out / "P1" / STORAGE_STREAM
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix == ".json")
    LP.write_json(out / f"P1_5080_MANIFEST_{STORAGE_STREAM}.json", {
        "stream": STORAGE_STREAM, "closed_set": True, "lists": str(LISTS), "lists_sha256": LP.sha256(LISTS), "patch": patch_info,
        "result": res, "runtime_s": time.perf_counter() - t0, "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0), "data_root": str(LP.DATA_ROOT), "smoke_domains": a.smoke_domains,
        "amendment_A1_source_stats": source_stats,
        "sha256": {str(p.relative_to(out / "P1")).replace("\\", "/"): LP.sha256(p) for p in files}})
    print(json.dumps({"closed_set": True, "result": res.get("status")}))


if __name__ == "__main__":
    main()

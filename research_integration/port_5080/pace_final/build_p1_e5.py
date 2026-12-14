"""E5A DOCO+P1 cache (seed 1) for the unknown-ratio lists of e5_lists.py (r = 0.10 / 0.25; r = 0.75 / 0.90 non-native under
amendment A7 with NUM_EX 1666 / 555, NUM_OOD 5000; IN-C, one OOD stream per call).

Same archived runtime and code path as build_p1.py / build_p1_closed.py (`e0028_compat` run_stream), with only these
in-memory changes (upstream and frozen files untouched):
1. `octta_data.load_eval_with_ood` -> replay loader over 05_unknown_ratio/lists/<rk>/<stream>.npz (native mixture order,
   verified by e5_lists.py gates G1-G4), shuffle False, drop_last True, Generator seeded as the native loader.
2. Count gates: EXPECTED_SAMPLES / EXPECTED_EVALUATED_ID / EXPECTED_EVALUATED_OOD from the list (r 0.10: 5504 / 4952 / 552,
   r 0.25: 6656 / 4992 / 1664); the literal 156-batch checks of run_official_domain / validate_domain_complete become
   86 / 104 (copies of the archived source with that literal replaced, exactly one occurrence each).
3. cfg.CORRUPTION.NUM_OOD_SAMPLES = 555 / 1666 after the native config is loaded (native E5 definition; DOCO never reads it,
   it enters the config identity, which the harness wrapper run_sm_e5.py patches identically).
DOCO adaptation, routing, metrics and reset semantics are unchanged.
  python -B -m research_integration.port_5080.pace_final.build_p1_e5 --ratio r010 --stream places365 --output-root <root> [--resume]
Writes <root>/P1/<stream>/... and <root>/P1_5080_MANIFEST_<stream>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[3]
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

LISTS = Path(os.environ["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS/05_unknown_ratio/lists"
NUM_OOD = {"r010": 555, "r025": 1666, "r075": 5000, "r090": 5000}
NUM_EX = {"r075": 1666, "r090": 555}  # r > 0.5 (amendment A7, E5.rule_gt_0_5): known reduced; r <= 0.5 keeps native NUM_EX


def list_path(rk, stream):
    return LISTS / rk / f"{stream}.npz"


def counts(rk, stream):
    z = np.load(list_path(rk, stream), allow_pickle=False)
    lab = z[f"00_{rt.CORRUPTIONS[0]}__labels"]
    return int(len(lab)), int((lab >= 0).sum()), int((lab < 0).sum())


def patch_runtime(rk, stream):
    n, n_id, n_ood = counts(rk, stream)
    nb = n // 64
    rt.EXPECTED_SAMPLES, rt.EXPECTED_EVALUATED_ID, rt.EXPECTED_EVALUATED_OOD = n, n_id, n_ood
    src_run, src_val = rt.run_official_domain, rt.validate_domain_complete
    code_run = inspect.getsource(src_run).replace("batches != 156", f"batches != {nb}")
    code_val = inspect.getsource(src_val).replace('"batches": 156', f'"batches": {nb}')
    if code_run.count(f"batches != {nb}") != 1 or code_val.count(f'"batches": {nb}') != 1:
        raise RuntimeError("E5 patch did not find exactly one 156-batch literal per function")
    ns = rt.__dict__
    exec(compile(code_run, rt.__file__ + ":e5_run_official_domain", "exec"), ns)
    exec(compile(code_val, rt.__file__ + ":e5_validate_domain_complete", "exec"), ns)
    orig_cfg = rt.load_native_config

    def load_cfg_e5(*a, **kw):
        cfg, args = orig_cfg(*a, **kw)
        cfg.defrost()
        cfg.CORRUPTION.NUM_OOD_SAMPLES = NUM_OOD[rk]
        if rk in NUM_EX:
            cfg.CORRUPTION.NUM_EX = NUM_EX[rk]
        return cfg, args
    rt.load_native_config = load_cfg_e5
    return {"ratio": rk, "samples": n, "known": n_id, "unknown": n_ood, "batches": nb,
            "patched": ["EXPECTED_*", f"run_official_domain(156->{nb})", f"validate_domain_complete(156->{nb})",
                        f"load_native_config(NUM_OOD={NUM_OOD[rk]}" + (f", NUM_EX={NUM_EX[rk]})" if rk in NUM_EX else ")")],
            "run_official_domain_src_sha256": hashlib.sha256(inspect.getsource(src_run).encode()).hexdigest(),
            "validate_domain_complete_src_sha256": hashlib.sha256(inspect.getsource(src_val).encode()).hexdigest()}


def load_lists(rk, stream):
    z = np.load(list_path(rk, stream), allow_pickle=False)
    out = {}
    for i, c in enumerate(rt.CORRUPTIONS):
        k = f"{i:02d}_{c}"
        out[c] = {"key": k, "paths": z[f"{k}__paths"].tolist(), "labels": z[f"{k}__labels"], "batch_idx": z[f"{k}__batch_idx"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", required=True, choices=sorted(NUM_OOD))
    ap.add_argument("--stream", required=True, choices=["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"])
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    if str(Path(a.output_root).resolve()).startswith("/mnt/data_recovery"):
        raise SystemExit("output root on the read-only SSD: refuse")
    if LP.sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    lists = load_lists(a.ratio, a.stream)
    patch_info = patch_runtime(a.ratio, a.stream)
    rows = []
    for c, v in lists.items():
        if len(v["paths"]) != patch_info["samples"] or not np.array_equal(v["batch_idx"], np.repeat(np.arange(patch_info["batches"]), 64)):
            raise SystemExit(f"{v['key']}: bad E5 list")
        rows.append({"corruption": c, "sample_id_sha256": rt.paths_hash(v["paths"])})
    missing = [p for v in lists.values() for p in v["paths"][:64] if not LP.to_linux(p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} first-batch files missing, e.g. {missing[0]}")

    def replay(cfg, severity, corruption_type):
        v = lists[corruption_type]
        ds = ReplayDataset(v["paths"], v["labels"], octta_data._build_eval_transform(cfg))
        g = torch.Generator()
        g.manual_seed(int(cfg.RNG_SEED))
        return DataLoader(ds, batch_size=int(cfg.TEST.BATCH_SIZE), shuffle=False, num_workers=4, drop_last=True,
                          worker_init_fn=octta_data.seed_worker, generator=g)

    octta_data.load_eval_with_ood = replay
    source_stats = LP.install_source_stats()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    report = {"status": "SYNTHESISED_FROM_E5_SAMPLE_LISTS", "checkpoint": {"sha256": CHECKPOINT_SHA256},
              "sample_manifest": {a.stream: rows}, "a0_reuse": {}, "protocol_identity_sha256": None}
    out = Path(a.output_root)
    t0 = time.perf_counter()
    res = rt.run_stream(out, LP.DATA_ROOT, "P1", a.stream, a.resume, report)
    root = out / "P1" / a.stream
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix == ".json")
    LP.write_json(out / f"P1_5080_MANIFEST_{a.stream}.json", {
        "stream": a.stream, "e5": True, "lists": str(list_path(a.ratio, a.stream)), "lists_sha256": LP.sha256(list_path(a.ratio, a.stream)),
        "patch": patch_info, "result": res, "runtime_s": time.perf_counter() - t0, "torch": torch.__version__,
        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0), "data_root": str(LP.DATA_ROOT),
        "amendment_A1_source_stats": source_stats,
        "sha256": {str(p.relative_to(out / "P1")).replace("\\", "/"): LP.sha256(p) for p in files}})
    print(json.dumps({"e5": a.ratio, "stream": a.stream, "result": res.get("status")}))


if __name__ == "__main__":
    main()

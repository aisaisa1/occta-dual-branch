"""Part 3 (PART3_5080_PROMPT.md) shared closed-set layer for IN-A, IN-R, IN-Sketch, IN-L. In-memory patches only.

Same scheme as build_p1_closed.patch_runtime (Part 1 closed IN-C) with the dataset's native counts:
- IN-A / IN-R / IN-Sketch: one domain "<dataset>", 5000 known, 79 batches (78 x 64 + 1 x 8, native drop_last=False).
  The archived runtime checks "156 batches of 64"; the closed copy checks the exact native batch-size sequence instead
  (78 x 64 then 8). Nothing is cut: the last 8 samples are part of the domain.
- IN-L: the six ORDER_1 LAION-C corruptions (laion_c patch: intensity 3, ID_BENCHMARK laion_c), 4992 known, 78 x 64.
The protocol corruption list (protocol.CORRUPTIONS / runtime.CORRUPTIONS / geo_lib.DOMAINS in the harness) is rebound to
the dataset's domains, so the protocol hash, the stream order and the harness domain names follow the dataset.
Roots (writable disk only): $VRDD_5080_ROOT/work_closed_p3/P1CLOSED_<dataset>/P1 (cache, storage key places365) and
$VRDD_5080_ROOT/work_closed_p3/<dataset> (harness runs DOCO_SM/runs/...).
"""
from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAION_CORR = ("mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker")
DS = {
    "imagenet_a": {"domains": ("imagenet_a",), "n": 5000, "nb": 79, "drop_last": False, "laion": False},
    "imagenet_r": {"domains": ("imagenet_r",), "n": 5000, "nb": 79, "drop_last": False, "laion": False},
    "imagenet_sketch": {"domains": ("imagenet_sketch",), "n": 5000, "nb": 79, "drop_last": False, "laion": False},
    "imagenet_l": {"domains": LAION_CORR, "n": 4992, "nb": 78, "drop_last": True, "laion": True},
}
STORAGE_STREAM = "places365"


def list_path(ds):
    return HERE / "p1_samples" / f"closed_{ds}.npz"


def roots(ds):
    base = Path(os.environ["VRDD_5080_ROOT"]) / "work_closed_p3"
    p1, work = base / f"P1CLOSED_{ds}" / "P1", base / ds
    for p in (p1, work):
        if str(p).startswith("/mnt/data_recovery"):
            raise SystemExit(f"Part 3 root on the read-only SSD: {p}")
    return p1, work


def load_lists(ds):
    z = np.load(list_path(ds), allow_pickle=False)
    out = {}
    for i, c in enumerate(DS[ds]["domains"]):
        k = f"{i:02d}_{c}"
        out[c] = {"key": k, "paths": z[f"{k}__paths"].tolist(), "labels": z[f"{k}__labels"], "batch_idx": z[f"{k}__batch_idx"]}
    return out


def batch_sizes(ds):
    c = DS[ds]
    return [64] * (c["n"] // 64) + ([c["n"] % 64] if c["n"] % 64 else [])


def check_lists(ds, lists, to_linux):
    c = DS[ds]
    exp_bidx = np.concatenate([np.full(s, i) for i, s in enumerate(batch_sizes(ds))])
    for v in lists.values():
        if len(v["paths"]) != c["n"] or not np.array_equal(v["batch_idx"], exp_bidx) or (v["labels"] < 0).any():
            raise SystemExit(f"{ds}/{v['key']}: bad closed list")
    missing = [p for v in lists.values() for p in v["paths"][:64] if not to_linux(p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} first-batch files missing, e.g. {missing[0]}")


def rebind_domains(ds, G=None):
    """protocol / runtime corruption list -> dataset domains (IN-L: done by the laion_c patch, checked here)."""
    from research_integration.preprocessing_table1 import protocol as P
    import research_integration.preprocessing_table1.runtime as rt
    doms = DS[ds]["domains"]
    if DS[ds]["laion"]:
        if tuple(P.CORRUPTIONS) != doms or tuple(rt.CORRUPTIONS) != doms or rt.SEVERITY != 3:
            raise SystemExit("LAION patch not active")
    else:
        for m in (P, rt):
            m.CORRUPTIONS = doms
        P.FROZEN_CONFIG = dict(P.FROZEN_CONFIG, benchmark=f"closed_{ds}", corruptions=list(doms))
        if hasattr(rt, "FROZEN_CONFIG"):
            rt.FROZEN_CONFIG = P.FROZEN_CONFIG
    if G is not None:
        G.DOMAINS = doms
    return rt


def patch_runtime(ds, rt):
    c = DS[ds]
    N, NB, drop = c["n"], c["nb"], c["drop_last"]
    rt.EXPECTED_SAMPLES, rt.EXPECTED_EVALUATED_ID, rt.EXPECTED_EVALUATED_OOD = N, N, 0
    rt._P3_BATCH_SIZES = batch_sizes(ds)
    src_run, src_val, src_id = rt.run_official_domain, rt.validate_domain_complete, rt.runtime_config_identity

    def parity_closed(metrics, logits, labels, scores):
        if int((labels >= 0).sum()) != N or int((labels < 0).sum()) != 0:
            raise RuntimeError(f"closed-set evaluator must receive {N} known and 0 unknown")
        acc = float((logits.argmax(axis=1) == labels).mean())
        if abs(acc - float(metrics["acc"])) > 1e-7:
            raise RuntimeError(f"captured ACC {acc} != official {metrics['acc']}")
        return acc
    rt._official_metric_parity = parity_closed

    reps = {
        "run": (src_run, [("if batches != 156 or any(size != 64 for size in capture.batch_sizes):",
                           f"if batches != {NB} or list(capture.batch_sizes) != _P3_BATCH_SIZES:"),
                          ('"drop_last": True,', f'"drop_last": {drop},')]),
        "val": (src_val, [('"batches": 156', f'"batches": {NB}')]),
        "id": (src_id, [('"drop_last": True,', f'"drop_last": {drop},')]),
    }
    shas = {}
    for name, (fn, pairs) in reps.items():
        code = inspect.getsource(fn)
        shas[name] = hashlib.sha256(code.encode()).hexdigest()
        for old, new in pairs:
            if code.count(old) != 1:
                raise RuntimeError(f"p3 patch: {old!r} not found exactly once in {fn.__name__}")
            code = code.replace(old, new)
        exec(compile(code, rt.__file__ + f":p3_{ds}_{fn.__name__}", "exec"), rt.__dict__)

    orig_cfg = rt.load_native_config

    def load_cfg_closed(*a, **kw):
        cfg, args = orig_cfg(*a, **kw)
        cfg.defrost()
        cfg.CORRUPTION.NUM_OOD_SAMPLES = 0
        return cfg, args
    rt.load_native_config = load_cfg_closed
    return {"dataset": ds, "n": N, "batches": NB, "batch_sizes_tail": rt._P3_BATCH_SIZES[-2:], "drop_last": drop,
            "patched": ["EXPECTED_*", f"run_official_domain(156x64 -> native {NB} batches, sizes 64..{rt._P3_BATCH_SIZES[-1]})",
                        f"validate_domain_complete(156->{NB})", f"runtime_config_identity(drop_last {drop})",
                        "_official_metric_parity(ACC only)", "load_native_config(NUM_OOD=0)", "CORRUPTIONS->domains"],
            "src_sha256": shas}

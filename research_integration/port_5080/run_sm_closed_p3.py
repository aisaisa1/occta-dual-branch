"""Part 3 closed-set harness wrapper (PART3_5080_PROMPT.md, Tahap 2.3-2.4). Frozen harness files are not changed.

run_sm_closed.py (Part 1) for IN-A / IN-R / IN-Sketch / IN-L: the harness process applies the same p3_common runtime patch
as the Part 3 cache builder (the stream-start model is compared with the cache INITIAL_STATE), geo_lib.DOMAINS = dataset
domains, closed-set domain_metrics (ACC; auc = 0.0 as the native evaluator without unknowns). IN-L: laion_c.sm_patch first,
as run_sm_laion_linux. VRDD_P1_ROOT / VRDD_WORK_ROOT must be the Part 3 roots of the dataset (part3_chain.sh sets them).
  python -B -m research_integration.port_5080.run_sm_closed_p3 --dataset imagenet_a --run A0 --seed 1 --tag main --domain-index 0
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["imagenet_a", "imagenet_r", "imagenet_sketch", "imagenet_l"])
ap.add_argument("--run", required=True)
ap.add_argument("--domain-index", type=int, required=True)
ap.add_argument("--batches", type=int)
ap.add_argument("--tag", default="main")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

from research_integration.port_5080 import p3_common as C  # noqa: E402

_p1, _work = C.roots(a.dataset)
if Path(os.environ["VRDD_P1_ROOT"]) != _p1 or Path(os.environ["VRDD_WORK_ROOT"]) != _work:
    raise SystemExit(f"VRDD_P1_ROOT/VRDD_WORK_ROOT must be the Part 3 roots {_p1} / {_work}")
from research_integration.geo_full_continual import run_geo as R  # noqa: E402  (installs the archived runtime)
if C.DS[a.dataset]["laion"]:
    from research_integration.laion_c import sm_patch  # noqa: E402,F401
    from research_integration.port_5080 import laion_linux as LL  # noqa: E402
    LL.use_laion_prefix()
rt = C.rebind_domains(a.dataset, R.G)
PATCH = C.patch_runtime(a.dataset, rt)
from research_integration.port_5080 import run_sm_linux as L  # noqa: E402

import numpy as np  # noqa: E402

if L.S.rt is not rt or L.S.G is not R.G or tuple(L.S.G.DOMAINS) != C.DS[a.dataset]["domains"]:
    raise SystemExit("harness runtime / domain list differs from the Part 3 patch")


def domain_metrics_closed(pred, score_ent, mask, labels):
    known = np.asarray(labels) >= 0
    if not known.all():
        raise RuntimeError("closed-set harness received unknown samples")
    acc = float((np.asarray(pred)[known] == np.asarray(labels)[known]).mean())
    m = np.asarray(mask, dtype=bool)
    return {"acc": acc, "auc": 0.0, "h": 0.0, "fa_u": float("nan"), "fr_s": float((~m[known]).mean()),
            "admitted": int(m.sum()), "purity": float((m & known).sum() / max(m.sum(), 1))}


L.S.G.domain_metrics = domain_metrics_closed


def patch_short_last_batch():
    """Amendment P3A-1 (PART3_AMENDMENT_P3A.md): run_sm8.run assumes len(labels) % 64 == 0 and drops the native last
    batch of 8 (IN-A/R/Sketch, drop_last=False). Recompile run in memory with ceil batches; run_sm8.py is unchanged."""
    import ast
    text = Path(L.S.__file__).read_text(encoding="utf-8-sig")
    src = next(ast.get_source_segment(text, n) for n in ast.parse(text).body
               if isinstance(n, ast.FunctionDef) and n.name == "run")
    reps = [("nb = len(labels) // 64", "nb = -(-len(labels) // 64)"),
            ("labels[: nb * 64]", "labels[: min(nb * 64, len(labels))]"),
            ("full = nb * 64 == len(labels)", "full = min(nb * 64, len(labels)) == len(labels)")]
    for old, new in reps:
        if src.count(old) != 1:
            raise RuntimeError(f"P3A-1: {old!r} not found exactly once in run_sm8.run")
        src = src.replace(old, new)
    exec(compile(src, L.S.__file__ + ":p3a1_run", "exec"), L.S.__dict__)
    return "run_sm8.run(P3A-1 ceil batches)"


P3A1 = patch_short_last_batch()

if __name__ == "__main__":
    if a.run not in L.S.ARMS:
        raise SystemExit(f"unknown arm {a.run}")
    L.install(C.STORAGE_STREAM)
    print({"p3_patch": PATCH["patched"] + ["geo_lib.domain_metrics(closed)", P3A1], "dataset": a.dataset}, flush=True)
    L.S.run(a.run, a.domain_index, a.batches, a.tag, a.seed)

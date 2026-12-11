"""Build the 5080 LAION-C intensity-1 P1 cache (DOCO+P1, seed 1) for SM15 stage 2 (amendment A15-L1).

= build_p1_laion.py with laion_c/patch_i1 (intensity 3 -> 1 and protocol doco-table1-laion-p1-v1-i1, in memory) and the
intensity-1 lists p1_samples/laion1_<stream>.npz. build_p1.py itself is imported unchanged.

There is no 3060 intensity-1 cache, so the 3060 metric/hash reference (laion_ref/P1) does not exist. A15-L1 replaces it by:
  (i)  order gate (this file): before the build, each list's sha256 equals laion1_LISTS.json and B.REF is a list-derived
       reference (sample_id_sha256 = paths_hash of the list itself, written under <output-root>/list_ref, marked as such);
       after the build, every domain's cached samples.npz has paths and labels identical to the list, element by element.
       Result: <output-root>/I1_ORDER_GATE_<stream>.json; any mismatch exits non-zero.
  (ii) the existing harness gate (run_sm8: A0 seed 1 reproduces the cache logits and routing mask bitwise, every arm's
       batch-0 bootstrap matches the cache), run by run_stream_laion1.sh.
  python -B -m research_integration.port_5080.build_p1_laion1 --stream places365 --output-root $VRDD_5080_ROOT/LAION1_P1 --resume
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_integration.laion_c import patch_i1 as LPATCH  # noqa: E402  (must precede build_p1)
from research_integration.port_5080 import laion_linux as LL  # noqa: E402

LL.use_laion_prefix()
from research_integration.port_5080 import build_p1 as B  # noqa: E402
import numpy as np  # noqa: E402

if (tuple(B.rt.CORRUPTIONS) != tuple(LL.CORR) or B.rt.SEVERITY != 1 or B.rt.PROTOCOL_VERSION != LPATCH.PROTOCOL_VERSION
        or B.rt.FROZEN_CONFIG.get("severity") != 1):
    raise SystemExit("LAION intensity-1 patch not active in the archived runtime")
LISTS_JSON = LL.HERE / "p1_samples" / "laion1_LISTS.json"


def list_path(stream):
    return LL.HERE / "p1_samples" / f"laion1_{stream}.npz"


def load_lists(stream):
    z = np.load(list_path(stream), allow_pickle=False)
    out = {}
    for i, c in enumerate(B.rt.CORRUPTIONS):
        k = f"{i:02d}_{c}"
        out[c] = {"key": k, "paths": z[f"{k}__paths"].tolist(), "labels": z[f"{k}__labels"], "batch_idx": z[f"{k}__batch_idx"]}
    return out


def arg(name):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else None


def prepare(stream, out_root):
    want = json.loads(LISTS_JSON.read_text(encoding="utf-8"))[stream]["sha256"]
    got = hashlib.sha256(list_path(stream).read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"laion1_{stream}.npz sha256 {got} != laion1_LISTS.json {want}")
    ref = Path(out_root) / "list_ref"
    for c, v in load_lists(stream).items():
        d = ref / stream / "domains" / v["key"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.json").write_text(json.dumps({
            "sample_id_sha256": B.rt.paths_hash(v["paths"]), "source": "list-derived (A15-L1): no 3060 intensity-1 reference",
            "list": list_path(stream).name, "list_sha256": got}, indent=1) + "\n", encoding="utf-8", newline="\n")
    return ref, got


def order_gate(stream, out_root, list_sha):
    lists = load_lists(stream)
    root = Path(out_root) / "P1" / stream / "domains"
    res, ok = {}, True
    for c, v in lists.items():
        f = root / v["key"] / "samples.npz"
        if not f.is_file():
            res[v["key"]] = {"present": False}
            ok = False
            continue
        z = np.load(f, allow_pickle=False)
        pe = bool(np.array_equal(z["paths"].astype(str), np.asarray(v["paths"], dtype=str)))
        le = bool(np.array_equal(z["labels"].astype(np.int64), np.asarray(v["labels"], dtype=np.int64)))
        be = bool(np.array_equal(z["batch_idx"].astype(np.int64), np.asarray(v["batch_idx"], dtype=np.int64)))
        res[v["key"]] = {"present": True, "n": int(len(z["paths"])), "paths_identical": pe, "labels_identical": le,
                         "batch_idx_identical": be}
        ok &= pe and le and be
    rep = {"stream": stream, "list": list_path(stream).name, "list_sha256": list_sha, "gate": "A15-L1 (i) order",
           "pass": bool(ok), "domains": res}
    (Path(out_root) / f"I1_ORDER_GATE_{stream}.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"stream": stream, "order_gate": "PASS" if ok else "FAIL"}))
    return ok


B.load_lists = load_lists

if __name__ == "__main__":
    stream, out_root = arg("--stream"), arg("--output-root")
    if not stream or not out_root:
        raise SystemExit("--stream and --output-root are required")
    if str(out_root).startswith("/mnt/data_recovery") or Path(out_root).resolve() == (Path(os.environ.get("VRDD_5080_ROOT", "")) / "LAION_P1").resolve():
        raise SystemExit(f"refuse output root {out_root} (read-only SSD or the intensity-3 cache)")
    B.REF, list_sha = prepare(stream, out_root)
    B.main()
    if "--smoke-domains" not in sys.argv and not order_gate(stream, out_root, list_sha):
        raise SystemExit(1)
    if "--smoke-domains" in sys.argv:
        order_gate(stream, out_root, list_sha)

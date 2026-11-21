"""Closed-set wrapper around run_sm_linux (PROTOCOL_CLOSED.md, amendment C1). Frozen harness files are not changed.

The SM harness rebuilds the stream-start model through rt.load_native_config and compares its config identity with the
cache INITIAL_STATE. The closed cache was built with NUM_OOD_SAMPLES 0 (build_p1_closed.patch_runtime), so this process
applies the identical runtime patch. In addition geo_lib.domain_metrics computes an entropy AUROC that is undefined
without unknowns; the closed version follows the native evaluator's convention (octta_metrics.get_metrics: auc = 0.0 when
only one class is present), so h = 0 and fa_u = NaN; ACC, fr_s, admitted and purity are unchanged.
  python -B -m research_integration.port_5080.run_sm_closed --stream places365 --run PO_LR --seed 1 --tag main --domain-index 0
"""
from __future__ import annotations

import argparse

import numpy as np

from research_integration.port_5080 import build_p1_closed as BC
from research_integration.port_5080 import run_sm_linux as L

PATCH = BC.patch_runtime()
if L.S.rt is not BC.rt:
    raise SystemExit("harness runtime module differs from the closed builder runtime")
G = L.S.G
_orig_dm = G.domain_metrics


def domain_metrics_closed(pred, score_ent, mask, labels):
    known = np.asarray(labels) >= 0
    if not known.all():
        raise RuntimeError("closed-set harness received unknown samples")
    acc = float((np.asarray(pred)[known] == np.asarray(labels)[known]).mean())
    m = np.asarray(mask, dtype=bool)
    return {"acc": acc, "auc": 0.0, "h": 0.0, "fa_u": float("nan"), "fr_s": float((~m[known]).mean()),
            "admitted": int(m.sum()), "purity": float((m & known).sum() / max(m.sum(), 1))}


G.domain_metrics = domain_metrics_closed

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=L.S.ARMS, required=True)
    ap.add_argument("--domain-index", type=int, required=True)
    ap.add_argument("--batches", type=int)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stream", default="places365", choices=L.RA.STREAMS)
    a = ap.parse_args()
    L.install(a.stream)
    print({"closed_patch": PATCH["patched"] + ["geo_lib.domain_metrics(closed)"]}, flush=True)
    L.S.run(a.run, a.domain_index, a.batches, a.tag, a.seed)

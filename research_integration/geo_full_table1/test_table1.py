"""CPU tests for GEO-T1. Run: CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.geo_full_table1.test_table1"""
import json
from pathlib import Path

import numpy as np

from research_integration.geo_full_continual import geo_lib as G
from research_integration.geo_full_table1 import summarize_table1 as S

P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1")


def test_streams_structure_and_identity():
    summ = json.loads((P1 / "RUNNER_SUMMARY.json").read_text())
    by = {s["marker"]["stream"] if "stream" in s["marker"] else s.get("stream"): s for s in summ["streams"]}
    init = {s: json.loads((P1 / s / "INITIAL_STATE.json").read_text()) for s in S.STREAMS}
    keys = ("initial_prompt_hash", "source_mean_hash", "source_std_hash", "ema_alpha", "fifo_maxlen", "optimizer_defaults", "structural_beta")
    for k in keys:
        assert len({json.dumps(init[s]["runtime_contract"][k]) for s in S.STREAMS}) == 1, k
    for s in S.STREAMS:
        assert json.loads((P1 / s / "RUN_MANIFEST.json").read_text())["status"] == "COMPLETE"
        assert json.loads((P1 / s / "RUN_MANIFEST.json").read_text())["protocol_hash"] == "bdde0a381bc11ce82e822ce9bc46d7a8a8beab32087fc81bd0c2486b2ecb07fd"
        assert (P1 / s / "STREAM_COMPLETE.json").is_file()
        marker = by[s]["marker"]
        assert marker["corruption_order"] == list(G.DOMAINS)
        for i, d in enumerate(G.DOMAINS):
            m = json.loads((P1 / s / "domains" / f"{i:02d}_{d}" / "metrics.json").read_text())
            assert m["batches"] == 156 and m["known_total"] == 4992 and m["unknown_total"] == 4992 and m["domain_index"] == i
            assert m["stream"] == s and m["severity"] == 5 and m["arm"] == "P1" and not m["adaptation_uses_target_labels"]
            assert m["sample_id_sha256"] == marker["domains"][i]["sample_id_sha256"]
            assert m["continual_reset"] == (i == 0)


def test_metric_parity_all_90_domains():
    for s in S.STREAMS:
        for i, d in enumerate(G.DOMAINS):
            ddir = P1 / s / "domains" / f"{i:02d}_{d}"
            z = np.load(ddir / "samples.npz")
            met = json.loads((ddir / "metrics.json").read_text())
            m = G.domain_metrics(z["logits"].argmax(1), z["score_ent"], z["native_routing_mask"], z["labels"])
            assert abs(m["acc"] - met["acc"]) < 1e-7 and abs(m["auc"] - met["auc"]) < 1e-6 and abs(m["h"] - met["h"]) < 1e-6, (s, d)
            assert np.abs(G.neg_entropy(z["logits"]) - z["score_ent"]).max() < 1e-6, (s, d)


def test_aggregation_rule():
    dom = {s: [{"acc": 0.6, "auc": 0.8 + 0.01 * j, "h": 0.7 + 0.001 * j} for j in range(15)] for s in S.STREAMS}
    agg = S.aggregate(dom)
    assert abs(agg["Avg ACC"] - 60.0) < 1e-9
    assert abs(agg["H-score"] - 100 * np.mean([0.7 + 0.001 * j for j in range(15)])) < 1e-9  # mean of 90 domain H


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

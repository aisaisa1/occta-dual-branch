"""CPU tests. Run: python -B -m research_integration.geo_full_continual.test_geo"""
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from research_integration.geo_full_continual import geo_lib as G

P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365\domains")


def test_top_k_edges_and_ties():
    s = np.array([0.5, 0.9, 0.9, 0.1])
    assert G.top_k_mask(s, 0).sum() == 0 and G.top_k_mask(s, 4).all()
    assert list(np.flatnonzero(G.top_k_mask(s, 1))) == [1]  # tie 0.9/0.9 -> smaller index first (stable)
    assert list(np.flatnonzero(G.top_k_mask(s, 2))) == [1, 2]
    for bad in (-1, 5):
        try:
            G.top_k_mask(s, bad)
            raise AssertionError
        except ValueError:
            pass


def test_support_formula_equals_calibrate_knn():
    from research_integration.utility_hierarchical_routing.p3b_core.calibrate_p3b import knn_support
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(64, 768)).astype(np.float32)
    pool = rng.normal(size=(500, 768)).astype(np.float32)
    pool_n = pool / np.linalg.norm(pool, axis=1, keepdims=True)
    a = G.knn_support(torch.from_numpy(feats), torch.nn.functional.normalize(torch.from_numpy(pool), dim=1))
    b = knn_support(feats, pool_n)
    assert np.allclose(a, b, atol=1e-6)


def test_no_labels_in_selection():
    for f in (G.knn_support, G.top_k_mask):
        assert not any("label" in p for p in inspect.signature(f).parameters)


def test_metric_parity_with_cached_p1_all_domains():
    for i, d in enumerate(G.DOMAINS):
        ddir = P1 / f"{i:02d}_{d}"
        z = np.load(ddir / "samples.npz")
        met = json.loads((ddir / "metrics.json").read_text())
        ne = G.neg_entropy(z["logits"])
        assert np.array_equal(ne, z["score_ent"]) or np.abs(ne - z["score_ent"]).max() < 1e-6, d
        m = G.domain_metrics(z["logits"].argmax(1), z["score_ent"], z["native_routing_mask"], z["labels"])
        # official values are float32 GPU computations; tolerances = runtime _official_metric_parity (ACC 1e-7, AUC 1e-6)
        assert abs(m["acc"] - met["acc"]) < 1e-7 and abs(m["auc"] - met["auc"]) < 1e-6 and abs(m["h"] - met["h"]) < 1e-6, (d, m, met)
        assert m["admitted"] == met["native_route_count"]


def test_decide():
    D = G.DOMAINS
    v = G.decide({d: {"h": 1.0} for d in D}, {"h": 1.0, "auc": 0.0, "acc": 1.0, "fa_u": 0.0})[0]
    assert v == "CONTINUAL BENEFIT SUPPORTED"
    assert G.decide({d: {"h": -1.0} for d in D}, {"h": -1.0, "auc": 0, "acc": 0, "fa_u": 0})[0] == "CONTINUAL BENEFIT NOT SUPPORTED"
    assert G.decide({d: {"h": 0.3} for d in D}, {"h": 0.3, "auc": 0, "acc": 0, "fa_u": 0})[0] == "INCONCLUSIVE"
    assert G.decide({d: {"h": 1.0} for d in D}, {"h": 1.0, "auc": -1.0, "acc": 2, "fa_u": 0})[1]["acc_for_auroc_trade_flag"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

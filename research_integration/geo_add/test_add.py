"""CPU tests for GEO-ADD. Run: CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.geo_add.test_add"""
from pathlib import Path

import numpy as np

from research_integration.geo_add import add_lib as A
from research_integration.geo_full_continual import geo_lib as G

REPO = Path(__file__).resolve().parents[2]
STREAMS = ("places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco")


def _geo_dir(s):
    return (REPO / "research_integration/geo_full_continual/runs/main/GEO") if s == "places365" else \
        (REPO / "research_integration/geo_full_table1/runs/main" / s / "GEO")


def test_invariants_synthetic():
    rng = np.random.default_rng(0)
    for trial in range(3000):
        n = 64
        native = rng.random(n) < rng.uniform(0, 1)
        support = rng.random(n).astype(np.float32)
        if trial % 7 == 0:
            support = np.round(support, 1)  # ties: stable order must be honoured
        t, inn, out = A.decompose(native, support)
        assert inn.sum() == out.sum() and not (inn & native).any() and (out <= native).all()
        assert np.array_equal(t, (native & ~out) | inn)
        for arm in A.ARMS:
            mask, info = A.arm_mask(arm, native, support, "textures", 3, trial)
            assert A.check_mask(arm, mask, native, info), (arm, trial)
        add, _ = A.arm_mask("ADD", native, support)
        drop, _ = A.arm_mask("DROP", native, support)
        geo, _ = A.arm_mask("GEO", native, support)
        assert np.array_equal(geo, G.top_k_mask(support, int(native.sum())))
        assert np.array_equal(add & ~native, inn) and np.array_equal(native & ~drop, out)
        ar, _ = A.arm_mask("ADD_RAND", native, support, "textures", 3, trial)
        assert not (ar & ~native & native).any() and (ar >= native).all()


def test_add_rand_deterministic_and_label_free():
    native = np.zeros(64, bool); native[:30] = True
    support = np.linspace(1, 0, 64)[::-1].copy()  # support favours rejected -> m = 30
    a, _ = A.arm_mask("ADD_RAND", native, support, "places365", 0, 5)
    b, _ = A.arm_mask("ADD_RAND", native, support, "places365", 0, 5)
    c, _ = A.arm_mask("ADD_RAND", native, support, "places365", 0, 6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.sum() == 60


def test_geo_arm_reproduces_recorded_geo_masks_all_90_domains():
    """On GEO's own recorded trajectory (own, support), arm GEO must equal the mask GEO actually used, batch by batch."""
    tot = {"batches": 0, "m": 0}
    for s in STREAMS:
        for i, d in enumerate(G.DOMAINS):
            z = np.load(_geo_dir(s) / f"{i:02d}_{d}" / "outputs.npz")
            own, sup, used = z["own"].reshape(-1, 64), z["support"].reshape(-1, 64), z["used"].reshape(-1, 64)
            for b in range(own.shape[0]):
                geo, info = A.arm_mask("GEO", own[b], sup[b])
                assert np.array_equal(geo, used[b]), (s, d, b)
                tot["batches"] += 1
                tot["m"] += info["m"]
    assert tot["batches"] == 6 * 15 * 156
    print("  recorded GEO masks reproduced:", tot["batches"], "batches; mean m =", round(tot["m"] / tot["batches"], 2))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

"""GEO-ADD factorial admission masks (PROTOCOL.md §2). Pure functions; no labels anywhere.

N  = native DOCO mask on the arm's own state (K = |N|)
T  = top-K(support) over the batch (GEO_K selection, stable)
In = T & ~N, Out = N & ~T, m = |In| = |Out|
GEO      : T                  (= (N \\ Out) | In)   equivalence arm
ADD      : N | In
DROP     : N & ~Out           (= N & T)
ADD_RAND : N | R_m,  R_m = m indices drawn uniformly without replacement from ~N (numpy RNG, never torch)
"""
import numpy as np

from research_integration.geo_full_continual import geo_lib as G

ARMS = ("GEO", "ADD", "DROP", "ADD_RAND")
RAND_SEED = 20261116
STREAM_ID = {"places365": 0, "textures": 1, "inaturalist": 2, "sun": 3, "ssb_hard": 4, "ninco": 5}


def decompose(native, support):
    native = np.asarray(native, dtype=bool)
    t = G.top_k_mask(support, int(native.sum()))
    return t, t & ~native, native & ~t


def rand_rng(stream, index, batch):
    return np.random.default_rng(np.random.SeedSequence([RAND_SEED, STREAM_ID[stream], int(index), int(batch)]))


def arm_mask(arm, native, support, stream=None, index=None, batch=None):
    native = np.asarray(native, dtype=bool)
    t, inn, out = decompose(native, support)
    m = int(inn.sum())
    if arm == "GEO":
        mask = t
    elif arm == "ADD":
        mask = native | inn
    elif arm == "DROP":
        mask = native & ~out
    elif arm == "ADD_RAND":
        cand = np.flatnonzero(~native)
        pick = rand_rng(stream, index, batch).choice(cand, size=m, replace=False) if m else np.array([], dtype=int)
        mask = native.copy()
        mask[pick] = True
    else:
        raise ValueError(arm)
    return mask, {"K_native": int(native.sum()), "m": m, "n_in": int(inn.sum()), "n_out": int(out.sum()), "n_used": int(mask.sum())}


def check_mask(arm, mask, native, info):
    """Structural invariants per arm (gate)."""
    k, m = info["K_native"], info["m"]
    if arm == "GEO":
        return int(mask.sum()) == k
    if arm in ("ADD", "ADD_RAND"):
        return bool((mask >= native).all()) and int(mask.sum()) == k + m
    if arm == "DROP":
        return bool((mask <= native).all()) and int(mask.sum()) == k - m
    return False

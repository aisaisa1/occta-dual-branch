"""Label-free matched-capacity admission rules for UHR-P3b (see ../METHOD_FORMULATION.md).

Every rule returns exactly K admitted indices (K = native P1 count of the batch) from per-sample,
label-free evidence computed with the arm's own current state:
  support s_i  : mean top-10 cosine of the frozen raw CLS to 20k clean source features (geometry)
  msp_i        : max softmax of the prompted logits (confidence)
  hk_i         : hierarchical CP hop level k* (nested ancestor sets, alpha=.05, source-calibrated tau)
  shk_i        : the same with a shuffled class->WordNet map
  flat_i       : flat LAC CP set size (alpha=.05), 1001 if empty
  group3_i     : predicted-leaf ancestor group at 3 upward hops (for redundancy control)
"""
import numpy as np

H_TOL = 3  # tolerate leaf ambiguity within 3 upward WordNet hops (a priori; E0 "near" = path <= 5)
DIVERSITY_GAMMA = 1.0


def _top(score, k, eligible=None):
    """Indices of the top-k by score; eligible ones first, then the remaining by the same score."""
    order = np.argsort(-score, kind="stable")
    if eligible is None:
        return order[:k], k
    first = [i for i in order if eligible[i]]
    rest = [i for i in order if not eligible[i]]
    picked = (first + rest)[:k]
    return np.asarray(picked, dtype=int), min(len(first), k)


def _diverse(score, k, groups, eligible):
    """Greedy: pick max score / (1 + gamma * n_already_picked_in_group); eligible first, then fill."""
    picked, counts = [], {}
    n_elig = 0
    for pool_mask in (eligible, ~eligible):
        cand = list(np.flatnonzero(pool_mask))
        while cand and len(picked) < k:
            adj = [score[i] / (1 + DIVERSITY_GAMMA * counts.get(groups[i], 0)) for i in cand]
            j = cand.pop(int(np.argmax(adj)))
            picked.append(j)
            counts[groups[j]] = counts.get(groups[j], 0) + 1
            if pool_mask is eligible:
                n_elig += 1
    return np.asarray(picked, dtype=int), n_elig


def select(rule, k, ev, cal, rng):
    n = len(ev["support"])
    s, msp = ev["support"], ev["msp"]
    geo_ok = s >= cal["support_q05"]
    hier_ok = ev["hk"] <= H_TOL
    shuf_ok = ev["shk"] <= H_TOL
    flat_ok = (ev["flat"] >= 1) & (ev["flat"] <= cal["flat_tol"])
    if rule == "RANDOM_K":
        return rng.choice(n, k, replace=False), k
    if rule == "CONF_K":
        return _top(msp, k)
    if rule == "GEO_K":
        return _top(s, k)
    if rule == "HIER_K":  # hierarchy only: tolerable sets first, ranked by confidence
        return _top(msp, k, hier_ok)
    if rule == "GH_K":  # core: geometric support AND hierarchical tolerance, ranked by support
        return _top(s, k, geo_ok & hier_ok)
    if rule == "GFLAT_K":
        return _top(s, k, geo_ok & flat_ok)
    if rule == "GSHUF_K":
        return _top(s, k, geo_ok & shuf_ok)
    if rule == "GHU_K":  # core + utility proxy (redundancy control over hierarchical groups)
        return _diverse(s, k, ev["group3"], geo_ok & hier_ok)
    if rule == "GU_K":  # geometry + utility proxy over predicted leaves (no hierarchy)
        return _diverse(s, k, ev["pred"], geo_ok)
    raise ValueError(rule)

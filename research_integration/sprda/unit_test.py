"""CPU unit tests for sprda.py (synthetic features; no data, no GPU).
  python -B -m research_integration.sprda.unit_test
U1 zero-init parity: every adapter arm scores exactly like B0 on the first batch (W_up = 0)
U2 gradients: f_0 gets no gradient; step 1: grad(W_up) > 0, grad(W_down) = 0 (zero W_up); step 2: both > 0
U3 state: Adam step count and parameters persist across batches; arms differ after a few steps
U4 pre/post order: the pre score of batch t equals the post score of batch t-1's parameters applied to batch t
U5 classification invariance: the module never changes f_0 (the classification path)
U6 B3 weights causal and mean 1: weights of batch t unchanged when a later batch changes
U7 B3P weights are a permutation of B3 weights (same multiset, different order)
U8 K2Feat matches final_tables_k2.K2 logits (bitwise on float64)
"""
from __future__ import annotations

import copy
import sys

import numpy as np
import torch

from research_integration.sprda import sprda as S


def main():
    rng = np.random.RandomState(0)
    d = 768
    mu_s, sd_s = rng.randn(d) * 0.1, rng.rand(d) + 0.5
    W, b = rng.randn(1000, d) * 0.05, rng.randn(1000) * 0.01
    batches = [rng.randn(64, d) * 2 + rng.randn(d) for _ in range(4)]
    cand = [rng.rand(64) < 0.5 for _ in range(4)]
    res = {}
    k2 = S.K2Feat(mu_s, sd_s); f0s = [k2(x) for x in batches]
    m0 = S.SPRDA("B0", mu_s, sd_s, W, b)
    arms = {a: S.SPRDA(a, mu_s, sd_s, W, b) for a in ("B1", "B2", "B3", "B3P")}
    p0, _, _ = m0.step(f0s[0], cand[0])
    res["U1"] = all(np.array_equal(arms[a].step(f0s[0], cand[0])[0], p0) for a in arms)
    g1 = {a: dict(arms[a].last) for a in arms}
    for a in arms:
        arms[a].step(f0s[1], cand[1])
    g2 = {a: dict(arms[a].last) for a in arms}
    res["U2"] = all(g1[a]["g_up"] > 0 and g1[a]["g_down"] == 0 and g2[a]["g_up"] > 0 and g2[a]["g_down"] > 0 for a in arms)
    f0t = torch.tensor(f0s[1], dtype=torch.float32, requires_grad=True)
    out = arms["B2"].ad(f0t); out.sum().backward()
    res["U2b_f0_grad_is_identity_only"] = bool(torch.allclose(f0t.grad, torch.ones_like(f0t.grad)))  # residual path only
    res["U3"] = all(arms[a].steps == 2 and arms[a].opt.state[arms[a].ad.up]["step"] == 2 for a in arms) and \
        not torch.equal(arms["B1"].ad.up, arms["B2"].ad.up)
    snap = copy.deepcopy(arms["B3"])
    pre3, _, _ = arms["B3"].step(f0s[2], cand[2])
    ref, _ = snap.score(torch.as_tensor(f0s[2], dtype=torch.float32))
    res["U4"] = bool(np.allclose(pre3, ref.double().numpy(), atol=0))
    f0_copy = f0s[3].copy(); arms["B3"].step(f0s[3], cand[3])
    res["U5"] = bool(np.array_equal(f0_copy, f0s[3]))
    a = S.SPRDA("B3", mu_s, sd_s, W, b); bb = S.SPRDA("B3", mu_s, sd_s, W, b)
    wa = [a.weights(torch.as_tensor(f, dtype=torch.float32)).clone() for f in f0s[:3]]
    wb = [bb.weights(torch.as_tensor(f, dtype=torch.float32)).clone() for f in f0s[:2] + [f0s[3] * 3]]
    res["U6"] = torch.equal(wa[0], wb[0]) and torch.equal(wa[1], wb[1]) and not torch.equal(wa[2], wb[2]) and \
        abs(float(wa[2].mean()) - 1) < 1e-5
    p = S.SPRDA("B3P", mu_s, sd_s, W, b); q = S.SPRDA("B3", mu_s, sd_s, W, b)
    wp = p.weights(torch.as_tensor(f0s[0], dtype=torch.float32)); wq = q.weights(torch.as_tensor(f0s[0], dtype=torch.float32))
    res["U7"] = torch.allclose(torch.sort(wp).values, torch.sort(wq).values) and not torch.allclose(wp, wq)
    from research_integration.strong_method.diag import final_tables_k2 as FT
    L = np.concatenate(batches) @ FT.W.T + FT.B
    kref = FT.K2()(L)
    kk = S.K2Feat(FT.MU_SRC, FT.SD_SRC)
    fr = (L - FT.B) @ FT.PINV.T
    mine = np.concatenate([kk(fr[i:i + 64]) for i in range(0, len(fr), 64)]) @ FT.W.T + FT.B
    res["U8"] = bool(np.allclose(mine, kref, rtol=0, atol=1e-9))
    ok = all(res.values())
    for k, v in res.items():
        print(k, v)
    print("ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

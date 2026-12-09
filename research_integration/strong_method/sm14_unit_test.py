"""CPU unit test for PROTOCOL_SM14_DACL (synthetic tensors; no checkpoint, no GPU).
  python -B -m research_integration.strong_method.sm14_unit_test
Writes logs/sm14_unit_test.json; exit 1 on any failure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from research_integration.strong_method import make_run_sm14 as M
from research_integration.strong_method import sm14_dacl as D

HERE = Path(__file__).resolve().parent
res = {}


def check(name, ok, info=""):
    res[name] = {"pass": bool(ok), "info": info}
    print(("PASS " if ok else "FAIL ") + name, info)


def ref_k2(L, W, b, mu_src, sd_src):
    """Independent copy of final_tables_k2.K2 (one stream, fp16 logits)."""
    W, b = W.astype(np.float64), b.astype(np.float64)
    f = (L.astype(np.float16).astype(np.float64) - b) @ np.linalg.pinv(W).T
    out = np.empty_like(f); mu_s = sd_s = None
    for i in range(0, len(f), 64):
        x = f[i:i + 64]; mu, sd = x.mean(0), x.std(0) + 1e-6
        mu_s = mu if mu_s is None else 0.9 * mu_s + 0.1 * mu
        sd_s = sd if sd_s is None else 0.9 * sd_s + 0.1 * sd
        out[i:i + 64] = (x - mu_s) / sd_s * sd_src + mu_src
    return out @ W.T + b, f


def main():
    rng = np.random.default_rng(0)
    d, k = 48, 100
    W = rng.normal(size=(k, d)).astype(np.float32); b = rng.normal(size=k).astype(np.float32)
    mu_src, sd_src = rng.normal(size=d), rng.uniform(0.5, 2, size=d)
    L = (rng.normal(size=(64 * 7, d)) * 3 + 1) @ W.T.astype(np.float64) + b

    # U0 generator reproducible and file on disk current
    check("U0_generator_matches_file", M.generate() == (HERE / "run_sm14.py").read_text(encoding="utf-8"))

    # U1 K2State == reference, block-wise and split across calls (domain boundaries)
    ref, f = ref_k2(L, W, b, mu_src, sd_src)
    s = D.K2State(W, b, mu_src, sd_src)
    got = np.concatenate([s.update(L[:192]), s.update(L[192:])])
    check("U1_k2_equals_reference", np.max(np.abs(got - ref)) < 1e-9, f"max {np.max(np.abs(got - ref)):.2e}")

    # U2 affine() reproduces the last block's K2 features
    s2 = D.K2State(W, b, mu_src, sd_src); s2.update(L[:128])
    a, c = s2.affine()
    fk = (f[64:128] - s2.mu) / s2.sd * sd_src + mu_src
    check("U2_affine_equals_k2_features", np.max(np.abs(a * f[64:128] + c - fk)) < 1e-9)
    check("U2b_affine_none_before_first_block", D.K2State(W, b, mu_src, sd_src).affine() is None)

    # U3 dacl_rho: invariant to adding DINOv2 energy and constants; +-1 for proportional residuals; grad only to eA
    g = torch.Generator().manual_seed(0)
    eD = torch.randn(64, generator=g, dtype=torch.float64)
    eV = torch.randn(64, generator=g, dtype=torch.float64) + 0.7 * eD
    eA = (torch.randn(64, generator=g, dtype=torch.float64) + 0.5 * eD).requires_grad_(True)
    r0, ok0 = D.dacl_rho(eA, eV, eD)
    r1, _ = D.dacl_rho(eA + 3.0 * eD + 5.0, eV, eD)
    check("U3_invariant_to_dino_component", ok0 and abs(float(r0) - float(r1)) < 1e-10, f"{float(r0):.6f} {float(r1):.6f}")
    rv = eV - eV.mean() - ((eV - eV.mean()) * (eD - eD.mean())).sum() / ((eD - eD.mean()) ** 2).sum() * (eD - eD.mean())
    r2, _ = D.dacl_rho((2 * rv + 4 * eD).requires_grad_(True), eV, eD)
    check("U3b_rho_one_for_proportional_residuals", abs(float(r2) - 1) < 1e-10, f"{float(r2):.12f}")
    (r0 ** 2).backward()
    check("U3c_grad_reaches_eA", eA.grad is not None and float(eA.grad.abs().sum()) > 0)
    _, okc = D.dacl_rho(eA.detach(), torch.ones(64, dtype=torch.float64), eD)
    check("U3d_constant_eV_skipped", okc is False)

    # U4 add_term: lambda 0 returns the same object; lambda > 0 adds lambda * rho^2
    base = torch.tensor(2.5, dtype=torch.float64)
    ctx = {"eV": eV, "eD": eD}
    log = {}
    out0 = D.add_term(base, eA.detach(), ctx, 0.0, log)
    check("U4_lambda0_identity", out0 is base and log["dacl_ok"] is True)
    out1 = D.add_term(base, eA.detach(), ctx, 10.0, {})
    check("U4b_lambda10_adds_term", abs(float(out1) - (2.5 + 10 * float(r0) ** 2)) < 1e-10)

    # U5 in-graph energy == numpy K2 energy (float32 tolerance) and in_loop guards
    head = torch.nn.Linear(d, k).double()
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(W.astype(np.float64))); head.bias.copy_(torch.from_numpy(b.astype(np.float64)))
    fA = torch.from_numpy(f[64:128])
    eg = D.energy_k2(head, fA, torch.from_numpy(a), torch.from_numpy(c))
    en = D.lse_np(fk @ W.T.astype(np.float64) + b)
    check("U5_energy_graph_equals_numpy", np.max(np.abs(eg.detach().numpy() - en)) < 1e-8)

    class V:
        pass
    v = V(); v.head = head
    model = V()
    x = torch.zeros(64, 3, 2, 2)
    model._sm14_ctx = {"x": x, "eV": eV, "eD": eD, "a": torch.from_numpy(a), "c": torch.from_numpy(c)}
    feats = torch.from_numpy(f[64:128]).unsqueeze(1).requires_grad_(True)
    lg = {}
    out = D.in_loop(model, v, feats, x, base, 1.0, lg)
    check("U5b_in_loop_adds_term", float(out) > 2.5 and lg["dacl_ok"] is True)
    out.backward()
    check("U5c_grad_reaches_features", feats.grad is not None and float(feats.grad.abs().sum()) > 0)
    try:
        D.in_loop(model, v, feats, x[:32], base, 1.0, {})
        check("U5d_rejects_partial_batch", False)
    except RuntimeError:
        check("U5d_rejects_partial_batch", True)
    model._sm14_ctx = dict(model._sm14_ctx, a=None)
    lg = {}
    check("U5e_no_state_no_term", D.in_loop(model, v, feats, x, base, 1.0, lg) is base and lg["dacl_ok"] is False)

    # U6 Linux runner allowlist
    rl = (HERE.parent / "port_5080/run_sm_linux.py").read_text(encoding="utf-8")
    check("U6_linux_allowlist", '"run_sm14"' in rl)

    allp = all(v["pass"] for v in res.values())
    (HERE / "logs").mkdir(exist_ok=True)
    (HERE / "logs/sm14_unit_test.json").write_text(json.dumps({"all_pass": allp, "tests": res}, indent=1),
                                                    encoding="utf-8", newline="\n")
    print("ALL PASS" if allp else "FAILED")
    sys.exit(0 if allp else 1)


if __name__ == "__main__":
    main()

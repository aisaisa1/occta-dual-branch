"""E0023 post-hoc mechanism audit of E0021 (P3b DEV). Exploratory; does not modify P3b.

Deterministically replays every P3b arm (same code path, rules, constants, rng) and logs per window batch:
the label-free evidence of all 64 images, the arm's actual mask, the counterfactual masks of every other
rule at the same state, and the eligibility sets. Replay fidelity is proven by bitwise equality of the
probe logits after 10 and 20 steps with the original E0021 `probe_outputs.npz`.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from research_integration.hguc_e0 import update_e0 as e0
from research_integration.hguc_e0.run_e0 import CACHE, CORRUPTIONS, domain_path
from research_integration.hguc_e0.serialization import report
from research_integration.hguc_e1.run_e1 import restore
from research_integration.oracle_ub.run_ub import evaluate, snapshot, step
from research_integration.utility_hierarchical_routing.p3b_core.admission_rules import H_TOL, select
from research_integration.utility_hierarchical_routing.p3b_core.run_p3b import EVAL_AFTER, LAYOUT, RULES, WINDOW, Evidence

P3B = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
CF_RULES = [r for r in RULES if r not in ("NATIVE", "RANDOM_K")]
FIELDS = ("support", "msp", "hk", "shk", "flat", "pred", "group3")


def eligibility(ev, cal):
    geo = ev["support"] >= cal["support_q05"]
    hier = ev["hk"] <= H_TOL
    shuf = ev["shk"] <= H_TOL
    flat = (ev["flat"] >= 1) & (ev["flat"] <= cal["flat_tol"])
    return {"geo": geo, "hier": hier, "shuf": shuf, "flat": flat, "GH": geo & hier, "GFLAT": geo & flat, "GSHUF": geo & shuf}


def main(domain):
    out = HERE / "replay" / domain
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    orig = np.load(P3B / "dev" / domain / "probe_outputs.npz")
    cal = json.loads((P3B / "source_calibration.json").read_text(encoding="utf-8"))
    index, start = CORRUPTIONS.index(domain), LAYOUT[domain]
    window = list(range(start, start + WINDOW))
    initial = json.loads((CACHE / "places365/INITIAL_STATE.json").read_text(encoding="utf-8"))
    e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, out
    model, cfg = e0.make_model(initial, domain_path("places365", index - 1) / "boundary_state.pt")
    with np.load(domain_path("places365", index) / "samples.npz", allow_pickle=False) as z:
        paths, labels = z["paths"], z["labels"]
        cl, cm = z["logits"].copy(), z["native_routing_mask"].astype(bool)
    tf = e0.p1_build_eval_transform(cfg)
    sl = lambda b: slice(b * 64, (b + 1) * 64)  # noqa: E731
    for b in range(start):
        assert step(model, "NONE", e0.batches(paths, labels, tf, [b])[0], cm[sl(b)], cl[sl(b)])["logits_bitwise_p1"]
    evidence = Evidence(cal)
    wb = e0.batches(paths, labels, tf, window)
    probe = e0.batches(paths, labels, tf, list(range(start + WINDOW, start + WINDOW + 16)))
    pimg, plab = torch.cat([p[0] for p in probe]), np.concatenate([p[1] for p in probe])
    assert np.array_equal(plab, orig["labels"])
    snap = snapshot(model)
    arrays = {"labels": np.stack([b[1] for b in wb]), "native_p1": np.stack([cm[sl(b)] for b in window])}
    fidelity = {}
    t0 = time.perf_counter()
    for rule in RULES:
        restore(model, cfg, snap)
        rng = np.random.default_rng(5000)  # identical to E0021 (rng_offset 0)
        rec = {f: [] for f in FIELDS}
        rec.update(mask=[], **{f"cf_{r}": [] for r in CF_RULES}, **{f"elig_{k}": [] for k in ("geo", "hier", "shuf", "flat", "GH", "GFLAT", "GSHUF")})
        for k, (b, batch) in enumerate(zip(window, wb), start=1):
            ev = evidence(model, batch[0].cuda())
            native = cm[sl(b)]
            kt = int(native.sum())
            if rule == "NATIVE":
                mask = native.copy()
            else:
                idx, _ = select(rule, kt, ev, cal, rng)
                mask = np.zeros(64, dtype=bool)
                mask[idx] = True
            for r in CF_RULES:  # counterfactual selections at this state (deterministic rules only)
                idx, _ = select(r, kt, ev, cal, None)
                m = np.zeros(64, dtype=bool)
                m[idx] = True
                rec[f"cf_{r}"].append(m)
            for key, val in eligibility(ev, cal).items():
                rec[f"elig_{key}"].append(val)
            for f in FIELDS:
                rec[f].append(np.asarray(ev[f]))
            rec["mask"].append(mask)
            row = step(model, "NONE", batch, mask, cl[sl(b)])
            if rule == "NATIVE":
                assert row["logits_bitwise_p1"]
            if k in EVAL_AFTER:
                _, lg, mk = evaluate(model, pimg, plab)
                fidelity[f"{rule}_{k}"] = bool(np.array_equal(lg, orig[f"{rule}_{k}_logits"]) and np.array_equal(mk, orig[f"{rule}_{k}_mask"]))
        for key, v in rec.items():
            arrays[f"{rule}__{key}"] = np.stack(v)
        report(out / "fidelity.json", {"fidelity": fidelity, "elapsed_s": time.perf_counter() - t0})
    np.savez_compressed(out / "audit_arrays.npz", **arrays)
    ok = all(fidelity.values())
    report(out / "fidelity.json", {"fidelity": fidelity, "all_bitwise_equal_to_E0021": ok, "elapsed_s": time.perf_counter() - t0})
    print(domain, "replay fidelity", ok)
    if not ok:
        raise RuntimeError("replay differs from E0021; audit arrays must not be used")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=("shot_noise", "defocus_blur", "glass_blur"))
    main(ap.parse_args().domain)

"""PART 11 C (amendment A11): rho / delta sensitivity of full PACE on LAION-C (CPU replay, read-only).

Full PACE = A111 = (logsm K2(V) + logsm D)/2 for the class, RunningZ(lse K2(V)) + RunningZ(lse D) for the score, exactly the
tables_part2 / PART 8 path: K2 = posthoc.K2G(rho) on W+(z - b) (rho 0.9 == final_tables_k2.K2), RunningZ / logsm / lse from
dual_backbone.final_system, whose EMA momentum is the module constant MOM (= RunningZ delta, default 0.99); it is set per
config here and restored afterwards. Data: LAION-C intensity 3, 6 OOD streams x 6 domains, seeds 1-3, stored PO_LR and
DINOv2 logits (tables_part2.BENCH["laion_c"]). One factor at a time: rho in {0.8, 0.9, 0.95} at delta 0.99, delta in
{0.95, 0.99, 0.995} at rho 0.9 (5 distinct configs). Gate C3: the default reproduces LAION-C PACE H 35.0347 to 1e-6.
The paper default is never changed based on this.
  python -B -m research_integration.port_5080.pace_final.p11_sensitivity
"""
from __future__ import annotations

import json

import numpy as np

from research_integration.port_5080 import tables_part2 as T2
from research_integration.dual_backbone import final_system as FS
from research_integration.port_5080.pace_final.posthoc import K2G, feat, to_logit, metr
from research_integration.port_5080.pace_final.analysis import wcsv, EXP, REPO

OUT = EXP / "15_sensitivity"
MIRD = REPO / "research_integration/port_5080/PACE_FINAL/15_sensitivity"
B = T2.BENCH["laion_c"]
ST = T2.ST
KEYS = [f"{i:02d}_{c}" for i, c in enumerate(B["corr"])]
DEFAULT = (0.9, 0.99)
CONFIGS = [(0.8, 0.99), (0.9, 0.99), (0.95, 0.99), (0.9, 0.95), (0.9, 0.995)]
PAPER_H = 35.0347  # rounded paper value
REF_JSON = REPO / "research_integration/port_5080/TABLES_PART2_5080.json"  # full precision: table2 "F+K2+DINOv2|avg|h"


def seed_units(rho, delta, seed):
    old = FS.MOM
    FS.MOM = delta
    try:
        units = []
        for st in ST:
            K = K2G(rho=rho); Z = (FS.RunningZ(), FS.RunningZ())
            for k in KEYS:
                zf = T2.load_run(B, st, seed, "PO_LR", k)
                fd = B["dino"] / st / f"{k}.npz"
                if zf is None or not fd.is_file():
                    raise SystemExit(f"BLOCKED C: missing LAION-C {st} s{seed} {k} PO_LR={zf is not None} DINO={fd.is_file()}")
                y = zf["labels"]; zd = np.load(fd); D = zd["logits"]
                assert np.array_equal(zd["labels"], y)
                V = to_logit(K(feat(zf["logits"])))
                cls = (FS.logsm(V) + FS.logsm(D)) / 2
                det = Z[0](FS.lse(V)) + Z[1](FS.lse(D))
                units.append({"stream": st, "domain": k, **metr(cls, det, y, y >= 0)})
        return units
    finally:
        FS.MOM = old


def main():
    rows, per_seed = [], {}
    for rho, delta in CONFIGS:
        s = {}
        for seed in (1, 2, 3):
            u = seed_units(rho, delta, seed)
            assert len(u) == 36
            s[seed] = {m: float(np.mean([x[m] for x in u])) for m in ("acc", "auroc", "h")}
            per_seed[(rho, delta, seed)] = s[seed]
        rec = {"rho": rho, "delta": delta, "default": (rho, delta) == DEFAULT,
               "factor": "default" if (rho, delta) == DEFAULT else ("rho" if delta == 0.99 else "delta")}
        for m in ("acc", "auroc", "h"):
            v = [s[sd][m] for sd in (1, 2, 3)]
            rec.update({f"{m.upper()}_mean": float(np.mean(v)), f"{m.upper()}_std": float(np.std(v, ddof=1)),
                        **{f"{m.upper()}_s{sd}": s[sd][m] for sd in (1, 2, 3)}})
        rows.append(rec)
    d = next(r for r in rows if r["default"])
    ref = json.loads(REF_JSON.read_text())["table2"]["F+K2+DINOv2|avg|h"]
    gate = {"default_H_mean": d["H_mean"], "paper_H": PAPER_H, "ref_full_precision": ref, "abs_diff": abs(d["H_mean"] - ref),
            "pass": abs(d["H_mean"] - ref) <= 1e-6 and round(d["H_mean"], 4) == PAPER_H}
    OUT.mkdir(parents=True, exist_ok=True); MIRD.mkdir(parents=True, exist_ok=True)
    for o in (OUT, MIRD):
        (o / "gate_C3.json").write_text(json.dumps(gate, indent=1))
    if not gate["pass"]:
        raise SystemExit(f"HARD FAIL C3: default H {d['H_mean']!r} != paper {PAPER_H}")
    wcsv(OUT / "sensitivity.csv", rows)
    L = ["# PART 11 C (A11): rho / delta sensitivity of full PACE on LAION-C", "",
         "CPU replay on stored 5080 PO_LR and DINOv2 logits; LAION-C intensity 3, 6 OOD streams × 6 domains, seeds 1-3. Per seed: "
         "macro mean over the 36 (stream, domain) units; then mean ± std (ddof 1) over the 3 seeds. One factor at a time "
         "(K2 EMA ρ at RunningZ δ 0.99; δ at ρ 0.9). LAION-C was chosen so that no selection is done on ImageNet-C. "
         "**The paper default (ρ 0.9, δ 0.99) is not changed based on this.**", "",
         f"Gate C3: default H mean = {d['H_mean']:.6f} vs paper 35.0347 (full precision {ref:.6f}, TABLES_PART2_5080.json) → {'PASS' if gate['pass'] else 'FAIL'} "
         f"(|diff| {gate['abs_diff']:.2e}).", "",
         "| factor | ρ | δ | H | ACC | AUROC |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['factor']} | {r['rho']} | {r['delta']} | {r['H_mean']:.2f} ± {r['H_std']:.2f} | "
                 f"{r['ACC_mean']:.2f} ± {r['ACC_std']:.2f} | {r['AUROC_mean']:.2f} ± {r['AUROC_std']:.2f} |")
    L += ["", "## Per factor", ""]
    sent = []
    for fac, grid in (("rho", [r for r in rows if r["delta"] == 0.99]), ("delta", [r for r in rows if r["rho"] == 0.9])):
        best = max(grid, key=lambda r: r["H_mean"])
        within = (best["H_mean"] - d["H_mean"]) <= best["H_std"]
        name = "K2 EMA ρ" if fac == "rho" else "RunningZ δ"
        val = best["rho"] if fac == "rho" else best["delta"]
        L.append(f"- {name}: best by mean H = {val} (H {best['H_mean']:.2f} ± {best['H_std']:.2f}); default H {d['H_mean']:.2f}; "
                 f"default {'is' if within else 'is NOT'} within 1 std ({best['H_std']:.2f}) of the best "
                 f"(gap {best['H_mean'] - d['H_mean']:.2f} pp).")
        sent.append((name, val, within, best["H_mean"] - d["H_mean"], best["H_std"]))
    L += ["", "## Sentence for TIER2_REPORT", "",
          "On LAION-C (chosen to avoid selection on ImageNet-C), " + "; ".join(
              f"the best {n} is {v} and the default is {'within' if w else 'outside'} one seed-std of it (gap {g:.2f} pp, std {s:.2f})"
              for n, v, w, g, s in sent) + "; the paper default ρ 0.9, δ 0.99 is kept.", "",
          "Code: `research_integration/port_5080/pace_final/p11_sensitivity.py`. Files: `sensitivity.csv`, `gate_C3.json`.", ""]
    for o in (OUT, MIRD):
        (o / "SENSITIVITY.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"gate": gate, "rows": [{k: r[k] for k in ("rho", "delta", "H_mean", "H_std")} for r in rows]}))


if __name__ == "__main__":
    main()

"""SM13 / TRIADE-MLL2 (PROTOCOL_SM13_TRIADE_MLL2.md, frozen fa7e507; amendment A13). CPU only, 5080 logits.

Systems, per (benchmark, stream, seed), domains in order with continual K2 / RunningZ state (tables_part2 code path):
  T     = TRIADE+DINOv2+K2: class (logsm K2(PO_LR) + logsm D)/2, score Z(lse K2(PO_LR_ALL)) + Z(lse D)
  T-M1  = the same with PO_LR_MLL2 in the class branch only (own K2 state); score path unchanged
  PACE-MLL2 = F+K2+DINOv2 with PO_LR_MLL2 (descriptive)
Gates: G1 T == tables_part2.stream_seed row 'TRIADE+DINOv2+K2' per domain (<= 1e-9); G2 (stage 1) PACE-MLL2 ==
sm12_analyze.rows_for('PO_LR_MLL2') per domain (<= 1e-9); G3 (as amended in A13-G3) label sequences of PO_LR, PO_LR_MLL2,
PO_LR_ALL and the DINOv2 cache identical per domain (the stored outputs carry no sample ids, so the label sequence is the
sample-order check; the per-arm 'used' admission masks differ by design and are not compared).
  python -B -m research_integration.strong_method.sm13_analyze stage1
  python -B -m research_integration.strong_method.sm13_analyze stage2
Writes PACE_FINAL/16_triade_mll2/.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.port_5080 import tables_part2 as T2
from research_integration.port_5080.pace_final.analysis import boot
from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag.final_tables_k2 import K2

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "research_integration/port_5080/PACE_FINAL/16_triade_mll2"
ARM = "PO_LR_MLL2"
INC_CONF = ["textures", "inaturalist", "sun", "ssb_hard", "ninco"]


def met(c, s, y):
    kn = y >= 0
    a = 100 * float((c.argmax(1)[kn] == y[kn]).mean()); u = 100 * float(roc_auc_score(kn, s))
    return a, u, hm(a / 100, u / 100) * 100


def stream(bn, st, seed):
    """Per-domain rows, or (None, reason) if an input is missing."""
    b = T2.BENCH[bn]; keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    kF, kM, kA = K2(), K2(), K2()
    zT, zP = (RunningZ(), RunningZ()), (RunningZ(), RunningZ())
    rows, g3 = [], True
    for k in keys:
        zf, zm, za = (T2.load_run(b, st, seed, a, k) for a in ("PO_LR", ARM, "PO_LR_ALL"))
        fd = b["dino"] / st / f"{k}.npz"
        if zf is None or zm is None or za is None or not fd.is_file():
            return None, f"{bn} {st} s{seed} {k}: PO_LR={zf is not None} {ARM}={zm is not None} PO_LR_ALL={za is not None} DINO={fd.is_file()}"
        zd = np.load(fd); y = zf["labels"]
        g3 &= bool(np.array_equal(zm["labels"], y) and np.array_equal(za["labels"], y) and np.array_equal(zd["labels"], y))
        KF, KM, KA = kF(zf["logits"]), kM(zm["logits"]), kA(za["logits"])
        lpd, ed = logsm(zd["logits"]), lse(zd["logits"])
        sT = zT[0](lse(KA)) + zT[1](ed)
        sP = zP[0](lse(KM)) + zP[1](ed)
        r = {"benchmark": bn, "stream": st, "seed": seed, "domain": k}
        for name, c, s in (("T", (logsm(KF) + lpd) / 2, sT), ("T-M1", (logsm(KM) + lpd) / 2, sT), ("PACE-MLL2", (logsm(KM) + lpd) / 2, sP)):
            r[f"{name}|acc"], r[f"{name}|auroc"], r[f"{name}|h"] = met(c, s, y)
        for m in ("acc", "auroc", "h"):
            r[f"d{m}"] = r[f"T-M1|{m}"] - r[f"T|{m}"]
        rows.append(r)
    ref = T2.stream_seed(bn, st, seed)
    g1 = max(abs(r[f"T|{m}"] - q[f"TRIADE+DINOv2+K2|{m}"]) for r, q in zip(rows, ref) for m in ("acc", "auroc", "h")) if ref else None
    for r in rows:
        r["G1_maxdiff_stream"], r["G3_stream"] = g1, g3
    return rows, None


def wcsv(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def stage1():
    from research_integration.strong_method import sm12_analyze as S12
    OUT.mkdir(parents=True, exist_ok=True)
    rows, why = stream("imagenet_c", "places365", 1)
    if rows is None:
        (OUT / "gates.json").write_text(json.dumps({"verdict": "BLOCKED", "missing": why}, indent=1)); print("BLOCKED", why); sys.exit(2)
    ref12, _ = S12.rows_for(ARM)
    g2 = max(abs(r[f"PACE-MLL2|{m}"] - q[f"F+K2+DINOv2|{m}"]) for r, q in zip(rows, ref12) for m in ("acc", "auroc", "h"))
    gates = {"G1_max_abs": rows[0]["G1_maxdiff_stream"], "G2_max_abs": g2, "G3": rows[0]["G3_stream"]}
    gates["pass"] = bool(gates["G1_max_abs"] is not None and gates["G1_max_abs"] <= 1e-9 and g2 <= 1e-9 and gates["G3"])
    wcsv(OUT / "stage1_per_domain.csv", rows)
    dH = np.array([r["dh"] for r in rows])
    res = {"mean_dH": float(dH.mean()), "wins": int((dH > 0).sum()), "min_dH": float(dH.min()),
           "mean_dACC": float(np.mean([r["dacc"] for r in rows])), "mean_dAUROC": float(np.mean([r["dauroc"] for r in rows])),
           **{f"{s}|{m}": float(np.mean([r[f"{s}|{m}"] for r in rows])) for s in ("T", "T-M1", "PACE-MLL2") for m in ("acc", "auroc", "h")}}
    if not gates["pass"]:
        verdict = "BLOCKED"
    else:
        a, b_, c = res["mean_dH"] >= 0.30, res["wins"] >= 10, res["min_dH"] >= -1.00
        res.update({"rule_a": a, "rule_b": b_, "rule_c": c})
        verdict = "GO" if (a and b_ and c) else "NO-GO"
    (OUT / "gates.json").write_text(json.dumps({"gates": gates, "stage1": res, "verdict": verdict}, indent=1))
    L = ["# SM13 / TRIADE-MLL2, stage 1 (A13, rerun after A13-G3): Places365 (dev), seed 1, IN-C sev 5, RTX 5080", "",
         "First run (9a6d308) was BLOCKED by an analysis-code defect in G3 (used masks compared); amendment A13-G3 (b685ada) "
         "restores G3 to the protocol text. Stage-1 numbers had been seen before the correction; no threshold or rule changed.", "",
         f"Gates: G1 (T == tables_part2 'TRIADE+DINOv2+K2', per domain) max |Δ| {gates['G1_max_abs']:.1e}; "
         f"G2 (PACE-MLL2 == sm12_analyze MLL2 PACE row) max |Δ| {g2:.1e}; G3 (label sequences identical, A13-G3) {gates['G3']} → "
         f"**{'PASS' if gates['pass'] else 'FAIL'}**", "",
         "| domain | T ACC | T-M1 ACC | T AUROC | T-M1 AUROC | T H | T-M1 H | ΔH |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['domain']} | {r['T|acc']:.2f} | {r['T-M1|acc']:.2f} | {r['T|auroc']:.2f} | {r['T-M1|auroc']:.2f} | {r['T|h']:.2f} | "
          f"{r['T-M1|h']:.2f} | {r['dh']:+.2f} |" for r in rows]
    L += [f"| **mean** | {res['T|acc']:.2f} | {res['T-M1|acc']:.2f} | {res['T|auroc']:.2f} | {res['T-M1|auroc']:.2f} | {res['T|h']:.2f} | "
          f"{res['T-M1|h']:.2f} | **{res['mean_dH']:+.2f}** |", "",
          f"Descriptive: PACE-MLL2 ACC {res['PACE-MLL2|acc']:.2f}, AUROC {res['PACE-MLL2|auroc']:.2f}, H {res['PACE-MLL2|h']:.2f} "
          f"(T-M1 ACC equals PACE-MLL2 ACC by construction).", "",
          "Rule (frozen): GO iff (a) mean ΔH ≥ +0.30, (b) ΔH > 0 in ≥ 10/15 domains, (c) no domain ΔH < −1.00.", "",
          f"(a) {res['mean_dH']:+.3f} · (b) {res['wins']}/15 · (c) min {res['min_dH']:+.2f} → **{verdict}**", ""]
    (OUT / "STAGE1.md").write_text("\n".join(L))
    print(verdict, json.dumps({"gates": gates, **{k: res[k] for k in ("mean_dH", "wins", "min_dH")}}))
    return verdict


def stage2():
    rows, missing = [], []
    for st in T2.ST:
        for sd in (1, 2, 3):
            r, why = stream("imagenet_c", st, sd)
            rows += r or []; missing += [why] if why else []
    for st in T2.ST:
        for sd in (1, 2, 3):
            r, why = stream("laion_c", st, sd)
            rows += r or []; missing += [why] if why else []
    wcsv(OUT / "stage2_per_domain.csv", rows)
    g1 = max((r["G1_maxdiff_stream"] for r in rows if r["G1_maxdiff_stream"] is not None), default=None)
    g3 = all(r["G3_stream"] for r in rows)
    v = {"missing": missing, "G1_max_abs": g1, "G3": g3}
    conf = [r for r in rows if r["benchmark"] == "imagenet_c" and r["stream"] in INC_CONF]
    lai = [r for r in rows if r["benchmark"] == "laion_c"]
    if missing or g1 is None or g1 > 1e-9 or not g3 or len(conf) != 225 or len(lai) != 108:
        v["verdict"] = "BLOCKED"
    else:
        units = {}
        for r in conf:
            units.setdefault((r["stream"], r["domain"]), []).append(r["dh"])
        u = np.array([np.mean(x) for x in units.values()])
        clusters = {}
        for r in conf:
            clusters.setdefault(f"{r['stream']}|s{r['seed']}", []).append(r["dh"])
        bt = boot(clusters)
        inc = {"n_units": len(u), "mean_dH": float(u.mean()), "ci_lo": bt["ci_lo"], "ci_hi": bt["ci_hi"], "wins": int((u > 0).sum()),
               "n_clusters": bt["n_clusters"], "mean_dACC": float(np.mean([r["dacc"] for r in conf])),
               "mean_dAUROC": float(np.mean([r["dauroc"] for r in conf]))}
        inc["CONFIRMED_IN_C"] = bool(inc["mean_dH"] > 0 and inc["ci_lo"] > 0 and inc["wins"] >= 45)
        lu = {}
        for r in lai:
            lu.setdefault((r["stream"], r["domain"]), []).append(r["dh"])
        lm = {k: float(np.mean(x)) for k, x in lu.items()}
        st_mean = {st: float(np.mean([x for (s, _), x in lm.items() if s == st])) for st in T2.ST}
        lc = {"n_units": len(lm), "mean_dH": float(np.mean(list(lm.values()))), "stream_mean_dH": st_mean,
              "wins": int(sum(x > 0 for x in lm.values())), "mean_dACC": float(np.mean([r["dacc"] for r in lai]))}
        lc["NO_HARM"] = bool(lc["mean_dH"] >= -0.10 and min(st_mean.values()) >= -0.50)
        pl = [r for r in rows if r["benchmark"] == "imagenet_c" and r["stream"] == "places365"]
        v.update({"IN_C": inc, "LAION_C": lc, "places365_dev_mean_dH_s123": float(np.mean([r["dh"] for r in pl])),
                  "claim": "TRIADE-MLL2 improves TRIADE" if inc["CONFIRMED_IN_C"] and lc["NO_HARM"] else "not confirmed; TRIADE stays as is",
                  "verdict": "CONFIRMED" if inc["CONFIRMED_IN_C"] and lc["NO_HARM"] else "NOT CONFIRMED"})
    (OUT / "verdict.json").write_text(json.dumps(v, indent=1))
    write_stage2_md(v, rows)
    print(json.dumps(v, indent=1))
    return v


def write_stage2_md(v, rows):
    L = ["# SM13 / TRIADE-MLL2, stage 2 (A13, A13-G3): confirmation, RTX 5080", "",
         "T-M1 = TRIADE+DINOv2+K2 with PO_LR_MLL2 in the class branch only (run_sm12.py, no retuning). Stage 1 GO "
         "(Places365 seed 1: ΔH +0.364, 13/15, min −0.22; gates after A13-G3), stage 2 started under the A13 pre-authorisation.", "",
         f"Gates: G1 (T == tables_part2 'TRIADE+DINOv2+K2', all streams/seeds) max |Δ| {v.get('G1_max_abs')}; label sequences identical: {v.get('G3')}.", ""]
    if v.get("missing"):
        L += ["**Missing inputs:**", ""] + [f"- {m}" for m in v["missing"]] + [""]
    if v["verdict"] == "BLOCKED":
        L += ["**Verdict: BLOCKED** (a gate failed or inputs are missing; no rule read).", ""]
    else:
        i, l = v["IN_C"], v["LAION_C"]
        L += ["## IN-C confirmatory (5 streams × 15 domains, seed mean, 75 units; Places365 excluded as dev)", "",
              f"mean ΔH {i['mean_dH']:+.3f}, CI95 [{i['ci_lo']:+.3f}, {i['ci_hi']:+.3f}] (cluster bootstrap over {i['n_clusters']} "
              f"stream-seed clusters, B 10000, seed 0), wins {i['wins']}/75; mean ΔACC {i['mean_dACC']:+.3f}, mean ΔAUROC {i['mean_dAUROC']:+.3f} "
              f"→ CONFIRMED-IN-C: **{i['CONFIRMED_IN_C']}** (rule: mean > 0, CI lower > 0, ≥ 45/75 wins).", "",
              "| stream | " + " | ".join(f"s{sd} ΔH" for sd in (1, 2, 3)) + " | seed-mean ΔH |", "|---|---|---|---|---|"]
        for st in INC_CONF + ["places365"]:
            per = [np.mean([r["dh"] for r in rows if r["benchmark"] == "imagenet_c" and r["stream"] == st and r["seed"] == sd] or [np.nan]) for sd in (1, 2, 3)]
            L.append(f"| {st}{' (dev)' if st == 'places365' else ''} | " + " | ".join(f"{x:+.3f}" for x in per) + f" | {np.nanmean(per):+.3f} |")
        L += ["", "## LAION-C (6 streams × 6 domains, seed mean, 36 units)", "",
              f"mean ΔH {l['mean_dH']:+.3f}, wins {l['wins']}/36, mean ΔACC {l['mean_dACC']:+.3f}; stream means: "
              + ", ".join(f"{k} {x:+.3f}" for k, x in l["stream_mean_dH"].items())
              + f" → NO-HARM: **{l['NO_HARM']}** (rule: mean ≥ −0.10, no stream < −0.50).", "",
              f"Places365 (dev) seeds 1-3 mean ΔH {v['places365_dev_mean_dH_s123']:+.3f} (not in the rule).", "",
              f"## Verdict: **{v['verdict']}** — {v['claim']}", "",
              "Paper numbers are not changed by this study; if the claim holds, any change is a separate decision (protocol).", ""]
    L += ["Per domain: `stage2_per_domain.csv`; verdict: `verdict.json`.", ""]
    (OUT / "STAGE2.md").write_text("\n".join(L))


if __name__ == "__main__":
    {"stage1": stage1, "stage2": stage2}[sys.argv[1]]()

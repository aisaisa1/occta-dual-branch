"""SM14 / DACL analysis (PROTOCOL_SM14_DACL.md, frozen 4d4b073; amendments A14, SM14-A1). CPU only, 5080 runs.

  python -B -m research_integration.strong_method.sm14_analyze g0       # lambda-0 parity gate (sm14gate run)
  python -B -m research_integration.strong_method.sm14_analyze screen   # E0, T-D(lambda) on Places365 seed 1, GO rule
  python -B -m research_integration.strong_method.sm14_analyze confirm <ARM>   # 'After the screen' confirmation rule

T   = TRIADE+DINOv2+K2 (tables_part2.py): class (logsm K2(PO_LR) + logsm D)/2, score Z(lse K2(PO_LR_ALL)) + Z(lse D).
T-D = T with PO_LR_ALL replaced by the DACL arm in the score branch (own K2 and RunningZ state); class unchanged, so ACC
is identical to T by construction. V-A correlation = Pearson r over the domain's samples of lse K2(PO_LR) and
lse K2(branch A) (Pearson is invariant to the global affine of the z-normalisation). rho = mean of the harness's logged
dacl_rho over refine batches with dacl_ok True. Writes PACE_FINAL/17_triade_dacl/.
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
OUT = REPO / "research_integration/port_5080/PACE_FINAL/17_triade_dacl"
SCREEN_ARMS = ("PO_LR_DACL1_ALL", "PO_LR_DACL10_ALL")
INC_CONF = ["textures", "inaturalist", "sun", "ssb_hard", "ninco"]


def wcsv(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def merge_gates(upd):
    p = OUT / "gates.json"
    g = json.loads(p.read_text()) if p.is_file() else {}
    g.update(upd); p.write_text(json.dumps(g, indent=1) + "\n")
    write_gates_md(g)
    return g


def write_gates_md(g):
    def st(x):
        v = g.get(x)
        return ("**PASS**" if v.get("pass") else "**FAIL → BLOCKED**") if isinstance(v, dict) else "pending"
    t1 = g.get("T1", {}) if isinstance(g.get("T1"), dict) else {}
    g0 = g.get("G0", {}) if isinstance(g.get("G0"), dict) else {}
    e0 = g.get("E0", {}) if isinstance(g.get("E0"), dict) else {}
    L = ["# SM14 / DACL gates (A14, SM14-A1), RTX 5080", "", "| gate | status | evidence |", "|---|---|---|",
         f"| T0 | {st('T0')} | `sm14_unit_test` ALL PASS 16/16 on the 5080 (`t0_unit_test.txt`); make_run_sm14 output == run_sm14.py |",
         f"| T1 | {st('T1')} | SM14_K2_SRC = `{t1.get('SM14_K2_SRC')}` sha256 {t1.get('SM14_K2_SRC_sha256')} (final_tables_k2.py:26, used by "
         f"every tables_part2 K2 row); SM14_DROOT = `{t1.get('SM14_DROOT')}` (== tables_part2 IN-C DINOv2 root; LAION-C uses its "
         f"`laion_c/` subfolder as tables_part2), Places365 manifest sha256 {t1.get('places365_manifest_sha256')} |",
         f"| G0 | {st('G0')} | " + (f"PO_LR_DACL0_ALL places365 s1 domain 0, {g0.get('batches')} batches, tag sm14gate vs main PO_LR_ALL: "
         f"logits bitwise {g0.get('logits_bitwise')}, used bitwise {g0.get('used_bitwise')}, labels {g0.get('labels_equal')}; "
         f"refine batches logged {g0.get('refine_logged')}, dacl_ok {g0.get('dacl_ok')}, ρ finite {g0.get('rho_finite')}" if g0 else "GPU, after SM13 stage 2") + " |",
         f"| E0 | {st('E0')} | " + (f"T recomputed == tables_part2 'TRIADE+DINOv2+K2' places365 s1, max |Δ| {e0.get('max_abs')}; labels equal {e0.get('labels_equal')}"
         if e0 else "analysis") + " |", ""]
    (OUT / "GATES.md").write_text("\n".join(L))


def run_dir(b, tag, st, arm, k):
    return b["runs"] / tag / st / arm / k


def rho_stats(d):
    rs = list(csv.DictReader((d / "batches.csv").open(encoding="utf-8")))
    ref = [r for r in rs if r.get("dacl_ok", "") != ""]
    ok = [r for r in ref if r["dacl_ok"] in ("True", "true", "1")]
    vals = np.array([float(r["dacl_rho"]) for r in ok if r["dacl_rho"] != ""], float)
    return {"refine_logged": len(ref), "dacl_ok": len(ok), "rho_finite": bool(len(vals) == len(ok) and np.isfinite(vals).all()),
            "rho_mean": float(vals.mean()) if len(vals) else None, "rho2_mean": float((vals ** 2).mean()) if len(vals) else None}


def g0():
    b = T2.BENCH["imagenet_c"]
    k = "00_gaussian_noise"
    dg, dr = run_dir(b, "sm14gate", "places365", "PO_LR_DACL0_ALL", k), run_dir(b, "main", "places365", "PO_LR_ALL", k)
    res = {"gate_run": str(dg), "reference": str(dr)}
    if not (dg / "COMPLETE.json").is_file():
        res.update({"pass": False, "reason": "gate run missing or incomplete"})
    else:
        zg, zr = np.load(dg / "outputs.npz"), np.load(dr / "outputs.npz")
        n = len(zg["labels"]); rs = rho_stats(dg)
        res.update({"n_rows": int(n), "batches": int(n // 64),
                    "logits_bitwise": bool(np.array_equal(zg["logits"], zr["logits"][:n])),
                    "used_bitwise": bool(np.array_equal(zg["used"], zr["used"][:n])),
                    "labels_equal": bool(np.array_equal(zg["labels"], zr["labels"][:n])), **rs})
        res["pass"] = bool(n == 20 * 64 and res["logits_bitwise"] and res["used_bitwise"] and res["labels_equal"]
                           and rs["refine_logged"] >= 19 and rs["dacl_ok"] == rs["refine_logged"] and rs["rho_finite"])
    merge_gates({"G0": res})
    print("G0", "PASS" if res["pass"] else "FAIL", json.dumps({k: v for k, v in res.items() if k not in ("gate_run", "reference")}))
    sys.exit(0 if res["pass"] else 3)


def met(c, s, y):
    kn = y >= 0
    a = 100 * float((c.argmax(1)[kn] == y[kn]).mean()); u = 100 * float(roc_auc_score(kn, s))
    return a, u, hm(a / 100, u / 100) * 100


def stream(bn, st, seed, arms):
    """Per-domain rows for T and T-D(arm) for each arm; (None, reason) if an input is missing."""
    b = T2.BENCH[bn]; tag = b["tags"][seed]; keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    kF, kA = K2(), K2(); kD = {a: K2() for a in arms}
    zT = (RunningZ(), RunningZ()); zD = {a: (RunningZ(), RunningZ()) for a in arms}
    rows, g3 = [], True
    for k in keys:
        zf, za = T2.load_run(b, st, seed, "PO_LR", k), T2.load_run(b, st, seed, "PO_LR_ALL", k)
        zx = {a: T2.load_run(b, st, seed, a, k) for a in arms}
        fd = b["dino"] / st / f"{k}.npz"
        if zf is None or za is None or any(v is None for v in zx.values()) or not fd.is_file():
            return None, f"{bn} {st} s{seed} {k}: PO_LR={zf is not None} PO_LR_ALL={za is not None} " + \
                " ".join(f"{a}={v is not None}" for a, v in zx.items()) + f" DINO={fd.is_file()}"
        zd = np.load(fd); y = zf["labels"]
        g3 &= bool(np.array_equal(za["labels"], y) and np.array_equal(zd["labels"], y) and all(np.array_equal(v["labels"], y) for v in zx.values()))
        KF, KA = kF(zf["logits"]), kA(za["logits"])
        lpd, ed = logsm(zd["logits"]), lse(zd["logits"]); cls = (logsm(KF) + lpd) / 2; eV = lse(KF)
        r = {"benchmark": bn, "stream": st, "seed": seed, "domain": k}
        r["T|acc"], r["T|auroc"], r["T|h"] = met(cls, zT[0](lse(KA)) + zT[1](ed), y)
        r["T|rVA"] = float(np.corrcoef(eV, lse(KA))[0, 1])
        for a in arms:
            KX = kD[a](zx[a]["logits"]); s = zD[a][0](lse(KX)) + zD[a][1](ed)
            r[f"{a}|acc"], r[f"{a}|auroc"], r[f"{a}|h"] = met(cls, s, y)
            r[f"{a}|dauroc"], r[f"{a}|dh"] = r[f"{a}|auroc"] - r["T|auroc"], r[f"{a}|h"] - r["T|h"]
            r[f"{a}|rVA"] = float(np.corrcoef(eV, lse(KX))[0, 1])
            kn = y >= 0
            r[f"{a}|branchA_acc"] = 100 * float((zx[a]["logits"].argmax(1)[kn] == y[kn]).mean())
            rs = rho_stats(run_dir(b, tag, st, a, k)); r[f"{a}|rho_mean"], r[f"{a}|rho2_mean"] = rs["rho_mean"], rs["rho2_mean"]
        rows.append(r)
    ref = T2.stream_seed(bn, st, seed)
    e0 = max(abs(r[f"T|{m}"] - q[f"TRIADE+DINOv2+K2|{m}"]) for r, q in zip(rows, ref) for m in ("acc", "auroc", "h")) if ref else None
    for r in rows:
        r["E0_maxdiff_stream"], r["labels_equal_stream"] = e0, g3
    return rows, None


def runtime_vram(b, tag, st, arm, keys):
    rt, peak, norms = [], [], []
    for k in keys:
        d = run_dir(b, tag, st, arm, k)
        m = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").is_file() else {}
        if "runtime_s" in m:
            rt.append(m["runtime_s"])
        for key in ("peak_reserved_gib", "peak_gib", "peak_alloc_gib"):
            if key in m:
                peak.append(m[key])
        rs = list(csv.DictReader((d / "batches.csv").open(encoding="utf-8")))
        pn = [float(r["saved_prompt_norm"]) for r in rs if r.get("saved_prompt_norm")]
        if pn:
            norms.append(pn[-1])
    return {"runtime_s_mean": float(np.mean(rt)) if rt else None, "peak_gib_max": float(max(peak)) if peak else None,
            "prompt_norm_end_mean": float(np.mean(norms)) if norms else None}


def screen():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, why = stream("imagenet_c", "places365", 1, SCREEN_ARMS)
    if rows is None:
        merge_gates({"E0": {"pass": False, "reason": why}}); (OUT / "verdict.json").write_text(json.dumps({"verdict": "BLOCKED", "reason": why}, indent=1))
        print("BLOCKED", why); sys.exit(2)
    e0 = rows[0]["E0_maxdiff_stream"]; lab = rows[0]["labels_equal_stream"]
    g = merge_gates({"E0": {"max_abs": e0, "labels_equal": lab, "pass": bool(e0 is not None and e0 <= 1e-9 and lab)}})
    wcsv(OUT / "screen_per_domain.csv", rows)
    gp = lambda x: isinstance(g.get(x), dict) and bool(g[x].get("pass"))
    ok_gates = all(gp(x) for x in ("T0", "T1", "G0", "E0"))
    b = T2.BENCH["imagenet_c"]; keys = [r["domain"] for r in rows]
    summ = {}
    for a in SCREEN_ARMS:
        dh = np.array([r[f"{a}|dh"] for r in rows])
        summ[a] = {"mean_H": float(np.mean([r[f"{a}|h"] for r in rows])), "mean_dH": float(dh.mean()), "wins": int((dh > 0).sum()),
                   "min_dH": float(dh.min()), "mean_dAUROC": float(np.mean([r[f"{a}|dauroc"] for r in rows])),
                   "mean_rVA": float(np.mean([r[f"{a}|rVA"] for r in rows])),
                   "mean_rho": float(np.mean([r[f"{a}|rho_mean"] for r in rows if r[f"{a}|rho_mean"] is not None])),
                   "branchA_acc": float(np.mean([r[f"{a}|branchA_acc"] for r in rows])), **runtime_vram(b, "main", "places365", a, keys)}
    T = {"mean_H": float(np.mean([r["T|h"] for r in rows])), "mean_AUROC": float(np.mean([r["T|auroc"] for r in rows])),
         "mean_ACC": float(np.mean([r["T|acc"] for r in rows])), "mean_rVA": float(np.mean([r["T|rVA"] for r in rows]))}
    sel = max(SCREEN_ARMS, key=lambda a: summ[a]["mean_H"])
    s = summ[sel]
    if not ok_gates:
        verdict = "BLOCKED"
    else:
        verdict = "GO" if (s["mean_dH"] >= 0.30 and s["wins"] >= 10 and s["min_dH"] >= -1.00) else "NO-GO"
    g0 = g["G0"] if isinstance(g.get("G0"), dict) else {}
    v = {"verdict": verdict, "selected": sel, "T": T, "arms": summ, "dacl0_gate_domain0_rho_mean": g0.get("rho_mean"),
         "rule": "GO iff mean dH >= +0.30, >= 10/15 wins, no domain dH < -1.00 (selected = higher mean H)"}
    (OUT / "verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    L = ["# SM14 / DACL screen (A14): Places365 (dev), seed 1, IN-C sev 5, RTX 5080", "",
         f"Gates T0 / T1 / G0 / E0: {', '.join(f'{x} ' + ('PASS' if gp(x) else 'FAIL') for x in ('T0', 'T1', 'G0', 'E0'))} "
         f"(E0 max |Δ| {e0:.1e}). T: ACC {T['mean_ACC']:.2f}, AUROC {T['mean_AUROC']:.2f}, H {T['mean_H']:.2f}, r(V,A) {T['mean_rVA']:.3f}.", "",
         "| domain | T AUROC | T H | r(V,A) T | " + " | ".join(f"{a} ΔAUROC | {a} ΔH | {a} r(V,A) | {a} ρ" for a in SCREEN_ARMS) + " |",
         "|---|---|---|---|" + "---|" * (4 * len(SCREEN_ARMS))]
    for r in rows:
        L.append(f"| {r['domain']} | {r['T|auroc']:.2f} | {r['T|h']:.2f} | {r['T|rVA']:.3f} | " + " | ".join(
            f"{r[f'{a}|dauroc']:+.2f} | {r[f'{a}|dh']:+.2f} | {r[f'{a}|rVA']:.3f} | " +
            (f"{r[f'{a}|rho_mean']:+.3f}" if r[f'{a}|rho_mean'] is not None else "–") for a in SCREEN_ARMS) + " |")
    L += ["", "| arm | mean H | mean ΔH | wins | min ΔH | mean ΔAUROC | mean r(V,A) | mean ρ | branch-A ACC | prompt norm end | runtime s/domain | peak GiB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in SCREEN_ARMS:
        x = summ[a]
        L.append(f"| {a} | {x['mean_H']:.2f} | {x['mean_dH']:+.3f} | {x['wins']}/15 | {x['min_dH']:+.2f} | {x['mean_dAUROC']:+.2f} | "
                 f"{x['mean_rVA']:.3f} | {x['mean_rho']:+.3f} | {x['branchA_acc']:.2f} | {x['prompt_norm_end_mean']} | {x['runtime_s_mean']} | {x['peak_gib_max']} |")
    L += ["", f"DACL0 (λ 0, gate run, domain 0, 20 batches): mean logged ρ {g0.get('rho_mean')} (ρ is logged, never added). "
          "DACL0 was run only as the G0 gate, so its ρ exists for domain 0 only.", "",
          "Rule (frozen): select the λ with the higher mean H; GO iff (a) mean ΔH ≥ +0.30, (b) ΔH > 0 in ≥ 10/15 domains, "
          "(c) no domain ΔH < −1.00.", "",
          f"Selected **{sel}**: (a) {s['mean_dH']:+.3f} · (b) {s['wins']}/15 · (c) min {s['min_dH']:+.2f} → **{verdict}**", ""]
    (OUT / "SCREEN.md").write_text("\n".join(L))
    print(verdict, sel, json.dumps({k: s[k] for k in ("mean_dH", "wins", "min_dH")}))
    return verdict


def confirm(arm):
    rows, missing = [], []
    for bn in ("imagenet_c", "laion_c"):
        for st in T2.ST:
            for sd in (1, 2, 3):
                r, why = stream(bn, st, sd, (arm,))
                rows += r or []; missing += [why] if why else []
    wcsv(OUT / "confirm_per_domain.csv", rows)
    e0 = max((r["E0_maxdiff_stream"] for r in rows if r["E0_maxdiff_stream"] is not None), default=None)
    lab = all(r["labels_equal_stream"] for r in rows)
    conf = [r for r in rows if r["benchmark"] == "imagenet_c" and r["stream"] in INC_CONF]
    lai = [r for r in rows if r["benchmark"] == "laion_c"]
    v = {"arm": arm, "missing": missing, "E0_max_abs": e0, "labels_equal": lab}
    if missing or e0 is None or e0 > 1e-9 or not lab or len(conf) != 225 or len(lai) != 108:
        v["verdict"] = "BLOCKED"
    else:
        units, clusters = {}, {}
        for r in conf:
            units.setdefault((r["stream"], r["domain"]), []).append(r[f"{arm}|dh"])
            clusters.setdefault(f"{r['stream']}|s{r['seed']}", []).append(r[f"{arm}|dh"])
        u = np.array([np.mean(x) for x in units.values()]); bt = boot(clusters)
        inc = {"n_units": len(u), "mean_dH": float(u.mean()), "ci_lo": bt["ci_lo"], "ci_hi": bt["ci_hi"], "wins": int((u > 0).sum()),
               "n_clusters": bt["n_clusters"], "mean_dAUROC": float(np.mean([r[f"{arm}|dauroc"] for r in conf]))}
        inc["CONFIRMED_IN_C"] = bool(inc["mean_dH"] > 0 and inc["ci_lo"] > 0 and inc["wins"] >= 45)
        lu = {}
        for r in lai:
            lu.setdefault((r["stream"], r["domain"]), []).append(r[f"{arm}|dh"])
        lm = {k: float(np.mean(x)) for k, x in lu.items()}
        stm = {st: float(np.mean([x for (s, _), x in lm.items() if s == st])) for st in T2.ST}
        lc = {"n_units": len(lm), "mean_dH": float(np.mean(list(lm.values()))), "stream_mean_dH": stm, "wins": int(sum(x > 0 for x in lm.values()))}
        lc["NO_HARM"] = bool(lc["mean_dH"] >= -0.10 and min(stm.values()) >= -0.50)
        v.update({"IN_C": inc, "LAION_C": lc, "verdict": "CONFIRMED" if inc["CONFIRMED_IN_C"] and lc["NO_HARM"] else "NOT CONFIRMED"})
    (OUT / "confirm_verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "g0":
        g0()
    elif c == "screen":
        screen()
    else:
        confirm(sys.argv[2])

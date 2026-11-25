"""Part 4 tables (CPU, read-only; PART4_5080_PROMPT.md Tahap 4; spec PILOT_PACE_ABL.md A2 + A2-1 + A2-2 = PACE_FINAL_SPEC E3): optimizer persistence x lr.

tables_part2.py is imported, not changed (BENCH roots / load_run / load_a0, K2, RunningZ, logsm, lse, hm, wilcoxon).
  Dev table: the 2x4 grid of LRF_SELECT.json (F alone, Places365 seed 1) and s*.
  Test table: streams textures, inaturalist, sun, ssb_hard, ninco, seeds 1-3; rows reset@s*_r, persistent@s*_p and the
  references RS10 (= DOCO+P1: P1 cache seed 1, A0 seeds 2-3) and PS65 (= F: PO_LR). F alone: ACC, AUROC of lse(logits), H.
  PACE config: class (logsm K2(F) + logsm DINO) / 2, score Z(lse K2(F)) + Z(lse DINO), K2 and RunningZ continual per
  stream-seed, exactly as tables_part2 (F+K2+DINOv2). Cell = mean over domains per seed, then over the 3 seeds.
  Decision (75 units = 5 streams x 15 domains, seed mean, F alone): persistence helps beyond lr iff
  H(persistent, s*_p) - H(reset, s*_r) >= +0.50 and wins >= 50/75. PACE config: mean, wins, Wilcoxon p (reported).
  Gate 5: RS10 / PS65 test cells reproduce DOCO+P1 / F (and the PACE config: DOCO+K2+DINOv2 / F+K2+DINOv2) of
  TABLES_PART2_5080.json table1, max |diff| = 0.0000.
  PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.tables_part4 > research_integration/port_5080/TABLES_PART4_5080.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.port_5080 import tables_part2 as T2
from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag.final_tables_k2 import K2

REPO = T2.REPO
import os
SEL = Path(os.environ.get("LRF_SEL", str(REPO / "research_integration/strong_method/LRF_SELECT.json")))
OUT = Path(os.environ.get("LRF_OUT", str(REPO / "research_integration/port_5080/TABLES_PART4_5080.json")))
REF2 = REPO / "research_integration/port_5080/TABLES_PART2_5080.json"
TEST = ["textures", "inaturalist", "sun", "ssb_hard", "ninco"]
B = T2.BENCH["imagenet_c"]
KEYS = [f"{i:02d}_{c}" for i, c in enumerate(T2.CORR_C)]
MISSING = []


def logits(st, seed, arm, k):
    if arm == "RS10":
        return T2.load_a0(B, st, seed, k)
    return T2.load_run(B, st, seed, "PO_LR" if arm == "PS65" else arm, k)


def stream_seed(st, seed, arm):
    """Per-domain F and PACE-config metrics for one arm on one stream and seed (K2 / RunningZ continual)."""
    k2, zv, zd = K2(), RunningZ(), RunningZ()
    rows = []
    for k in KEYS:
        z, fd = logits(st, seed, arm, k), B["dino"] / st / f"{k}.npz"
        if z is None or not fd.is_file():
            MISSING.append(f"{st} s{seed} {arm} {k}: run={z is not None} DINO={fd.is_file()}")
            return None
        y, L = z["labels"], z["logits"]
        dz = np.load(fd)
        assert np.array_equal(dz["labels"], y), (st, seed, arm, k)
        Ld = dz["logits"]
        K = k2(L)
        kn = y >= 0
        r = {"domain": k}
        for name, cls, det in (("F", logsm(L), lse(L)), ("PACE", (logsm(K) + logsm(Ld)) / 2, zv(lse(K)) + zd(lse(Ld)))):
            acc = 100 * float((cls.argmax(1)[kn] == y[kn]).mean())
            u = 100 * float(roc_auc_score(kn, det))
            r[f"{name}|acc"], r[f"{name}|auroc"], r[f"{name}|h"] = acc, u, 100 * hm(acc / 100, u / 100)
        rows.append(r)
    return rows


def cell(res, arm, st, cfg, m):
    s = [res[arm][st][sd] for sd in (1, 2, 3)]
    if any(x is None for x in s):
        return None
    return float(np.mean([np.mean([r[f"{cfg}|{m}"] for r in x]) for x in s]))


def units(res, arm, cfg, m="h"):
    out = []
    for st in TEST:
        s = [res[arm][st][sd] for sd in (1, 2, 3)]
        if any(x is None for x in s):
            return None
        out += [float(np.mean([x[j][f"{cfg}|{m}"] for x in s])) for j in range(len(KEYS))]
    return np.array(out)


def main():
    P = print
    sel = json.loads(SEL.read_text())
    ar, ap = sel["arm_reset"], sel["arm_persistent"]
    rows = list(dict.fromkeys([ar, ap, "RS10", "PS65"]))
    res = {a: {st: {sd: stream_seed(st, sd, a) for sd in (1, 2, 3)} for st in TEST} for a in rows}
    P(f"# Bagian 4: uji A2, persistensi optimizer × learning rate ({T2.MACHINE})\n")
    P("Dihasilkan oleh research_integration/port_5080/tables_part4.py (mengimpor tables_part2.py). Spec: PILOT_PACE_ABL.md A2 "
      "+ amandemen A2-1 dan A2-2 (grid E3 {1, 2, 4, 6.5, 8, 10}). Semua angka dari satu mesin. Bootstrap selalu lr native; s = pengali lr langkah refine.\n")
    if MISSING:
        P("**Input belum lengkap (sel terkait dikosongkan):**\n\n" + "\n".join(f"- {m}" for m in sorted(set(MISSING))[:60]) + "\n")
    # dev
    g = sel["grid"]
    P("## Tabel dev (Places365, seed 1, 15 domain, F saja): ACC / AUROC / H\n")
    suf = ("10", "20", "40", "65", "80", "100")
    P("| O | " + " | ".join(f"s={g['RS' + k]['s']:g}" for k in suf) + " |\n|---|" + "---|" * len(suf))
    for o, arms in (("reset", tuple(f"RS{k}" for k in suf)), ("persistent", tuple(f"PS{k}" for k in suf))):
        P(f"| {o} | " + " | ".join(("**" if a in (ar, ap) else "") + f"{g[a]['acc']:.2f} / {g[a]['auroc']:.2f} / {g[a]['h']:.2f}"
                                   + ("**" if a in (ar, ap) else "") for a in arms) + " |")
    P(f"\ns*_reset = {sel['s_reset']} ({ar}), s*_persistent = {sel['s_persistent']} ({ap}) (argmax mean H; seri -> s lebih kecil). "
      "Interaksi H (deskriptif): " + "; ".join(f"{k.split('|')[0]} = {v:+.2f}" for k, v in sel["interaction_descriptive"].items() if k.endswith("|h")))
    # test
    lab = {ar: f"reset @ s={sel['s_reset']:g} ({ar})", ap: f"persistent @ s={sel['s_persistent']:g} ({ap})",
           "RS10": "ref. RS10 = DOCO+P1", "PS65": "ref. PS65 = F (PO_LR)"}
    cells = {}
    for cfg, title in (("F", "F saja"), ("PACE", "konfigurasi PACE (K2 + DINOv2)")):
        P(f"\n## Tabel test, {title} (5 stream, seed 1–3)\n")
        P("| Baris | " + " | ".join(f"{T2.NAMES[s]} ACC | {T2.NAMES[s]} AUC | {T2.NAMES[s]} H" for s in TEST) + " | Avg. ACC | Avg. AUC | Avg. H |")
        P("|---|" + "---|" * (3 * len(TEST) + 3))
        for a in rows:
            vals = []
            for st in TEST + ["avg"]:
                for m in ("acc", "auroc", "h"):
                    if st == "avg":
                        v = [cells.get((cfg, a, s, m)) for s in TEST]
                        x = float(np.mean(v)) if all(y is not None for y in v) else None
                    else:
                        x = cell(res, a, st, cfg, m)
                    cells[(cfg, a, st, m)] = x
                    vals.append("–" if x is None else f"{x:.2f}")
            P(f"| {lab[a]} | " + " | ".join(vals) + " |")
    # decision
    P("\n## Keputusan A2 (unit = 5 stream × 15 domain = 75, rata-rata seed)\n")
    dec = {}
    P("| Konfigurasi | ΔH = H(persistent@s*_p) − H(reset@s*_r) | menang | n | Wilcoxon p | ΔACC | ΔAUC |\n|---|---|---|---|---|---|---|")
    for cfg in ("F", "PACE"):
        hp, hr = units(res, ap, cfg), units(res, ar, cfg)
        if hp is None or hr is None:
            P(f"| {cfg} | – | – | – | – | – | – |"); continue
        d = hp - hr
        da, du = units(res, ap, cfg, "acc") - units(res, ar, cfg, "acc"), units(res, ap, cfg, "auroc") - units(res, ar, cfg, "auroc")
        p = float(wilcoxon(d).pvalue) if not np.allclose(d, 0) else 1.0
        dec[cfg] = {"dh": float(d.mean()), "wins": int((d > 0).sum()), "n": int(len(d)), "p": p, "dacc": float(da.mean()), "dauc": float(du.mean())}
        P(f"| {cfg} | {d.mean():+.2f} | {(d > 0).sum()}/{len(d)} | {len(d)} | {p:.1e} | {da.mean():+.2f} | {du.mean():+.2f} |")
    verdict = None
    if "F" in dec:
        helps = dec["F"]["dh"] >= 0.50 and dec["F"]["wins"] >= 50
        verdict = ("persistensi membantu di luar lr" if helps else
                   "kriteria tidak terpenuhi: keunggulan F dapat dijelaskan oleh lr (dilaporkan apa adanya)")
        P(f"\n**Verdict A2 (F saja, aturan beku: ΔH ≥ +0.50 dan menang ≥ 50/75):** {verdict} "
          f"(ΔH {dec['F']['dh']:+.2f}, menang {dec['F']['wins']}/{dec['F']['n']}).")
    # Gate 5
    gate5 = None
    if REF2.is_file():
        r1 = json.loads(REF2.read_text())["table1"]
        pairs = [("F", "RS10", "DOCO+P1"), ("F", "PS65", "F"), ("PACE", "RS10", "DOCO+K2+DINOv2"), ("PACE", "PS65", "F+K2+DINOv2")]
        dif = []
        for cfg, a, ref in pairs:
            for st in TEST:
                for m in ("acc", "auroc", "h"):
                    x, y = cells.get((cfg, a, st, m)), r1.get(f"{ref}|{st}|{m}")
                    if x is not None and y is not None:
                        dif.append(abs(x - y))
        mx = max(dif) if dif else float("nan")
        gate5 = {"cells": len(dif), "expected": len(pairs) * len(TEST) * 3, "max_abs_diff": mx,
                 "pass": len(dif) == len(pairs) * len(TEST) * 3 and mx == 0.0}
        P(f"\n**Gate 5 (parity RS10/PS65 vs TABLES_PART2_5080 table1: DOCO+P1, F, DOCO+K2+DINOv2, F+K2+DINOv2):** "
          f"{len(dif)}/{gate5['expected']} sel, max |selisih| = {mx:.4f} -> {'PASS' if gate5['pass'] else 'FAIL'}")
    js = {"machine": T2.MACHINE, "select": {k: sel[k] for k in ("arm_reset", "s_reset", "arm_persistent", "s_persistent")},
          "dev_grid": g, "test": {f"{c}|{a}|{s}|{m}": v for (c, a, s, m), v in cells.items()},
          "test_std_seed": {f"{cfg}|{a}|{st}|{m}": (float(np.std([np.mean([r[f'{cfg}|{m}'] for r in res[a][st][sd]]) for sd in (1, 2, 3)], ddof=1))
                                                   if all(res[a][st][sd] is not None for sd in (1, 2, 3)) else None)
                            for cfg in ("F", "PACE") for a in rows for st in TEST for m in ("acc", "auroc", "h")},
          "decision": dec, "verdict": verdict, "gate5": gate5, "missing": sorted(set(MISSING))}
    OUT.write_text(json.dumps(js, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Part 2 tables (CPU, read-only): Table 1 (ImageNet-C) and Table 2 (LAION-C) with the TRIADE rows, Table 3 (closed-set IN-C),
Table 4 ablation, Table 5 measured efficiency. One machine per run of this script; numbers of different machines are never
mixed in a table (the 3060 LAION reference is only quoted in a separate parity check).
Arms (ViT-B inputs = P1 harness outputs; DINO = frozen dinov2_vitl14_lc logits):
  DOCO+P1 | DINOv2-L | F (PO_LR) | F+K2 | TRIADE | TRIADE+K2 | DOCO+DINOv2 | F+DINOv2 | F+K2+DINOv2 | TRIADE+DINOv2 | TRIADE+DINOv2+K2
  ablation: DOCO+K2+DINOv2 | F+K2+DINOv2 cls-only | F+K2+DINOv2 det-only
  TRIADE (= VRDD-2x in FINAL_TABLES_K2.md): class prediction of PO_LR, unknown score = energy of PO_LR_ALL.
  TRIADE+K2 (= VRDD+K2): ACC of K2(PO_LR), energy of K2(PO_LR_ALL) (own K2 state).
  +DINOv2: LOGP (mean log-softmax) for the class, ZRUN (RunningZ energy ViT + RunningZ energy DINO) for the score, identical
  to dual_backbone/final_system.py and d33_system_k2.py. K2 identical to strong_method/diag/final_tables_k2.py.
Roots (env; defaults = 5080 layout):
  IN-C   T2_INC_P1 (=VRDD_P1_ROOT), T2_INC_RUNS (=VRDD_WORK_ROOT/DOCO_SM/runs), T2_INC_DINO (=DB0_OUT/dinov2_l14_lc), tags main/seed2/seed3
  LAION  T2_LAION_P1 (=VRDD_5080_ROOT/LAION_P1/P1), T2_LAION_RUNS (=VRDD_5080_ROOT/work_laion/DOCO_SM/runs),
         T2_LAION_DINO (=DB0_OUT/dinov2_l14_lc/laion_c), tags L_main/seed2_laion/seed3_laion
  closed T2_CLOSED_P1 (=VRDD_WORK_ROOT/P1CLOSED/P1), T2_CLOSED_RUNS (=VRDD_5080_ROOT/work_closed/DOCO_SM/runs), DINO <IN-C DINO>/closed
  T2_MACHINE label (default "RTX 5080"); T2_OUT json (default port_5080/TABLES_PART2_5080.json)
Missing inputs are listed and their cells left empty; nothing is imputed.
  PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.tables_part2 > research_integration/port_5080/TABLES_PART2_5080.md
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag.final_tables_k2 import K2

REPO = Path(__file__).resolve().parents[2]
E = os.environ.get
_WORK, _B5080 = E("VRDD_WORK_ROOT", ""), E("VRDD_5080_ROOT", "")
_DINO = Path(E("DB0_OUT", "/home/aisya/DOCO_5080_rw/DB0")) / "dinov2_l14_lc"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR_C = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
          "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
CORR_L = ["mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"]
BENCH = {
    "imagenet_c": {"p1": Path(E("T2_INC_P1", E("VRDD_P1_ROOT", ""))), "runs": Path(E("T2_INC_RUNS", str(Path(_WORK) / "DOCO_SM" / "runs"))),
                   "dino": Path(E("T2_INC_DINO", str(_DINO))), "tags": {1: "main", 2: "seed2", 3: "seed3"}, "corr": CORR_C},
    "laion_c": {"p1": Path(E("T2_LAION_P1", str(Path(_B5080) / "LAION_P1" / "P1"))),
                "runs": Path(E("T2_LAION_RUNS", str(Path(_B5080) / "work_laion" / "DOCO_SM" / "runs"))),
                "dino": Path(E("T2_LAION_DINO", str(_DINO / "laion_c"))), "tags": {1: "L_main", 2: "seed2_laion", 3: "seed3_laion"}, "corr": CORR_L},
    "closed": {"p1": Path(E("T2_CLOSED_P1", str(Path(_WORK) / "P1CLOSED" / "P1"))),
               "runs": Path(E("T2_CLOSED_RUNS", str(Path(_B5080) / "work_closed" / "DOCO_SM" / "runs"))),
               "dino": Path(E("T2_INC_DINO", str(_DINO))), "tags": {1: "main", 2: "seed2", 3: "seed3"}, "corr": CORR_C}}
MACHINE = E("T2_MACHINE", "RTX 5080")
OUT = Path(E("T2_OUT", str(REPO / "research_integration/port_5080/TABLES_PART2_5080.json")))
ARMS = ["DOCO+P1", "DINOv2-L", "F", "F+K2", "TRIADE", "TRIADE+K2", "DOCO+DINOv2", "F+DINOv2", "F+K2+DINOv2", "TRIADE+DINOv2",
        "TRIADE+DINOv2+K2"]
ABL = ["DOCO+K2+DINOv2", "F+K2+DINOv2 cls-only", "F+K2+DINOv2 det-only"]
NEEDS_ALL = {"TRIADE", "TRIADE+K2", "TRIADE+DINOv2", "TRIADE+DINOv2+K2"}
NAMES = {"places365": "Places.–C", "textures": "Texture–C", "inaturalist": "iNatur.–C", "sun": "SUN–C", "ssb_hard": "SSB-H.–C", "ninco": "NINCO–C"}
MISSING = []
TIMES = {"K2_s": 0.0, "K2_n": 0, "fuse_s": 0.0, "fuse_n": 0}


def _npz(p):
    return np.load(p) if p.is_file() else None


def load_run(b, st, seed, arm, k):
    d = b["runs"] / b["tags"][seed] / st / arm / k
    return _npz(d / "outputs.npz") if (d / "COMPLETE.json").is_file() else None


def load_a0(b, st, seed, k):
    return _npz(b["p1"] / st / "domains" / k / "samples.npz") if seed == 1 else load_run(b, st, seed, "A0", k)


def stream_seed(bn, st, seed):
    """Per-domain rows arm|metric for one stream and seed (continual K2 / RunningZ state); None if A0, PO_LR or DINO missing."""
    b = BENCH[bn]; closed = bn == "closed"; dn = "closed" if closed else st; sst = "places365" if closed else st
    keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    has_all = all(load_run(b, sst, seed, "PO_LR_ALL", k) is not None for k in keys)
    if not has_all:
        MISSING.append(f"{bn} {dn} s{seed}: PO_LR_ALL incomplete (TRIADE rows empty)")
    k0, k1, k2 = K2(), K2(), K2()
    zz = {a: (RunningZ(), RunningZ()) for a in ARMS + ABL}
    rows = []
    for k in keys:
        za, zf, fd = load_a0(b, sst, seed, k), load_run(b, sst, seed, "PO_LR", k), b["dino"] / dn / f"{k}.npz"
        if za is None or zf is None or not fd.is_file():
            MISSING.append(f"{bn} {dn} s{seed} {k}: A0={za is not None} PO_LR={zf is not None} DINO={fd.is_file()}")
            return None
        y = zf["labels"]; zd = np.load(fd)
        assert np.array_equal(za["labels"], y) and np.array_equal(zd["labels"], y), (bn, st, seed, k)
        L0, L1, Ld = za["logits"], zf["logits"], zd["logits"]
        t = time.perf_counter(); K1 = k1(L1); TIMES["K2_s"] += time.perf_counter() - t; TIMES["K2_n"] += len(y)
        K0 = k0(L0)
        L2 = K2a = None
        if has_all:
            z2 = load_run(b, sst, seed, "PO_LR_ALL", k); assert np.array_equal(z2["labels"], y)
            L2 = z2["logits"]; K2a = k2(L2)
        lpd, ed = logsm(Ld), lse(Ld)
        t = time.perf_counter()
        cls = {"DOCO+P1": logsm(L0), "DINOv2-L": lpd, "F": logsm(L1), "F+K2": logsm(K1),
               "DOCO+DINOv2": (logsm(L0) + lpd) / 2, "F+DINOv2": (logsm(L1) + lpd) / 2, "F+K2+DINOv2": (logsm(K1) + lpd) / 2,
               "DOCO+K2+DINOv2": (logsm(K0) + lpd) / 2, "F+K2+DINOv2 cls-only": (logsm(K1) + lpd) / 2, "F+K2+DINOv2 det-only": logsm(K1)}
        if has_all:
            cls.update({"TRIADE": cls["F"], "TRIADE+K2": cls["F+K2"], "TRIADE+DINOv2": cls["F+DINOv2"], "TRIADE+DINOv2+K2": cls["F+K2+DINOv2"]})
        TIMES["fuse_s"] += time.perf_counter() - t; TIMES["fuse_n"] += len(y)
        kn = y >= 0
        r = {"domain": k}
        for a, c in cls.items():
            r[f"{a}|acc"] = 100 * float((c.argmax(1)[kn] == y[kn]).mean())
        if not closed:
            det = {"DOCO+P1": lse(L0), "DINOv2-L": ed, "F": lse(L1), "F+K2": lse(K1), "F+K2+DINOv2 cls-only": lse(K1)}
            fused = [("DOCO+DINOv2", lse(L0)), ("F+DINOv2", lse(L1)), ("F+K2+DINOv2", lse(K1)), ("DOCO+K2+DINOv2", lse(K0)),
                     ("F+K2+DINOv2 det-only", lse(K1))]
            if has_all:
                det.update({"TRIADE": lse(L2), "TRIADE+K2": lse(K2a)})
                fused += [("TRIADE+DINOv2", lse(L2)), ("TRIADE+DINOv2+K2", lse(K2a))]
            for a, base in fused:
                det[a] = zz[a][0](base) + zz[a][1](ed)
            for a, s in det.items():
                u = 100 * float(roc_auc_score(kn, s)); r[f"{a}|auroc"] = u; r[f"{a}|h"] = hm(r[f"{a}|acc"] / 100, u / 100) * 100
        rows.append(r)
    return rows


def mark(vals):
    order = sorted([v for v in vals if v is not None], reverse=True)
    out = []
    for v in vals:
        if v is None:
            out.append("–")
        elif v == order[0]:
            out.append(f"**{v:.2f}**")
        elif len(order) > 1 and v == order[1]:
            out.append(f"<u>{v:.2f}</u>")
        else:
            out.append(f"{v:.2f}")
    return out


def cells(res, arms):
    c = {}
    for a in arms:
        for st in ST:
            seeds = [res[st][sd] for sd in (1, 2, 3)]
            ok = all(s is not None and f"{a}|acc" in s[0] for s in seeds)
            for m in ("acc", "auroc", "h"):
                c[(a, st, m)] = float(np.mean([np.mean([r[f"{a}|{m}"] for r in s]) for s in seeds])) if ok and f"{a}|{m}" in seeds[0][0] else None
        for m in ("acc", "auroc", "h"):
            v = [c[(a, st, m)] for st in ST]
            c[(a, "avg", m)] = float(np.mean(v)) if all(x is not None for x in v) else None
    return c


def paired(res, a, b, m_keys=("h", "acc", "auroc")):
    d = {m: [] for m in m_keys}
    for st in ST:
        seeds = [res[st][sd] for sd in (1, 2, 3)]
        if any(s is None or f"{a}|h" not in s[0] or f"{b}|h" not in s[0] for s in seeds):
            continue
        for j in range(len(seeds[0])):
            for m in d:
                d[m].append(np.mean([s[j][f"{a}|{m}"] - s[j][f"{b}|{m}"] for s in seeds]))
    if not d["h"]:
        return None
    h = np.array(d["h"])
    p = wilcoxon(h).pvalue if not np.allclose(h, 0) else 1.0
    return {"dh": float(h.mean()), "wins": int((h > 0).sum()), "n": len(h), "p": float(p), "dacc": float(np.mean(d["acc"])), "dauc": float(np.mean(d["auroc"]))}


def open_table(P, title, res, c):
    P(title + "\n")
    P("| Method | " + " | ".join(f"{NAMES[s]} ACC | {NAMES[s]} AUC" for s in ST) + " | Avg. ACC | Avg. AUC | Avg. H-score |")
    P("|---|" + "---|" * (2 * len(ST) + 3))
    cols = [(st, m) for st in ST for m in ("acc", "auroc")] + [("avg", m) for m in ("acc", "auroc", "h")]
    mk = {col: mark([c[(a, col[0], col[1])] for a in ARMS]) for col in cols}
    for i, a in enumerate(ARMS):
        P(f"| {a} | " + " | ".join(mk[col][i] for col in cols) + " |")
    P("\nUji berpasangan (unit aliran × domain, rata-rata 3 seed):\n")
    P("| Perbandingan | ΔH | menang | Wilcoxon p | ΔACC | ΔAUC |\n|---|---|---|---|---|---|")
    out = {}
    for a, b in (("F+K2+DINOv2", "DOCO+P1"), ("F+K2+DINOv2", "DOCO+DINOv2"), ("F+K2", "DOCO+P1"), ("TRIADE", "DOCO+P1"),
                 ("TRIADE+DINOv2+K2", "DOCO+DINOv2"), ("TRIADE+DINOv2+K2", "F+K2+DINOv2"), ("TRIADE+K2", "F+K2")):
        s = paired(res, a, b)
        if s:
            out[f"{a} - {b}"] = s
            P(f"| {a} − {b} | {s['dh']:+.2f} | {s['wins']}/{s['n']} | {s['p']:.1e} | {s['dacc']:+.2f} | {s['dauc']:+.2f} |")
    return out


def efficiency(P):
    """Measured wall time and peak reserved VRAM per component on this machine (harness metrics.json, DINO TIMING.json)."""
    comp = {}
    for arm in ("A0", "PO_LR", "PO_LR_ALL"):
        rt, vr, n = [], [], 0
        for bn in ("imagenet_c", "laion_c"):
            b = BENCH[bn]
            for sd in (1, 2, 3):
                for st in ST:
                    d = b["runs"] / b["tags"][sd] / st / arm
                    for f in sorted(d.glob("*/metrics.json")) if d.is_dir() else []:
                        m = json.loads(f.read_text())
                        if m.get("complete") and "runtime_s" in m:
                            rt.append(m["runtime_s"]); vr.append(m.get("peak_reserved_gib", np.nan)); n += 1
        if n:
            comp[arm] = {"s_per_domain": float(np.mean(rt)), "ms_per_img": 1000 * float(np.mean(rt)) / 9984, "peak_gib": float(np.nanmax(vr)), "n_domains": n}
    dt, dv, dn = [], [], 0
    for bn in ("imagenet_c", "laion_c"):
        for f in BENCH[bn]["dino"].rglob("TIMING.json") if BENCH[bn]["dino"].is_dir() else []:
            for v in json.loads(f.read_text()).values():
                dt.append(1000 * v["wall_s"] / v["n"]); dv.append(v["peak_reserved_gib"]); dn += 1
    if dn:
        comp["DINOv2-L"] = {"ms_per_img": float(np.mean(dt)), "s_per_domain": float(np.mean(dt)) * 9984 / 1000, "peak_gib": float(max(dv)), "n_domains": dn}
    if TIMES["K2_n"]:
        comp["K2 (CPU)"] = {"ms_per_img": 1000 * TIMES["K2_s"] / TIMES["K2_n"], "s_per_domain": 9984 * TIMES["K2_s"] / TIMES["K2_n"], "peak_gib": 0.0, "n_domains": None}
        comp["fusi (CPU)"] = {"ms_per_img": 1000 * TIMES["fuse_s"] / TIMES["fuse_n"], "s_per_domain": 9984 * TIMES["fuse_s"] / TIMES["fuse_n"], "peak_gib": 0.0, "n_domains": None}
    P("\n## Table 5. Efisiensi terukur (" + MACHINE + ")\n")
    P("Waktu = wall time harness per domain (9.984 citra, termasuk loading dan gate per batch yang sama untuk semua arm ViT); "
      "DINOv2 = inferensi beku batch 128 (TIMING.json); K2 dan fusi = CPU numpy di skrip ini. VRAM = puncak reserved PyTorch.\n")
    P("| Komponen | domain terukur | s / domain | ms / citra | VRAM puncak (GiB) |\n|---|---|---|---|---|")
    for k, v in comp.items():
        P(f"| {k} | {v['n_domains'] if v['n_domains'] is not None else '–'} | {v['s_per_domain']:.1f} | {v['ms_per_img']:.3f} | {v['peak_gib']:.2f} |")
    systems = [("DOCO+P1", ["A0"]), ("F", ["PO_LR"]), ("F+K2", ["PO_LR", "K2 (CPU)"]), ("TRIADE", ["PO_LR", "PO_LR_ALL"]),
               ("DOCO+DINOv2", ["A0", "DINOv2-L", "fusi (CPU)"]), ("F+K2+DINOv2", ["PO_LR", "K2 (CPU)", "DINOv2-L", "fusi (CPU)"]),
               ("TRIADE+DINOv2+K2", ["PO_LR", "PO_LR_ALL", "K2 (CPU)", "DINOv2-L", "fusi (CPU)"])]
    P("\n| Sistem | komponen | s / domain | relatif DOCO | VRAM puncak berurutan (GiB) | VRAM bila paralel (GiB) |\n|---|---|---|---|---|---|")
    sysout = {}
    base = comp.get("A0", {}).get("s_per_domain")
    for name, parts in systems:
        if not all(p in comp for p in parts):
            P(f"| {name} | {' + '.join(parts)} | – | – | – | – |"); continue
        s = sum(comp[p]["s_per_domain"] for p in parts)
        seq = max(comp[p]["peak_gib"] for p in parts); par = sum(comp[p]["peak_gib"] for p in parts)
        sysout[name] = {"s_per_domain": s, "rel_doco": s / base if base else None, "vram_seq": seq, "vram_par": par}
        P(f"| {name} | {' + '.join(parts)} | {s:.1f} | {s / base:.2f}× | {seq:.2f} | {par:.2f} |")
    return {"components": comp, "systems": sysout}


def main():
    P = print
    res = {bn: {st: {sd: stream_seed(bn, st, sd) for sd in (1, 2, 3)} for st in ST} for bn in ("imagenet_c", "laion_c")}
    closed = {sd: stream_seed("closed", "closed", sd) for sd in (1, 2, 3)}
    P(f"# Bagian 2: Tabel 1–5 dengan baris TRIADE ({MACHINE}, seed 1–3)\n")
    P("Dihasilkan oleh research_integration/port_5080/tables_part2.py. Semua angka tabel dari satu mesin. ViT-B = preprocessing P1 "
      "(harness frozen); DINOv2 = transform evaluasi resminya; K2 dan fusi identik dengan versi 3060. Rata-rata atas domain per seed, "
      "lalu atas 3 seed. **Tebal** = terbaik, <u>garis bawah</u> = kedua. TRIADE = kelas dari PO_LR, skor unknown = energi PO_LR_ALL.\n")
    if MISSING:
        P("**Input belum lengkap (sel terkait dikosongkan):**\n\n" + "\n".join(f"- {m}" for m in sorted(set(MISSING))[:80]) + "\n")
    c1 = cells(res["imagenet_c"], ARMS + ABL); c2 = cells(res["laion_c"], ARMS + ABL)
    p1 = open_table(P, "## Table 1. ImageNet → ImageNet-C (severity 5), enam dataset OOD, rata-rata 15 korupsi", res["imagenet_c"], c1)
    P("")
    p2 = open_table(P, "## Table 2. ImageNet-L → LAION-C (intensity 3), enam dataset OOD-L, rata-rata 6 korupsi", res["laion_c"], c2)
    # parity: IN-C rows that part 1 already produced on this machine
    ref1 = REPO / "research_integration/port_5080/TABLES_FK2D_5080.json"
    if ref1.is_file() and MACHINE == "RTX 5080":
        r1 = json.loads(ref1.read_text())["table1"]
        dif = [abs(c1[(a, "avg", m)] - r1[f"{a}|avg|{m}"]) for a in ARMS for m in ("acc", "auroc", "h")
               if f"{a}|avg|{m}" in r1 and r1[f"{a}|avg|{m}"] is not None and c1[(a, "avg", m)] is not None]
        P(f"\nParity Tabel 1 vs TABLES_FK2D_5080.json (bagian 1): {len(dif)} sel, max |selisih| = {max(dif) if dif else float('nan'):.4f}")
    ref2 = REPO / "research_integration/port_5080/laion_ref/TABLE2_3060.json"
    if ref2.is_file() and MACHINE == "RTX 5080":
        r2 = json.loads(ref2.read_text())
        P("\nPembanding lintas mesin (bukan bagian tabel): Avg. H LAION-C 3060 → 5080: " + "; ".join(
            f"{a} {r2[a]:.2f} → {c2[(a, 'avg', 'h')]:.2f}" for a in ARMS if a in r2 and r2[a] is not None and c2[(a, "avg", "h")] is not None))
    sv = []
    for st in ST:
        f = REPO / "research_integration/port_5080/logs" / f"laion_parity_{st}.json"
        if f.is_file():
            q = json.loads(f.read_text())["sanity"]
            sv.append(f"{st}: ACC {q['acc_mean_5080']:.2f} [{q['acc_range'][0]:.2f}, {q['acc_range'][1]:.2f}], AUC-energi "
                      f"{q['auc_energy_mean_5080']:.2f} [{q['auc_energy_range'][0]:.2f}, {q['auc_energy_range'][1]:.2f}] -> {'PASS' if q['pass'] else 'FAIL'}")
    if sv:
        P("\nGate sanity LAION (amandemen L4; L5: FAIL hanya dilaporkan, keputusan pengguna 2026-11-24):\n\n" + "\n".join(f"- {x}" for x in sv))
    # Table 3
    P("\n## Table 3. Accuracy (%) under the closed-set setting\n")
    P("IN-A, IN-R, IN-Sketch, IN-L belum diport (bagian 3); Avg. hanya bila kelima kolom lengkap. Di closed-set TRIADE = F "
      "(kelas dari PO_LR; cabang deteksi tidak dipakai).\n")
    ok3 = all(closed[sd] is not None for sd in (1, 2, 3))
    DS3 = ["IN-C", "IN-A", "IN-R", "IN-Sketch", "IN-L"]
    P("| Method | " + " | ".join(DS3) + " | Avg. |"); P("|---|" + "---|" * (len(DS3) + 1))
    c3 = {}
    for a in ARMS:
        ka = {"TRIADE": "F", "TRIADE+K2": "F+K2", "TRIADE+DINOv2": "F+DINOv2", "TRIADE+DINOv2+K2": "F+K2+DINOv2"}.get(a, a)
        c3[(a, "IN-C")] = float(np.mean([np.mean([r[f"{ka}|acc"] for r in closed[sd]]) for sd in (1, 2, 3)])) if ok3 else None
        for dname in DS3[1:]:
            c3[(a, dname)] = None
        v = [c3[(a, dname)] for dname in DS3]
        c3[(a, "avg")] = float(np.mean(v)) if all(x is not None for x in v) else None
    m3 = {j: mark([c3[(a, j)] for a in ARMS]) for j in DS3 + ["avg"]}
    for i, a in enumerate(ARMS):
        P(f"| {a} | " + " | ".join(m3[j][i] for j in DS3 + ["avg"]) + " |")
    # Table 4
    P("\n## Table 4. Ablation study (rata-rata enam aliran; closed-set IN-C ACC)\n")
    P("| # | Konfigurasi | PO_LR | PO_LR_ALL (skor) | K2 | DINO (kelas) | DINO (skor) | IN-C ACC | IN-C AUC | IN-C H | LAION-C ACC | LAION-C AUC | LAION-C H | Closed ACC |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    abl = [("DOCO+P1", "", "", "", "", ""), ("F", "✓", "", "", "", ""), ("F+K2", "✓", "", "✓", "", ""),
           ("TRIADE", "✓", "✓", "", "", ""), ("TRIADE+K2", "✓", "✓", "✓", "", ""),
           ("F+K2+DINOv2 cls-only", "✓", "", "✓", "✓", ""), ("F+K2+DINOv2 det-only", "✓", "", "✓", "", "✓"),
           ("DOCO+K2+DINOv2", "", "", "✓", "✓", "✓"), ("F+DINOv2", "✓", "", "", "✓", "✓"), ("F+K2+DINOv2", "✓", "", "✓", "✓", "✓"),
           ("TRIADE+DINOv2", "✓", "✓", "", "✓", "✓"), ("TRIADE+DINOv2+K2", "✓", "✓", "✓", "✓", "✓")]
    for i, (a, *chk) in enumerate(abl, 1):
        vals = [("–" if cc[(a, "avg", m)] is None else f"{cc[(a, 'avg', m)]:.2f}") for cc in (c1, c2) for m in ("acc", "auroc", "h")]
        ka = {"TRIADE": "F", "TRIADE+K2": "F+K2", "TRIADE+DINOv2": "F+DINOv2", "TRIADE+DINOv2+K2": "F+K2+DINOv2"}.get(a, a)
        cacc = f"{np.mean([np.mean([r[f'{ka}|acc'] for r in closed[sd]]) for sd in (1, 2, 3)]):.2f}" if ok3 else "–"
        P(f"| {i} | {a} | " + " | ".join(chk) + " | " + " | ".join(vals) + f" | {cacc} |")
    P("\nCatatan: closed-set tidak punya unknown, jadi komponen skor (PO_LR_ALL, DINO skor) tidak memengaruhi kolom Closed ACC.")
    eff = efficiency(P)
    js = {"machine": MACHINE, "table1": {f"{a}|{c}|{m}": v for (a, c, m), v in c1.items()}, "table2": {f"{a}|{c}|{m}": v for (a, c, m), v in c2.items()},
          "table3": {f"{a}|{j}": v for (a, j), v in c3.items()}, "paired_table1": p1, "paired_table2": p2, "efficiency": eff,
          "missing": sorted(set(MISSING))}
    OUT.write_text(json.dumps(js, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

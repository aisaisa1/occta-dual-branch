"""F + K2 + DINOv2 tables on the 5080 (CPU, read-only; 5080 outputs only, never mixed with 3060 numbers).
  Table 1  ImageNet -> ImageNet-C (sev 5, kappa 0.5), six OOD streams, mean over 15 corruptions, seeds 1-3.
  Table 3  closed-set ImageNet-C accuracy per corruption, seeds 1-3.
  Ablation (Table 1 average and closed-set average).
Arms (all ViT-B inputs use the P1 harness outputs; DINO = frozen dinov2_vitl14_lc logits from dino_list_infer/stage0):
  DOCO+P1 | DINOv2-L | F (PO_LR) | F+K2 | DOCO+DINOv2 | F+DINOv2 | F+K2+DINOv2 (proposed) | DOCO+K2+DINOv2 (ablation)
  | F+K2+DINOv2 cls-only (DINO only in the class prediction) | F+K2+DINOv2 det-only (DINO only in the unknown score).
Fusion identical to dual_backbone/final_system.py: classification LOGP = mean of log-softmax; score ZRUN = RunningZ(energy
ViT) + RunningZ(energy DINO), RunningZ causal (batch 64, momentum 0.99), continual over a stream. K2 identical to
strong_method/diag/final_tables_k2.py (causal EMA 0.9 per-dim moment calibration to the transported DOCO train_info, on the ViT
logits only, continual over a stream). DOCO+P1 seed 1 = the 5080 P1 cache; seeds 2-3 = harness A0 (as in every table).
Paths: VRDD_P1_ROOT (P1 cache), VRDD_WORK_ROOT (runs), VRDD_5080_ROOT (closed-set work root), DB0_OUT (DINO logits).
Missing inputs are listed and the corresponding cells are left out; nothing is imputed.
  PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.tables_fk2d > research_integration/port_5080/TABLES_FK2D_5080.md
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag.final_tables_k2 import K2

REPO = Path(__file__).resolve().parents[2]
P1 = Path(os.environ.get("VRDD_P1_ROOT", ""))
RUNS = Path(os.environ.get("VRDD_WORK_ROOT", "")) / "DOCO_SM" / "runs"
CLOSED_P1 = Path(os.environ.get("VRDD_P1_CLOSED", str(Path(os.environ.get("VRDD_WORK_ROOT", "")) / "P1CLOSED" / "P1")))
CLOSED_RUNS = Path(os.environ.get("VRDD_5080_ROOT", "")) / "work_closed" / "DOCO_SM" / "runs"
DINO = Path(os.environ.get("DINO_DIR") or (Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0")) / "dinov2_l14_lc"))
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
TAGS = {1: "main", 2: "seed2", 3: "seed3"}
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
ARMS = ["DOCO+P1", "DINOv2-L", "F", "F+K2", "DOCO+DINOv2", "F+DINOv2", "F+K2+DINOv2"]
ABL = ["DOCO+K2+DINOv2", "F+K2+DINOv2 cls-only", "F+K2+DINOv2 det-only"]
MISSING = []


def dkeys():
    return [f"{i:02d}_{c}" for i, c in enumerate(CORR)]


def load_a0(root_p1, root_runs, st, seed, k):
    p = (root_p1 / st / "domains" / k / "samples.npz") if seed == 1 else (root_runs / TAGS[seed] / st / "A0" / k / "outputs.npz")
    return np.load(p) if p.is_file() else None


def load_run(root_runs, st, seed, arm, k):
    d = root_runs / TAGS[seed] / st / arm / k
    return np.load(d / "outputs.npz") if (d / "COMPLETE.json").is_file() and (d / "outputs.npz").is_file() else None


def stream_seed(st, seed, closed=False):
    """Per-domain dict arm -> (acc, auroc|None, h|None); None if any input is missing."""
    rp1, rr, dn = (CLOSED_P1, CLOSED_RUNS, "closed") if closed else (P1, RUNS, st)
    k0, k1 = K2(), K2()
    z0z = {a: (RunningZ(), RunningZ()) for a in ARMS + ABL}
    rows = []
    for k in dkeys():
        za, zf = load_a0(rp1, rr, "places365" if closed else st, seed, k), load_run(rr, "places365" if closed else st, seed, "PO_LR", k)
        fd = DINO / dn / f"{k}.npz"
        if za is None or zf is None or not fd.is_file():
            MISSING.append(f"{'closed' if closed else st} s{seed} {k}: A0={za is not None} PO_LR={zf is not None} DINO={fd.is_file()}")
            return None
        y = zf["labels"]; zd = np.load(fd)
        assert np.array_equal(za["labels"], y) and np.array_equal(zd["labels"], y), (st, seed, k)
        L0, L1, Ld = za["logits"], zf["logits"], zd["logits"]
        K0, K1 = k0(L0), k1(L1)
        lpd, ed = logsm(Ld), lse(Ld)
        cls = {"DOCO+P1": logsm(L0), "DINOv2-L": lpd, "F": logsm(L1), "F+K2": logsm(K1),
               "DOCO+DINOv2": (logsm(L0) + lpd) / 2, "F+DINOv2": (logsm(L1) + lpd) / 2, "F+K2+DINOv2": (logsm(K1) + lpd) / 2,
               "DOCO+K2+DINOv2": (logsm(K0) + lpd) / 2, "F+K2+DINOv2 cls-only": (logsm(K1) + lpd) / 2,
               "F+K2+DINOv2 det-only": logsm(K1)}
        kn = y >= 0
        r = {"domain": k}
        for a, c in cls.items():
            r[f"{a}|acc"] = 100 * float((c.argmax(1)[kn] == y[kn]).mean())
        if not closed:
            ev = {"DOCO+P1": lse(L0), "F": lse(L1), "F+K2": lse(K1)}
            det = {"DOCO+P1": ev["DOCO+P1"], "DINOv2-L": ed, "F": ev["F"], "F+K2": ev["F+K2"],
                   "F+K2+DINOv2 cls-only": ev["F+K2"]}
            for a, base in (("DOCO+DINOv2", lse(L0)), ("F+DINOv2", ev["F"]), ("F+K2+DINOv2", ev["F+K2"]),
                            ("DOCO+K2+DINOv2", lse(K0)), ("F+K2+DINOv2 det-only", ev["F+K2"])):
                det[a] = z0z[a][0](base) + z0z[a][1](ed)
            for a, s in det.items():
                u = 100 * float(roc_auc_score(kn, s)); r[f"{a}|auroc"] = u; r[f"{a}|h"] = hm(r[f"{a}|acc"] / 100, u / 100) * 100
        rows.append(r)
    return rows


def mark(vals, higher=True):
    """bold first, underline second (markdown)."""
    order = sorted([v for v in vals if v is not None], reverse=higher)
    out = []
    for v in vals:
        if v is None:
            out.append("–")
        elif order and v == order[0]:
            out.append(f"**{v:.2f}**")
        elif len(order) > 1 and v == order[1]:
            out.append(f"<u>{v:.2f}</u>")
        else:
            out.append(f"{v:.2f}")
    return out


def main():
    P = print
    res = {st: {sd: stream_seed(st, sd) for sd in (1, 2, 3)} for st in ST}
    closed = {sd: stream_seed("closed", sd, closed=True) for sd in (1, 2, 3)}
    P("# F + K2 + DINOv2 — Tabel 1, Tabel 3, dan ablation (RTX 5080, seed 1–3)\n")
    P("Dihasilkan oleh research_integration/port_5080/tables_fk2d.py. Semua angka dari 5080; tidak dicampur dengan 3060. "
      "Preprocessing ViT-B = P1 (harness 5080); DINOv2 = transform evaluasi resminya; K2 dan fusi identik dengan versi 3060. "
      "Rata-rata atas domain per seed, lalu rata-rata 3 seed. **Tebal** = terbaik, <u>garis bawah</u> = kedua.\n")
    if MISSING:
        P("**Input belum lengkap (sel terkait dikosongkan):**\n\n" + "\n".join(f"- {m}" for m in sorted(set(MISSING))[:60]) + "\n")
    # ---------------- Table 1
    P("## Table 1. ImageNet → ImageNet-C (severity 5, κ = 0,5), enam dataset OOD, rata-rata 15 korupsi\n")
    NAMES = {"places365": "Places.–C", "textures": "Texture–C", "inaturalist": "iNatur.–C", "sun": "SUN–C", "ssb_hard": "SSB-H.–C", "ninco": "NINCO–C"}
    P("| Method | " + " | ".join(f"{NAMES[s]} ACC | {NAMES[s]} AUC" for s in ST) + " | Avg. ACC | Avg. AUC | Avg. H-score |")
    P("|---|" + "---|" * (2 * len(ST) + 3))
    cell = {}
    for a in ARMS:
        for st in ST:
            seeds = [res[st][sd] for sd in (1, 2, 3) if res[st][sd] is not None]
            for m in ("acc", "auroc", "h"):
                cell[(a, st, m)] = float(np.mean([np.mean([r[f"{a}|{m}"] for r in rows]) for rows in seeds])) if len(seeds) == 3 else None
        for m in ("acc", "auroc", "h"):
            v = [cell[(a, st, m)] for st in ST]
            cell[(a, "avg", m)] = float(np.mean(v)) if all(x is not None for x in v) else None
    cols = [(st, m) for st in ST for m in ("acc", "auroc")] + [("avg", m) for m in ("acc", "auroc", "h")]  # paper layout
    marked = {c: mark([cell[(a, c[0], c[1])] for a in ARMS]) for c in cols}
    for i, a in enumerate(ARMS):
        P(f"| {a} | " + " | ".join(marked[c][i] for c in cols) + " |")
    # paired stats
    P("\nUji berpasangan (unit aliran × domain, rata-rata seed; hanya bila 3 seed lengkap):\n")
    P("| Perbandingan | ΔH | menang | Wilcoxon p | ΔACC | ΔAUC |\n|---|---|---|---|---|---|")
    for a, b in (("F+K2+DINOv2", "DOCO+P1"), ("F+K2+DINOv2", "DOCO+DINOv2"), ("F+K2", "DOCO+P1")):
        d = {m: [] for m in ("h", "acc", "auroc")}
        for st in ST:
            if any(res[st][sd] is None for sd in (1, 2, 3)):
                continue
            for j in range(15):
                for m in d:
                    d[m].append(np.mean([res[st][sd][j][f"{a}|{m}"] - res[st][sd][j][f"{b}|{m}"] for sd in (1, 2, 3)]))
        if d["h"]:
            h = np.array(d["h"])
            P(f"| {a} − {b} | {h.mean():+.2f} | {(h > 0).sum()}/{len(h)} | {wilcoxon(h).pvalue:.1e} | {np.mean(d['acc']):+.2f} | {np.mean(d['auroc']):+.2f} |")
    # ---------------- Table 3
    P("\n## Table 3. Accuracy (%) under the closed-set setting\n")
    P("Kolom IN-A, IN-R, IN-Sketch, IN-L belum tersedia di 5080 (port closed-set dataset tersebut belum ada); Avg. hanya dihitung bila "
      "kelima kolom lengkap.\n")
    ok3 = all(closed[sd] is not None for sd in (1, 2, 3))
    DS3 = ["IN-C", "IN-A", "IN-R", "IN-Sketch", "IN-L"]
    P("| Method | " + " | ".join(DS3) + " | Avg. |"); P("|---|" + "---|" * (len(DS3) + 1))
    c3 = {}
    for a in ARMS:
        c3[(a, "IN-C")] = float(np.mean([np.mean([r[f"{a}|acc"] for r in closed[sd]]) for sd in (1, 2, 3)])) if ok3 else None
        for dname in DS3[1:]:
            c3[(a, dname)] = None
        vals = [c3[(a, dname)] for dname in DS3]
        c3[(a, "avg")] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    m3 = {j: mark([c3[(a, j)] for a in ARMS]) for j in DS3 + ["avg"]}
    for i, a in enumerate(ARMS):
        P(f"| {a} | " + " | ".join(m3[j][i] for j in DS3 + ["avg"]) + " |")
    # ---------------- Ablation
    P("\n## Table 4. Ablation study (rata-rata Tabel 1 enam aliran; closed-set IN-C ACC)\n")
    P("| # | Konfigurasi | PO_LR | K2 | DINO (kelas) | DINO (skor) | IN-C ACC | IN-C AUC | IN-C H | Closed ACC |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    abl = [("DOCO+P1", "", "", "", ""), ("F", "✓", "", "", ""), ("F+K2", "✓", "✓", "", ""),
           ("F+K2+DINOv2 cls-only", "✓", "✓", "✓", ""), ("F+K2+DINOv2 det-only", "✓", "✓", "", "✓"),
           ("DOCO+K2+DINOv2", "", "✓", "✓", "✓"), ("F+DINOv2", "✓", "", "✓", "✓"), ("F+K2+DINOv2", "✓", "✓", "✓", "✓")]
    for i, (a, *chk) in enumerate(abl, 1):
        vals = []
        for m in ("acc", "auroc", "h"):
            per = []
            for st in ST:
                if any(res[st][sd] is None for sd in (1, 2, 3)):
                    per = None; break
                per.append(np.mean([np.mean([r[f"{a}|{m}"] for r in res[st][sd]]) for sd in (1, 2, 3)]))
            vals.append("–" if per is None else f"{np.mean(per):.2f}")
        cacc = f"{np.mean([np.mean([r[f'{a}|acc'] for r in closed[sd]]) for sd in (1, 2, 3)]):.2f}" if ok3 else "–"
        P(f"| {i} | {a} | " + " | ".join(chk) + " | " + " | ".join(vals) + f" | {cacc} |")
    P("\nCatatan: closed-set tidak punya unknown, jadi ablation skor (det-only) tidak berlaku untuk kolom closed-set ACC.")
    json.dump({"table1": {f"{a}|{c}|{m}": v for (a, c, m), v in cell.items()}, "table3": {f"{a}|{j}": v for (a, j), v in c3.items()},
               "missing": sorted(set(MISSING))}, open(REPO / "research_integration/port_5080/TABLES_FK2D_5080.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""PART 20: tables requested for the manuscript (2026-12-14), read only from committed per-domain CSV/JSON; no new inference.
(a) X15 arms and (b) E11 mean/std/affine, AUROC per far/near group with CI; (c) X9 cost; (d) closed-set ACC.
Output 20_part20/MANUSCRIPT_DATA.md + manuscript_auroc_groups.csv."""
import csv
import json

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X

D = X.MIR
R = lambda p: list(csv.DictReader(open(D / p)))
U = {}


def add(bn, st, sd, arm, r):
    for q in ("acc", "auroc", "h"):
        U.setdefault((bn, arm, q), {}).setdefault((st, int(sd)), []).append(float(r[q]))


for r in R("29_posthoc_controls/X15_per_domain.csv"):
    add(r["benchmark"], r["stream"], r["seed"], r["arm"], r)
for r in R("20_part20/X2_per_domain.csv"):
    if r["system"] == "ViT-only" and r["pop"] == "P1":
        add(r["benchmark"], r["stream"], r["seed"], {"mean": "C1", "std": "C2", "affine": "C4"}[r["mode"]], r)
for k, d in U.items():
    n = 15 if k[0] == "imagenet_c" else 6
    assert len(d) == 18 and all(len(v) == n for v in d.values()), k
    U[k] = {u: float(np.mean(v)) for u, v in d.items()}
for bn in ("imagenet_c", "laion_c"):  # C4 (X2) and S-K2 (X15) are the same arm
    assert max(abs(U[(bn, "C4", "auroc")][u] - v) for u, v in U[(bn, "S-K2", "auroc")].items()) < 1e-9

GR = {"imagenet_c": {"far": ["textures", "inaturalist", "sun"], "near": ["ssb_hard", "ninco"], "far + Places365 (dev)": ["places365", "textures", "inaturalist", "sun"]},
      "laion_c": {"far": ["places365", "textures", "inaturalist", "sun"], "near": ["ssb_hard", "ninco"]}}
NM = {"imagenet_c": "ImageNet-C", "laion_c": "LAION-C int 3"}
A = {"S-E": "Tanpa kalibrasi (F, energi)", "S-ET": "S-ET (T = 1,0)", "S-RZ": "S-RZ", "S-BC": "S-BC", "S-K2": "S-K2 (K2)"}
BB = {"S-E": "C0 tanpa kalibrasi", "C1": "C1 mean-only", "C2": "C2 std-only", "C4": "K2 affine"}
out = []


def cl(bn, arm, q, sts, base=None):
    c = {}
    for (s, sd), v in U[(bn, arm, q)].items():
        if s in sts:
            c.setdefault(s, []).append(v - (U[(bn, base, q)][(s, sd)] if base else 0.0))
    return c


def table(T, arms, tag, ref):
    L = []
    for bn in GR:
        for g, sts in GR[bn].items():
            L += [f"**{NM[bn]}, {g}** ({len(sts)} stream × 3 seed)", "", f"| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | {ref[1]} − arm, ΔAUROC [CI95] menang |", "|---|---|---|---|---|---|"]
            for a, nm in arms.items():
                m = {q: X.boot(cl(bn, a, q, sts)) for q in ("acc", "auroc", "h")}
                rec = {"table": tag, "benchmark": bn, "group": g, "arm": a, "acc": m["acc"]["mean"], "auroc": m["auroc"]["mean"], "auroc_lo": m["auroc"]["ci_lo"],
                       "auroc_hi": m["auroc"]["ci_hi"], "h": m["h"]["mean"], "n_streams": len(sts), "n_units": m["acc"]["n_units"]}
                d1 = d2 = "–"
                if a != "S-E":
                    b = X.boot(cl(bn, a, "auroc", sts, "S-E")); d1 = f"{X.fmt(b)} {b['wins']}/{b['n_units']}"; rec.update({f"d_vs_none_{k}": b[k] for k in ("mean", "ci_lo", "ci_hi", "wins")})
                if a != ref[0]:
                    b = X.boot({s: [x - y for x, y in zip(cl(bn, ref[0], "auroc", sts)[s], cl(bn, a, "auroc", sts)[s])] for s in sts})
                    d2 = f"{X.fmt(b)} {b['wins']}/{b['n_units']}"; rec.update({f"K2_minus_arm_{k}": b[k] for k in ("mean", "ci_lo", "ci_hi", "wins")})
                out.append(rec)
                L.append(f"| {nm} | {m['acc']['mean']:.2f} | {m['auroc']['mean']:.2f} [{m['auroc']['ci_lo']:.2f}, {m['auroc']['ci_hi']:.2f}] | {m['h']['mean']:.2f} | {d1} | {d2} |")
            L.append("")
    return T + L


T = ["# Data untuk naskah (diminta 14 Des 2026)", "", "Dibuat oleh `pace_final/part20_manuscript.py` dari CSV per domain yang sudah ter-commit; tidak ada inferensi baru.", "",
     "**Cara membaca CI.** Cluster bootstrap atas stream (B 10.000), seed di dalam cluster. Near-OOD hanya punya 2 stream, jadi CI near cuma mencerminkan",
     "rentang dua nilai rata-rata stream dan cenderung terlalu sempit untuk selisih; jangan ditulis sebagai bukti signifikansi. CI AUROC absolut lebar karena stream memang",
     "berbeda tingkat kesulitannya; pakai CI selisih (berpasangan) untuk membandingkan arm. IN-C far utama tidak memuat Places365 (stream dev); versi dengan Places365 deskriptif.", "",
     "## (a) X15: kontrol post-hoc, F (PO_LR), DINOv2 off", "", "Sumber: `29_posthoc_controls/X15_per_domain.csv`. S-ET identik dengan tanpa kalibrasi karena T terpilih = 1,0.", ""]
T = table(T, A, "X15", ("S-K2", "K2"))
T += ["Status konfirmatori X15-R1 (semua stream): **gagal** di IN-C (p Holm 0,071) dan LAION-C (p 0,65). Selisih near-OOD deskriptif.", "",
      "## (b) E11: mean-only, std-only, affine", "", "Sumber: `20_part20/X2_per_domain.csv` (sistem ViT-only, populasi P1; parity terhadap `11_calibration` C1/C2 lolos di X0).", ""]
T = table(T, BB, "E11", ("C4", "K2"))
c = {r["config"]: r for r in R("25_efficiency_rerun/cost_online_blas1_summary.csv")}
T += ["## (c) X9: biaya (RTX 5080, 1 thread BLAS, Textures domain 01, 9.984 gambar, 3 ulangan)", "", "Sumber: `25_efficiency_rerun/cost_online_blas1_summary.csv`; s/domain LAION-C dan NVML peak ada di `25_efficiency_rerun/TABLE_X9.md`.", "",
      "| sistem | s/domain (wall harness) | GPU compute s (batch 1–155) | ms/gambar GPU | peak allocated GiB | peak reserved GiB |", "|---|---|---|---|---|---|"]
for k, n in (("A0", "DOCO+P1"), ("VIT_K2", "PACE ViT-only"), ("A0_DINO", "DOCO+DINOv2"), ("PACE", "PACE penuh")):
    r = {q: float(v) for q, v in c[k].items() if q not in ("config", "system")}
    T.append(f"| {n} | {r['harness_runtime_s_mean']:.1f} ± {r['harness_runtime_s_sd']:.1f} | {r['gpu_compute_s_b1_155_mean']:.1f} ± {r['gpu_compute_s_b1_155_sd']:.1f} | {r['ms_per_image_gpu_mean']:.2f} | {r['peak_allocated_gib_mean']:.2f} | {r['peak_reserved_gib_mean']:.2f} |")
S = json.loads((D.parent / "TABLES_PART3_5080.json").read_text())["table3_per_seed"]
cols = ("IN-C", "IN-A", "IN-R", "IN-Sketch", "IN-L", "avg")
T += ["", "## (d) Closed-set, ACC (%), rata-rata ± std 3 seed", "", "Sumber: `../TABLES_PART3_5080.json` → `table3_per_seed` (tabel: `../TABLES_PART3_5080.md`; protokol: `../PROTOCOL_CLOSED.md`, `../PART3_5080_PROMPT.md`).", "",
      "| sistem | IN-C | IN-A | IN-R | IN-Sketch | IN-L | **rata-rata 5** | rata-rata per seed (1, 2, 3) |", "|---|---|---|---|---|---|---|---|"]
for k, n in (("DOCO+P1", "DOCO+P1"), ("F+K2", "PACE ViT-only (F+K2)"), ("DINOv2-L", "DINOv2-only (beku)"), ("DOCO+DINOv2", "DOCO+DINOv2"), ("F+K2+DINOv2", "PACE penuh")):
    T.append(f"| {n} | " + " | ".join(f"{np.mean(S[f'{k}|{q}']):.2f} ± {np.std(S[f'{k}|{q}'], ddof=1):.2f}" for q in cols) + " | " + ", ".join(f"{v:.2f}" for v in S[f"{k}|avg"]) + " |")
T += ["", "DINOv2-only beku dan tidak bergantung seed (std 0). IN-A/R/Sketch masing-masing 1 domain × 5.000 gambar; argmax atas 1.000 kelas (native, tanpa mask 200 kelas).",
      "Catatan: DINOv2-only lebih tinggi daripada PACE penuh di IN-A, IN-R, dan IN-Sketch; keunggulan PACE pada rata-rata berasal dari IN-C dan IN-L.", ""]
X.wcsv(D / "20_part20/manuscript_auroc_groups.csv", out)
(D / "20_part20/MANUSCRIPT_DATA.md").write_text("\n".join(T))
print("\n".join(T))

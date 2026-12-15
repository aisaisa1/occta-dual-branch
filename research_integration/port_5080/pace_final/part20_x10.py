"""PART 20 X10 (CPU): paper outputs that do not exist yet as a table or figure; everything else is indexed, not recomputed.
- T5 extended: population ablation P0-P7 (E4, F = PO_LR, DINOv2 off, seeds 1-3) per near / far / all with CI and wins vs P0 and vs P1,
  from the committed posthoc JSONs ($VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/_posthoc). Gate: stream means == 04_population/population_ablation.csv.
- Figure FC vs diag (X8): dAUROC and dH of FC and FCDIAG vs K2-diag, ViT-only and PACE, near / far, from 24_fc_analysis/X8_summary.csv.
- X10_INDEX.md: every table / figure X10 asks for, with its file.
  python -B -m research_integration.port_5080.pace_final.part20_x10
"""
from __future__ import annotations

import csv
import json

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.port_5080.pace_final import posthoc as PH

OUT = X.MIR / "20_part20"
P = [f"P{i}" for i in range(8)]
NAME = {"P0": "F, tanpa K2", "P1": "all-target (PACE)", "P2": "routed-known", "P3": "routed-unknown", "P4": "acak, ukuran P2",
        "P5": "Bernoulli q", "P6": "true-known (ORACLE)", "P7": "true-unknown (ORACLE)"}


def rows_e4():
    R = []
    for bn in ("imagenet_c", "laion_c"):
        for st in X.ST:
            for sd in (1, 2, 3):
                for r in json.loads((PH.OUT / f"{bn}__{st}__s{sd}.json").read_text())["rows"]:
                    if r["experiment"] == "E4":
                        R.append(r)
    return R


def unit(R, bn, arm, sts, m):
    U = {}
    for r in R:
        if r["benchmark"] == bn and r["arm"] == arm and r["stream"] in sts:
            U.setdefault((r["stream"], r["seed"]), []).append(r[m])
    return {k: float(np.mean(v)) for k, v in U.items()}


def t5():
    R = rows_e4(); gate = 0.0
    for x in csv.DictReader(open(X.MIR / "04_population/population_ablation.csv")):
        if x["ood"] in X.ST:
            for m in ("acc", "auroc", "h"):
                gate = max(gate, abs(np.mean(list(unit(R, x["benchmark"], x["arm"], [x["ood"]], m).values())) - float(x[m.upper()])))
    assert gate < 1e-9, gate
    L = ["# T5 diperluas: populasi kalibrasi K2 P0–P7 (F = PO_LR, DINOv2 off, seed 1-3)", "",
         "Sumber: `_posthoc` E4 (sama dengan `04_population/population_ablation.csv`, selisih maks %.1e). Unit = stream × seed. CI = cluster bootstrap atas stream "
         "(B 10000, seed 0). Near (2 stream) diberi CI juga tetapi hanya deskriptif. IN-C: 5 stream konfirmatori; Places365 = dev, tidak masuk. LAION-C int 1: `23_laion_i1_population/TABLE_X7.md`." % gate, ""]
    out = []
    for bn in ("imagenet_c", "laion_c"):
        conf = X.CONF[bn]
        for g, sts in (("all", conf), ("near", [s for s in conf if s in X.NEAR]), ("far", [s for s in conf if s in X.FAR])):
            L += [f"## {'ImageNet-C' if bn == 'imagenet_c' else 'LAION-C int 3'}, {g} ({len(sts)} stream)", "",
                  "| arm | populasi | ACC | AUROC | H | ΔAUROC vs P0 [CI] menang | ΔH vs P0 [CI] menang | ΔH vs P1 [CI] menang |", "|---|---|---|---|---|---|---|---|"]
            for a in P:
                rec = {"benchmark": bn, "group": g, "arm": a, **{m: float(np.mean(list(unit(R, bn, a, sts, m).values()))) for m in ("acc", "auroc", "h")}}
                cell = []
                for m, ref in (("auroc", "P0"), ("h", "P0"), ("h", "P1")):
                    if a == ref:
                        cell.append("–"); continue
                    u, v = unit(R, bn, a, sts, m), unit(R, bn, ref, sts, m); cl = {}
                    for k in u:
                        cl.setdefault(k[0], []).append(u[k] - v[k])
                    b = X.boot(cl); cell.append(f"{X.fmt(b)} {b['wins']}/{b['n_units']}")
                    rec.update({f"d{m}_vs_{ref}": b["mean"], f"d{m}_vs_{ref}_lo": b["ci_lo"], f"d{m}_vs_{ref}_hi": b["ci_hi"], f"d{m}_vs_{ref}_wins": b["wins"]})
                out.append(rec)
                L.append(f"| {a} | {NAME[a]} | {rec['acc']:.2f} | {rec['auroc']:.2f} | {rec['h']:.2f} | " + " | ".join(cell) + " |")
            L.append("")
    X.wcsv(OUT / "X10_T5_population.csv", out); (OUT / "X10_T5_population.md").write_text("\n".join(L) + "\n")


def fig_fc():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": "#e6e6e6", "axes.axisbelow": True})
    S = list(csv.DictReader(open(X.MIR / "24_fc_analysis/X8_summary.csv")))
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6), sharey=False)
    col = {"FC": "#257de0", "FCDIAG": "#f47230"}
    cats = [(bn, g) for bn in ("imagenet_c", "laion_c") for g in ("near", "far")]
    for j, sysn in enumerate(("F", "PACE")):
        a = ax[j]
        for i, arm in enumerate(("FC", "FCDIAG")):
            v = [next(r for r in S if (r["benchmark"], r["group"], r["system"], r["arm"]) == (bn, g, sysn, arm)) for bn, g in cats]
            x = np.arange(len(cats)) + (i - 0.5) * 0.36
            m, lo, hi = (np.array([float(r[k]) for r in v]) for k in ("dauroc", "dauroc_lo", "dauroc_hi"))
            a.bar(x, m, 0.34, color=col[arm], label={"FC": "full covariance (FC)", "FCDIAG": "FC statistics, diagonal only"}[arm], edgecolor="white", linewidth=1)
            a.errorbar(x, m, [m - lo, hi - m], fmt="none", ecolor="#191919", elinewidth=0.8, capsize=2)
        a.axhline(0, color="#666666", lw=0.6)
        a.set_xticks(range(len(cats)), [f"{'IN-C' if bn == 'imagenet_c' else 'LAION-C'}\n{g}" for bn, g in cats])
        a.set_title("ViT-only (F)" if sysn == "F" else "PACE (with DINOv2)", fontsize=8.5)
        if j == 0:
            a.set_ylabel("ΔAUROC vs K2-diag (pp)")
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"F20_5_fc_vs_diag.{e}", dpi=300)


INDEX = """# X10: indeks output paper PART 20

Dibuat oleh `pace_final/part20_x10.py`. Tabel yang sudah ada tidak dihitung ulang; berkas di bawah adalah sumbernya.

## Tabel

| X10 | isi | berkas | status |
|---|---|---|---|
| T5 diperluas | P0–P7 dengan CI, near/far, IN-C + LAION-C int 3 | `20_part20/X10_T5_population.md` (+ `.csv`) | baru |
| T5 held-out | P0–P7 LAION-C int 1 | `23_laion_i1_population/TABLE_X7.md` | X7 |
| T-mekanisme | X1 (komposisi λ), X2 (P1 − P2 per mode), X3 (regresi) | `20_part20/X1_TABLE.md`, `X2_TABLE.md`, `X3_TABLE.md` | X1-X3 |
| T-baseline-P1 | baseline native, +P1, +P1+K2 vs PACE | `21_baselines_p1/TABLE_BASELINES_P1.md` | X5 |
| T-efisiensi | 1 thread BLAS, A3 + format PART 18 | `25_efficiency_rerun/TABLE_X9.md` | X9 |
| T-ratio 3 seed | r 0,10-0,90, 6 sistem, kontras | `22_ratio_seeds/TABLE_RATIO_SEEDS.md` | X6 |
| T-held-out | LAION-C int 1 | `23_laion_i1_population/TABLE_X7.md` | X7 |
| T-post-hoc | S-E, S-MSP, S-ML, S-ET, S-RZ, S-BC, S-K2 | `29_posthoc_controls/TABLE_X15.md`; ringkas di `20_part20/MANUSCRIPT_DATA.md` (a) | X15 |
| T-pesaing OSTTA | LU-OSTTA | **belum ada**: kode belum rilis; keputusan `amendment_A20_x12` (tunggu sampai 5 Jan 2027) | X12 menunggu |
| T-encoder-setara baseline | M, M+DINO, M+K2, M+K2+DINO | `27_baseline_dino/TABLE_X13.md` (seed 1; IN-C seed 2-3 BLOCKED) | X13 |
| tambahan | K2 pada DINOv2 (X14), sensitivitas (X16), FC vs diag (X8), closed-set R3 | `28_k2_second_backbone/TABLE_X14.md`, `30_k2_sensitivity/TABLE_X16.md`, `24_fc_analysis/TABLE_X8.md`, `20_part20/CLOSED_R3.md` | – |
| Holm | 7 uji konfirmatori | `20_part20/HOLM.md` | – |

## Figur

| X10 | berkas |
|---|---|
| F20_1 komposisi λ | `20_part20/F20_1_lambda.pdf/png` |
| F20_3 dalam stream | `20_part20/F20_3_within_stream.pdf/png` |
| F20_4 energi | `20_part20/F20_4_energy.pdf/png` |
| ratio 3 seed (satu-satunya figur naskah) | `22_ratio_seeds/fig_ratio_3seeds.pdf/png` |
| FC vs diag | `20_part20/F20_5_fc_vs_diag.pdf/png` (baru) |

Klaim yang boleh dan tidak boleh ditulis: `20_part20/CLAIMS_LEDGER.md`. Ringkasan: `20_part20/SUMMARY.md`.
"""


def main():
    t5(); fig_fc(); (OUT / "X10_INDEX.md").write_text(INDEX)
    print("X10 done", X.git_head())


if __name__ == "__main__":
    main()

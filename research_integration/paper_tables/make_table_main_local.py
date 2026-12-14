"""Main OCTTA table, local runs only (RTX 5080). No number is typed by hand.
IN-C = 5 confirmatory OOD streams (Places365 = dev stream, PREREG_PART20 section 2); LAION-C = 6 streams.
Sources: BASELINES_18/baselines_per_domain.csv (released code, seed 1), PACE_FINAL/21_baselines_p1/X5_per_domain.csv (corrected
normalization, seed 1), PACE_FINAL/01_main/main_results_per_domain.csv (DOCO+P1, PACE-ViT, DINOv2 rows, seeds 1-3).
Every cell = mean over domains, then streams, then seeds; H is computed per domain; +- = std over seeds (ddof 1) of the benchmark mean.
Two score variants for the baselines: "native" (TABLE_MAIN_LOCAL) = score of the released evaluator, as in X5; "energy"
(TABLE_MAIN_LOCAL_ENERGY). DOCO and PACE always use energy / fused energy.
  python3 research_integration/paper_tables/make_table_main_local.py
"""
import csv
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

H = Path(__file__).resolve().parent
P = H.parent / "port_5080"
BN = ("imagenet_c", "laion_c")
norm = {"ninco_ood_classes": "ninco", "ssb-hard": "ssb_hard"}
D = defaultdict(lambda: defaultdict(list))  # (row, score, bench, seed) -> stream -> [[acc, auroc, h] per domain]


def rd(p):
    with open(P / p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


for r in rd("BASELINES_18/baselines_per_domain.csv"):
    if r["status"].startswith("BLOCKED"):
        continue
    for s in ("native", "energy"):
        D[("rel:" + r["method"], s, r["benchmark"], 1)][norm.get(r["OOD"], r["OOD"])].append([float(r[k]) for k in ("ACC", f"AUROC_{s}", f"H_{s}")])
for r in rd("PACE_FINAL/21_baselines_p1/X5_per_domain.csv"):
    if r["arm"] in ("N", "N+P1"):
        D[(("p1:" if r["arm"] == "N+P1" else "x5n:") + r["method"], r["score"], r["benchmark"], 1)][r["stream"]].append([float(r[k]) for k in ("acc", "auroc", "h")])
for r in rd("PACE_FINAL/01_main/main_results_per_domain.csv"):
    D[("own:" + r["arm"], "energy", r["benchmark"], int(r["seed"]))][r["ood"]].append([float(r[k]) for k in ("ACC", "AUROC", "H")])


def agg(key, score, bn, seed, dev=False):
    s = D[(key, score, bn, seed)]
    assert len(s) == 6 and all(len(v) == (15 if bn == "imagenet_c" else 6) for v in s.values()), (key, score, bn, seed, {k: len(v) for k, v in s.items()})
    per = [[sum(c) / len(c) for c in zip(*v)] for k, v in s.items() if dev or bn != "imagenet_c" or k != "places365"]
    return [sum(c) / len(per) for c in zip(*per)]


def row(key, score, seeds):
    out = []
    for bn in BN:
        a = [agg(key, score, bn, sd) for sd in seeds]
        out += [sum(c) / len(a) for c in zip(*a)]
        out.append(st.stdev([x[2] for x in a]) if len(a) > 1 else None)
    return out  # acc auroc h std | acc auroc h std


def gates():
    """6-stream means must equal the published tables; the X5 native arm must equal the released-code rows."""
    def md(path, anchor):
        t = (P / path).read_text(encoding="utf-8").replace("\r", "")
        rows, on = {}, False
        for ln in t[t.index(anchor):].split("\n")[1:]:
            if ln.startswith("|"):
                on = True
                c = [re.sub(r"\*\*|</?u>", "", x).strip() for x in ln.strip().strip("|").split("|")]
                if len(c) == 16 and re.fullmatch(r"[\d.]+", c[-1]):
                    rows[c[0]] = [float(x) for x in c[-3:]]
            elif on:
                break
        return rows
    n = 0
    for bn, a in zip(BN, ("IN-C", "LAION-C")):
        for s in ("native", "energy"):
            T = md("BASELINES_18/TABLE_BASELINES_5080.md", f"## {a}, AUROC/H with the {s} score")
            for m, k in REL.items():
                assert max(abs(x - y) for x, y in zip(agg("rel:" + k, s, bn, 1, True), T[m])) < 0.0051, (m, bn, s); n += 1
            for k in ("ostta", "dpcore", "eataunient"):
                assert max(abs(x - y) for x, y in zip(agg("x5n:" + k, s, bn, 1, True), agg("rel:" + k, s, bn, 1, True))) < 1e-3, (k, bn, s); n += 1
    for bn, a in zip(BN, ("## Table 1.", "## Table 2.")):
        T = md("TABLES_PART2_5080.md", a)
        for arm, m in (("M1", "DOCO+P1"), ("M2", "F+K2"), ("M3", "DINOv2-L"), ("M4", "DOCO+DINOv2"), ("M5", "F+K2+DINOv2")):
            v = [sum(c) / 3 for c in zip(*(agg("own:" + arm, "energy", bn, sd, True) for sd in (1, 2, 3)))]
            assert max(abs(x - y) for x, y in zip(v, T[m])) < 0.0051, (m, bn); n += 1
    return n


REL = {"Source": "source", "EATA": "eata", "OSTTA": "ostta", "UniEnt": "eataunient", "STAMP": "stamp", "E-COME": "eatacome", "DPCore": "dpcore", "DOCO": "doco"}
CITE = {"EATA": "eata", "OSTTA": "ostta", "UniEnt": "gao2024unient", "STAMP": "stamp", "E-COME": "come", "DPCore": "dpcore", "DOCO": "yang2026doco"}
DG, S3 = "$^\\dagger$", (1, 2, 3)


def blocks(score):
    b1 = [(f"{m}~\\cite{{{CITE[m]}}}" if m in CITE else m, row("rel:" + k, "energy" if m == "DOCO" else score, (1,)), 0) for m, k in REL.items()]
    b2 = [(m + DG, row("p1:" + k, score, (1,)), 0) for m, k in (("OSTTA", "ostta"), ("DPCore", "dpcore"), ("UniEnt", "eataunient"))]
    b2 += [("DOCO" + DG, row("own:M1", "energy", S3), 0), ("PACE-ViT", row("own:M2", "energy", S3), 1)]
    b3 = [("DINOv2-L~\\cite{oquab2024dinov2}", row("own:M3", "energy", (1,)), 0), ("DOCO" + DG + " + DINOv2", row("own:M4", "energy", S3), 0),
          ("PACE", row("own:M5", "energy", S3), 1)]
    return [("Released code", b1), ("Corrected normalization", b2), ("With frozen DINOv2-L", b3)]


def make(score, name):
    B = blocks(score)
    J = (0, 1, 2, 4, 5, 6)
    R = [r[1] for _, g in B for r in g]
    top = {j: sorted({round(r[j], 2) for r in R}, reverse=True)[:2] for j in J}

    def cells(v, bold, ul, pm):
        out = []
        for j in J:
            x = f"{v[j]:.2f}"
            x = bold % x if round(v[j], 2) == top[j][0] else ul % x if round(v[j], 2) == top[j][1] else x
            out.append(x + (pm % v[j + 1] if j in (2, 6) and v[j + 1] is not None else ""))
        return out
    own = "negative entropy, the score of the released evaluator (STAMP_NOTE)" if score == "native" else "the energy score"
    own = own.replace(" (STAMP_NOTE)", "")
    note = ("ImageNet-C: severity 5, 15 corruptions, five OOD datasets (Textures, iNaturalist, SUN, SSB-Hard, NINCO); Places365 is the development stream and is excluded. "
            "LAION-C: intensity 3, six corruptions, six OOD datasets. All rows are our own runs with the same samples and domain order and can differ from published numbers. "
            f"{DG}Corrected normalization: target images are normalized with mean and std 0.5, as the ViT-B/16 checkpoint expects; PACE-ViT and PACE also use it. "
            f"AUROC score: {own} for Source, EATA, OSTTA, UniEnt, STAMP, E-COME and DPCore; energy for DOCO, PACE-ViT and DINOv2-L; "
            "the sum of the standardized ViT and DINOv2-L energies for the fused rows. H is computed per domain and then averaged. "
            "Rows with $\\pm$ are means over three seeds ($\\pm$ std of H over seeds); the others use one seed. "
            "\\textbf{Bold}: best; \\underline{underline}: second best.")
    L = ["% Generated by make_table_main_local.py. Do not edit numbers by hand. Needs booktabs, multirow, graphicx, [table]xcolor, \\definecolor{oursbg}{RGB}{232,240,252}",
         "\\begin{table}[t]", "\\centering", "\\caption{Results under OCTTA (\\%).}", "\\label{tab:main_local}", "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\columnwidth}{!}{%",
         "\\begin{tabular}{lcccccc}", "\\toprule", "\\multirow{2}{*}{Method} & \\multicolumn{3}{c}{ImageNet-C} & \\multicolumn{3}{c}{LAION-C} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", " & ACC & AUROC & H & ACC & AUROC & H \\\\"]
    M = [f"# Tabel utama OCTTA, skor baseline: {score}", "", "Dihasilkan `make_table_main_local.py`. IN-C 5 stream konfirmatori (tanpa Places365), LAION-C 6 stream. "
         "† = normalisasi terkoreksi (P1). ± = std H antar 3 seed; baris tanpa ± = 1 seed. DOCO, PACE-ViT, DINOv2-L: energy; baris fusi: energy ViT + DINOv2 terstandar.", "",
         "| Metode | IN-C ACC | IN-C AUROC | IN-C H | LAION ACC | LAION AUROC | LAION H |", "|---|---|---|---|---|---|---|"]
    for t, g in B:
        L += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\textit{{{t}}}}} \\\\"]
        M.append(f"| ***{t}*** | | | | | | |")
        for n, v, ours in g:
            L += ["\\rowcolor{oursbg}"] * ours
            L.append(n + " & " + " & ".join(cells(v, "\\textbf{%s}", "\\underline{%s}", " {\\scriptsize$\\pm$%.2f}")) + " \\\\")
            M.append("| " + re.sub(r"~\\cite\{.*?\}", "", n).replace(DG, "†") + " | " + " | ".join(cells(v, "**%s**", "<u>%s</u>", " ± %.2f")) + " |")
    L += ["\\bottomrule", "\\end{tabular}}", "\\par\\vspace{2pt}", "\\begin{minipage}{\\columnwidth}\\scriptsize", note, "\\end{minipage}", "\\end{table}"]
    (H / f"{name}.tex").write_text("\n".join(L) + "\n", newline="\n")
    (H / f"{name}.md").write_text("\n".join(M) + "\n", newline="\n")
    print("\n".join(M), "\n")


if __name__ == "__main__":
    print("gates PASS:", gates(), "row checks")
    make("native", "TABLE_MAIN_LOCAL")
    make("energy", "TABLE_MAIN_LOCAL_ENERGY")
    print("DOCO released vs DOCO+P1 (energy)")
    for bn in BN:
        r, p, p3 = agg("rel:doco", "energy", bn, 1), agg("own:M1", "energy", bn, 1), [agg("own:M1", "energy", bn, s) for s in S3]
        m = [sum(c) / 3 for c in zip(*p3)]
        f = lambda v: " / ".join(f"{x:.2f}" for x in v)  # noqa: E731
        print(bn, "released s1", f(r), "| +P1 s1", f(p), "| +P1 3 seed", f(m), "| d s1", f([a - b for a, b in zip(p, r)]), "| d 3seed", f([a - b for a, b in zip(m, r)]),
              "| H per seed", f([x[2] for x in p3]), "| released native", f(agg("rel:doco", "native", bn, 1)))

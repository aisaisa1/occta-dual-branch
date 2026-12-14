"""IEEE-style LaTeX tables for the PACE paper (PACE = DOCO-PO + K2 + DINOv2-L fusion), from TABLES_PART2_5080.md.

Usage: python make_paper_tables_pace.py <TABLES_PART2_5080.md> <out.tex> [<PACE_FINAL/20_part20/CLOSED_R3.md>]
The closed-set table is read from CLOSED_R3.md (R3, 2026-12-14: Resize 256 + CenterCrop 224 on IN-A/R/Sketch) when given;
TABLES_PART3_5080.md is the superseded pre-R3 version, else from Part 2 (IN-C only).
Numbers are copied verbatim from the markdown (RTX 5080, seeds 1-3). TRIADE rows are excluded (separate paper).
Bold / underline are recomputed over the rows shown in each table (values compared at 2 decimals; ties share the mark).
"""
import re
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
SRC3 = sys.argv[3] if len(sys.argv) > 3 else None
md = open(SRC, encoding="utf-8").read().replace("\r", "")


def clean(s):
    return re.sub(r"\*\*|</?u>", "", s).strip()


def md_rows(anchor):
    i = md.index(anchor)
    rows, started = [], False
    for ln in md[i:].split("\n")[1:]:
        if ln.startswith("|"):
            started = True
            rows.append([clean(c) for c in ln.strip().strip("|").split("|")])
        elif started:
            break
    return rows[2:]


def marks(matrix):
    """matrix: list of rows of floats -> per column (best, second)."""
    out = []
    for j in range(len(matrix[0])):
        vals = sorted({round(r[j], 2) for r in matrix}, reverse=True)
        out.append((vals[0], vals[1] if len(vals) > 1 else None))
    return out


def fmt(v, m):
    s = "%.2f" % v
    if round(v, 2) == m[0]:
        return "\\textbf{%s}" % s
    if round(v, 2) == m[1]:
        return "\\underline{%s}" % s
    return s


OURS_BG = "\\rowcolor{oursbg}"
GROUPS = [
    ("ViT-B/16", [("DOCO+P1", "DOCO~\\cite{doco}", False), ("F+K2", "PACE w/o DINOv2 (ours)", True)]),
    ("Frozen foundation model", [("DINOv2-L", "DINOv2-L (frozen)", False)]),
    ("ViT-B/16 + DINOv2-L", [("DOCO+DINOv2", "DOCO + DINOv2", False), ("F+K2+DINOv2", "PACE (ours)", True)]),
]
OOD = ["Places.", "Texture", "iNatur.", "SUN", "SSB-H.", "NINCO"]
NOTE = ("All results are averaged over three seeds and measured on one RTX 5080; \\textbf{bold} = best, "
        "\\underline{underline} = second best. DOCO + DINOv2 fuses the same frozen DINOv2-L into DOCO exactly as in PACE.")


def main_table(anchor, label, caption, suffix):
    rows = {r[0]: r for r in md_rows(anchor)}
    shown = [k for _, g in GROUPS for k, _, _ in g]
    m = marks([[float(c) for c in rows[k][1:]] for k in shown])
    ncol = 2 * len(OOD) + 4
    out = ["\\begin{table*}[t]", "\\centering", "\\caption{%s}" % caption, "\\label{%s}" % label,
           "\\setlength{\\tabcolsep}{3.2pt}", "\\renewcommand{\\arraystretch}{1.08}", "\\resizebox{\\textwidth}{!}{%",
           "\\begin{tabular}{l" + "cc" * len(OOD) + "ccc}", "\\toprule"]
    head = ["\\multirow{2}{*}{Method}"] + ["\\multicolumn{2}{c}{%s%s}" % (n, suffix) for n in OOD]
    head.append("\\multicolumn{3}{c}{Avg.}")
    out.append(" & ".join(head) + " \\\\")
    cm = ["\\cmidrule(lr){%d-%d}" % (2 + 2 * k, 3 + 2 * k) for k in range(len(OOD))]
    cm.append("\\cmidrule(lr){%d-%d}" % (2 + 2 * len(OOD), 4 + 2 * len(OOD)))
    out.append(" ".join(cm))
    out.append(" & " + " & ".join(["ACC & AUC"] * len(OOD)) + " & ACC & AUC & H-score \\\\")
    out.append("\\midrule")
    for gi, (gname, keys) in enumerate(GROUPS):
        if gi:
            out.append("\\midrule")
        out.append("\\multicolumn{%d}{l}{\\textit{%s}} \\\\" % (ncol - 1, gname))
        for k, name, ours in keys:
            vals = [float(c) for c in rows[k][1:]]
            if ours:
                out.append(OURS_BG)
            out.append(name + " & " + " & ".join(fmt(v, mm) for v, mm in zip(vals, m)) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    return "\n".join(out)


t1 = main_table(
    "## Table 1.", "tab:inc",
    "Results (\\%) for the ImageNet-C benchmark (severity = 5) in the OCTTA setting across six domain-shift OOD "
    "datasets. All results are averaged over fifteen constantly switching domains. The suffix ``-C'' indicates that "
    "ImageNet-C corruption is applied to the OOD dataset. " + NOTE, "-C")
t2 = main_table(
    "## Table 2.", "tab:laionc",
    "Results (\\%) for the LAION-C benchmark (severity = 3, $\\kappa$ = 0.5) in the OCTTA setting across six "
    "domain-shift OOD datasets. All results are averaged over six constantly switching domains. The suffix ``-L'' "
    "indicates that LAION-C corruption is applied to the OOD dataset. " + NOTE, "-L")

# ---- Ablation (PACE components only) ----
abl = {r[1]: r for r in md_rows("## Table 4.")}
ABL = [  # (md key, label, PO, K2, DINO cls, DINO det)
    ("DOCO+P1", "DOCO (baseline)", 0, 0, 0, 0),
    ("F", "", 1, 0, 0, 0),
    ("F+K2", "", 1, 1, 0, 0),
    ("F+K2+DINOv2 cls-only", "", 1, 1, 1, 0),
    ("F+K2+DINOv2 det-only", "", 1, 1, 0, 1),
    ("F+DINOv2", "", 1, 0, 1, 1),
    ("DOCO+K2+DINOv2", "", 0, 1, 1, 1),
    ("F+K2+DINOv2", "PACE (full)", 1, 1, 1, 1),
]
num = [[float(c) for c in abl[k][7:]] for k, *_ in ABL]
m = marks(num)
ck = lambda b: "\\checkmark" if b else ""
t3 = ["\\begin{table*}[t]", "\\centering",
      "\\caption{Ablation study of PACE components (\\%). ImageNet-C and LAION-C columns are averaged over the six OOD "
      "datasets and three seeds; Closed is the closed-set ImageNet-C accuracy. PO = persistent optimizer; "
      "K2 = source-moment logit calibration; DINOv2 (cls) / (det) = frozen DINOv2-L fused into the class prediction / "
      "the unknown score.}",
      "\\label{tab:ablation}", "\\setlength{\\tabcolsep}{5pt}",
      "\\begin{tabular}{cl cccc ccc ccc c}", "\\toprule",
      "\\multirow{2}{*}{\\#} & \\multirow{2}{*}{Variant} & \\multirow{2}{*}{PO} & \\multirow{2}{*}{K2} & DINOv2 & "
      "DINOv2 & \\multicolumn{3}{c}{ImageNet-C} & \\multicolumn{3}{c}{LAION-C} & Closed \\\\",
      "\\cmidrule(lr){7-9} \\cmidrule(lr){10-12}",
      " & & & & (cls) & (det) & ACC & AUC & H & ACC & AUC & H & ACC \\\\", "\\midrule"]
for i, ((k, label, po, k2, dc, dd), nr) in enumerate(zip(ABL, num), 1):
    if k == "F+K2+DINOv2":
        t3.append("\\midrule")
        t3.append(OURS_BG)
    t3.append("%d & %s & %s & %s & %s & %s & %s \\\\" % (
        i, label, ck(po), ck(k2), ck(dc), ck(dd), " & ".join(fmt(v, mm) for v, mm in zip(nr, m))))
t3 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
t3 = "\n".join(t3)

# ---- Closed-set accuracy (IN-A/R/Sketch/L pending Part 3; Avg. only when all five columns exist) ----
if SRC3:   # R3 (commit 117e497): full closed-set table, row "F+K2+DINOv2 (PACE)"
    _md2, md = md, open(SRC3, encoding="utf-8").read().replace("\r", "")
    cs = {r[0].replace(" (PACE)", ""): r for r in md_rows("## Table 3.")}
    md = _md2
else:
    cs = {r[0]: r for r in md_rows("## Table 3.")}
CS = [("DOCO+P1", "DOCO~\\cite{doco}", False), ("DINOv2-L", "DINOv2-L (frozen)", False),
      ("DOCO+DINOv2", "DOCO + DINOv2", False), ("F+K2", "PACE w/o DINOv2 (ours)", True),
      ("F+K2+DINOv2", "PACE (ours)", True)]


def num_or_none(c):
    try:
        return float(c)
    except ValueError:
        return None


csv = [[num_or_none(c) for c in cs[k][1:]] for k, _, _ in CS]
cols_avail = [j for j in range(len(csv[0])) if all(r[j] is not None for r in csv)]
csm = {j: marks([[r[j]] for r in csv])[0] for j in cols_avail}
t_cs = ["\\begin{table}[t]", "\\centering",
        ("\\caption{Accuracy (\\%) under the closed-set setting (mean over three seeds). IN-C: 15 corruptions at "
         "severity 5; IN-A, IN-R, IN-Sketch: 5{,}000 images each, shorter side resized to 256 and "
         "center-cropped to 224, model reset before each dataset; IN-L: six LAION-C "
         "corruptions at intensity 3, continual. Avg.\\ is the mean of the five columns.}" if SRC3 else
         "\\caption{Accuracy (\\%) under the closed-set setting. PACE results are available only for ImageNet-C; "
         "-- indicates unavailable results.}"),
        "\\label{tab:closed}", "\\setlength{\\tabcolsep}{3pt}",
        "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lcccccc}", "\\toprule",
        "Method & IN-C & IN-A & IN-R & IN-Sketch & IN-L & Avg. \\\\", "\\midrule"]
for (k, name, ours), r in zip(CS, csv):
    if ours:
        t_cs.append(OURS_BG)
    cells = [fmt(v, csm[j]) if j in csm else ("%.2f" % v if v is not None else "--") for j, v in enumerate(r)]
    t_cs.append(name + " & " + " & ".join(cells) + " \\\\")
t_cs += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
t_cs = "\n".join(t_cs)

# ---- Efficiency ----
i = md.index("| Sistem |")
eff = {}
for ln in md[i:].split("\n")[2:]:
    if not ln.startswith("|"):
        break
    r = [c.strip() for c in ln.strip().strip("|").split("|")]
    eff[r[0]] = r
EFF = [("DOCO+P1", "DOCO"), ("F+K2", "PACE w/o DINOv2"), ("DOCO+DINOv2", "DOCO + DINOv2"), ("F+K2+DINOv2", "PACE")]
t4 = ["\\begin{table}[t]", "\\centering",
      "\\caption{Measured cost on one RTX 5080 (wall time per domain of 9{,}984 images, including data loading; peak "
      "reserved VRAM). K2 and fusion run on the CPU ($<$1\\,s per domain). Seq./par. = GPU branches run one after "
      "another / both resident at once.}",
      "\\label{tab:efficiency}", "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\columnwidth}{!}{%",
      "\\begin{tabular}{lccc}", "\\toprule",
      "\\multirow{2}{*}{Method} & Time / domain & Rel. & VRAM (GiB) \\\\", " & (s) & DOCO & seq. / par. \\\\",
      "\\midrule"]
for k, name in EFF:
    r = eff[k]
    vram = r[4] if r[4] == r[5] else "%s / %s" % (r[4], r[5])
    t4.append("%s & %s & %s & %s \\\\" % (name, r[2], r[3].replace("×", "$\\times$"), vram))
t4 += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
t4 = "\n".join(t4)

doc = (r"""%% Generated by make_paper_tables_pace.py from TABLES_PART2_5080.md (RTX 5080, commit a32e7e9)""" +
       (" + CLOSED_R3.md (commit 117e497; closed-set table)" if SRC3 else "") + r""". Do not edit numbers by hand.
%% Preamble needs: booktabs, multirow, graphicx, amssymb, [table]xcolor + \definecolor{oursbg}{RGB}{232,240,252}
\documentclass[journal]{IEEEtran}
\usepackage{booktabs,multirow,graphicx,amssymb}
\usepackage[table]{xcolor}
\definecolor{oursbg}{RGB}{232,240,252}
\begin{document}
%% ---------------- tables start ----------------
""" + "\n\n".join([t1, t2, t_cs, t3, t4]) + r"""
%% ---------------- tables end ----------------
\begin{thebibliography}{1}
\bibitem{doco} DOCO (placeholder citation).
\end{thebibliography}
\end{document}
""")
open(OUT, "w", encoding="utf-8", newline="\n").write(doc)
print("wrote", OUT)

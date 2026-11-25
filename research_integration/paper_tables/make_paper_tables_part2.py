"""Build IEEE-style LaTeX tables from TABLES_PART2_5080.md (RTX 5080, seeds 1-3).

Usage: python make_paper_tables_part2.py <TABLES_PART2_5080.md> <out.tex>
Numbers are copied verbatim from the markdown (no recomputation); bold/underline follow the markdown.
"""
import re
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
md = open(SRC, encoding="utf-8").read().replace("\r", "")

# Paper names (TRIADE is the proposed method; F = DOCO with persistent optimizer, PO_LR)
NAME = {
    "DOCO+P1": "DOCO~\\cite{doco}",
    "DINOv2-L": "DINOv2-L (frozen)",
    "DOCO+DINOv2": "DOCO + DINOv2",
    "F": "DOCO-PO",
    "F+K2": "DOCO-PO + K2",
    "F+DINOv2": "DOCO-PO + DINOv2",
    "F+K2+DINOv2": "DOCO-PO + K2 + DINOv2",
    "TRIADE": "TRIADE",
    "TRIADE+K2": "TRIADE + K2",
    "TRIADE+DINOv2": "TRIADE + DINOv2",
    "TRIADE+DINOv2+K2": "TRIADE + K2 + DINOv2",
}
# Row grouping for the main tables
GROUPS = [
    ("ViT-B/16", ["DOCO+P1", "F", "F+K2", "TRIADE", "TRIADE+K2"]),
    ("Frozen foundation model", ["DINOv2-L"]),
    ("ViT-B/16 + DINOv2-L", ["DOCO+DINOv2", "F+DINOv2", "F+K2+DINOv2", "TRIADE+DINOv2", "TRIADE+DINOv2+K2"]),
]
OURS = {"TRIADE", "TRIADE+K2", "TRIADE+DINOv2", "TRIADE+DINOv2+K2"}


def tex_cell(s):
    s = s.strip()
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"<u>(.+?)</u>", r"\\underline{\1}", s)
    s = s.replace("–", "--").replace("×", "$\\times$").replace("✓", "\\checkmark")
    return s


def md_table(after_heading):
    i = md.index(after_heading)
    lines = md[i:].split("\n")
    rows, started = [], False
    for ln in lines[1:]:
        if ln.startswith("|"):
            started = True
            rows.append([c for c in ln.strip().strip("|").split("|")])
        elif started:
            break
    header, body = rows[0], [r for r in rows[2:]]
    return header, {r[0].strip(): r for r in body}, body


def main_table(heading, label, caption, suffix, ood_names):
    _, rows, _ = md_table(heading)
    ncol = 2 * len(ood_names) + 3
    out = []
    out.append("\\begin{table*}[t]")
    out.append("\\centering")
    out.append("\\caption{%s}" % caption)
    out.append("\\label{%s}" % label)
    out.append("\\setlength{\\tabcolsep}{3.2pt}")
    out.append("\\renewcommand{\\arraystretch}{1.08}")
    out.append("\\resizebox{\\textwidth}{!}{%")
    out.append("\\begin{tabular}{l" + "cc" * len(ood_names) + "ccc}")
    out.append("\\toprule")
    head = ["\\multirow{2}{*}{Method}"]
    for n in ood_names:
        head.append("\\multicolumn{2}{c}{%s%s}" % (n, suffix))
    head.append("\\multicolumn{3}{c}{Avg.}")
    out.append(" & ".join(head) + " \\\\")
    cm = []
    for k in range(len(ood_names)):
        a = 2 + 2 * k
        cm.append("\\cmidrule(lr){%d-%d}" % (a, a + 1))
    a = 2 + 2 * len(ood_names)
    cm.append("\\cmidrule(lr){%d-%d}" % (a, a + 2))
    out.append(" ".join(cm))
    out.append(" & " + " & ".join(["ACC & AUC"] * len(ood_names)) + " & ACC & AUC & H-score \\\\")
    out.append("\\midrule")
    for gi, (gname, keys) in enumerate(GROUPS):
        if gi:
            out.append("\\midrule")
        out.append("\\multicolumn{%d}{l}{\\textit{%s}} \\\\" % (ncol, gname))
        for k in keys:
            r = rows[k]
            cells = [tex_cell(c) for c in r[1:]]
            name = NAME[k]
            if k in OURS:
                name += " (ours)"
                out.append("\\rowcolor{oursbg}")
            out.append(name + " & " + " & ".join(cells) + " \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}}")
    out.append("\\end{table*}")
    return "\n".join(out)


OOD = ["Places.", "Texture", "iNatur.", "SUN", "SSB-H.", "NINCO"]
common = ("All results are averaged over three seeds; ``ours'' rows are shaded; \\textbf{bold} = best, "
          "\\underline{underline} = second best. DOCO-PO = DOCO with a persistent optimizer; K2 = source-moment logit "
          "calibration. All numbers measured on one RTX 5080.")
t1 = main_table(
    "## Table 1.", "tab:inc",
    "Results (\\%) for the ImageNet-C benchmark (severity = 5) in the OCTTA setting across six domain-shift OOD "
    "datasets. All results are averaged over fifteen constantly switching domains. The suffix ``-C'' indicates that "
    "ImageNet-C corruption is applied to the OOD dataset. " + common,
    "-C", OOD)
t2 = main_table(
    "## Table 2.", "tab:laionc",
    "Results (\\%) for the LAION-C benchmark (severity = 3, $\\kappa$ = 0.5) in the OCTTA setting across six "
    "domain-shift OOD datasets. All results are averaged over six constantly switching domains. The suffix ``-L'' "
    "indicates that LAION-C corruption is applied to the OOD dataset. " + common,
    "-L", OOD)

# Table 4: ablation
_, _, abl = md_table("## Table 4.")
t4 = ["\\begin{table*}[t]", "\\centering",
      "\\caption{Ablation study of TRIADE components (\\%). IN-C and LAION-C columns are averaged over the six OOD "
      "datasets and three seeds; Closed ACC is the closed-set ImageNet-C accuracy. PO = persistent optimizer on "
      "routed-ID samples (classification branch); PO-ALL = detection branch adapted on all samples; DINOv2 (cls/det) = "
      "frozen DINOv2-L fused into classification / unknown score.}",
      "\\label{tab:ablation}", "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\textwidth}{!}{%",
      "\\begin{tabular}{cl ccccc ccc ccc c}", "\\toprule",
      "\\multirow{2}{*}{\\#} & \\multirow{2}{*}{Configuration} & \\multirow{2}{*}{PO} & \\multirow{2}{*}{PO-ALL} & "
      "\\multirow{2}{*}{K2} & DINOv2 & DINOv2 & \\multicolumn{3}{c}{ImageNet-C} & \\multicolumn{3}{c}{LAION-C} & "
      "Closed \\\\",
      "\\cmidrule(lr){8-10} \\cmidrule(lr){11-13}",
      " & & & & & (cls) & (det) & ACC & AUC & H & ACC & AUC & H & ACC \\\\", "\\midrule"]
ABLNAME = {"F+K2+DINOv2 cls-only": "DOCO-PO + K2 + DINOv2 (cls only)",
           "F+K2+DINOv2 det-only": "DOCO-PO + K2 + DINOv2 (det only)",
           "DOCO+K2+DINOv2": "DOCO + K2 + DINOv2"}
# best / second per numeric column (ties share the mark)
num = [[float(c) for c in r[7:]] for r in abl]
marks = []
for j in range(len(num[0])):
    vals = sorted({row[j] for row in num}, reverse=True)
    marks.append((vals[0], vals[1] if len(vals) > 1 else None))
for r, nr in zip(abl, num):
    key = r[1].strip()
    name = ABLNAME.get(key, NAME.get(key, key).replace("~\\cite{doco}", ""))
    checks = [tex_cell(c) if c.strip() else "" for c in r[2:7]]
    cells = []
    for j, v in enumerate(nr):
        s = "%.2f" % v
        if v == marks[j][0]:
            s = "\\textbf{%s}" % s
        elif v == marks[j][1]:
            s = "\\underline{%s}" % s
        cells.append(s)
    pre = "\\rowcolor{oursbg}\n" if key == "TRIADE+DINOv2+K2" else ""
    if key == "TRIADE":
        t4.append("\\midrule")
    if key == "F+K2+DINOv2 cls-only":
        t4.append("\\midrule")
    t4.append(pre + r[0].strip() + " & " + name + " & " + " & ".join(checks) + " & " + " & ".join(cells) + " \\\\")
t4 += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
t4 = "\n".join(t4)

# Table 5: efficiency (system rows)
i = md.index("| Sistem |")
sys_rows = []
for ln in md[i:].split("\n")[2:]:
    if not ln.startswith("|"):
        break
    sys_rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
EFFNAME = dict(NAME)
EFFNAME["DOCO+P1"] = "DOCO"
t5 = ["\\begin{table}[t]", "\\centering",
      "\\caption{Measured cost on one RTX 5080 (wall time per domain of 9{,}984 images, including data loading; peak "
      "reserved VRAM). K2 and fusion run on the CPU ($<$1\\,s per domain). Seq./par. = GPU branches run one after "
      "another / all resident at once.}",
      "\\label{tab:efficiency}", "\\setlength{\\tabcolsep}{4pt}",
      "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lccc}", "\\toprule",
      "\\multirow{2}{*}{Method} & Time / domain & Rel. & VRAM (GiB) \\\\",
      " & (s) & DOCO & seq. / par. \\\\", "\\midrule"]
for r in sys_rows:
    k = r[0]
    vram = r[5] if r[4] == r[5] else "%s / %s" % (r[4], r[5])
    t5.append("%s & %s & %s & %s \\\\" % (EFFNAME[k].replace("~\\cite{doco}", ""), r[2], tex_cell(r[3]), vram))
t5 += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
t5 = "\n".join(t5)

body = "\n\n".join([t1, t2, t4, t5])
doc = r"""%% Generated by make_paper_tables_part2.py from TABLES_PART2_5080.md (RTX 5080, commit a32e7e9). Do not edit numbers by hand.
%% Preamble needs: booktabs, multirow, graphicx, amssymb, [table]xcolor
\documentclass[journal]{IEEEtran}
\usepackage{booktabs,multirow,graphicx,amssymb}
\usepackage[table]{xcolor}
\definecolor{oursbg}{RGB}{232,240,252}
\begin{document}
%% ---------------- tables start ----------------
""" + body + r"""
%% ---------------- tables end ----------------
\begin{thebibliography}{1}
\bibitem{doco} DOCO (placeholder citation).
\end{thebibliography}
\end{document}
"""
open(OUT, "w", encoding="utf-8", newline="\n").write(doc)
print("wrote", OUT)

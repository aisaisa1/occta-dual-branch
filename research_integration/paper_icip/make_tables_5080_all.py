"""All RTX 5080 PACE_FINAL result tables in one LaTeX file, generated from the committed CSVs on occta/setup-5080.
  python -B research_integration/paper_icip/make_tables_5080_all.py   -> research_integration/paper_icip/TABLES_5080_ALL.tex
Averages = all six OOD streams ("avg" rows), the same averaging as the paper main tables. T3 (paired tests) keeps the
pre-registered confirmatory streams (IN-C without places365) exactly as FINAL_TABLES.md.
"""
from __future__ import annotations

import csv
import io
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REF = "occta/setup-5080"
ROOT = "research_integration/port_5080/PACE_FINAL"
OUT = Path(__file__).with_name("TABLES_5080_ALL.tex")


def rows(rel):
    txt = subprocess.run(["git", "show", f"{REF}:{ROOT}/{rel}"], cwd=REPO, capture_output=True, text=True,
                         encoding="utf-8", check=True).stdout
    return list(csv.DictReader(io.StringIO(txt)))


def commit():
    return subprocess.run(["git", "rev-parse", "--short", REF], cwd=REPO, capture_output=True, text=True).stdout.strip()


f2 = lambda x: f"{float(x):.2f}"
sg = lambda x: f"{float(x):+.2f}"
BEN = ("imagenet_c", "laion_c")


def avg(rs, key="arm"):
    return {(r["benchmark"], r[key]): r for r in rs if r.get("ood") == "avg"}


def bold_best(vals, fmt=f2):
    """vals: list of floats (None allowed) -> strings, best bold, second underlined."""
    s = sorted({v for v in vals if v is not None}, reverse=True)
    out = []
    for v in vals:
        if v is None:
            out.append("--")
        elif v == s[0]:
            out.append(r"\textbf{" + fmt(v) + "}")
        elif len(s) > 1 and v == s[1]:
            out.append(r"\underline{" + fmt(v) + "}")
        else:
            out.append(fmt(v))
    return out


def table(label, caption, colspec, header, body, wide=False, size=r"\small"):
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    return "\n".join([rf"\begin{{{env}}}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", size,
                      r"\setlength{\tabcolsep}{3pt}", rf"\begin{{adjustbox}}{{max width={width}}}", rf"\begin{{tabular}}{{{colspec}}}",
                      r"\toprule", *header, r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
                      rf"\end{{{env}}}", ""])


HDR6 = [r"\multirow{2}{*}{%s} & \multicolumn{3}{c}{ImageNet-C} & \multicolumn{3}{c}{LAION-C} %s\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r" & ACC & AUC & H & ACC & AUC & H %s\\"]


def hdr6(first, extra_top="", extra_bot=""):
    return [HDR6[0] % (first, extra_top), HDR6[1], HDR6[2] % extra_bot]


def six_cols(lines):
    """lines: list of (label, {bench: (acc, auc, h)} or None-per-cell, rowprefix). Bold per column."""
    cols = [[(c[b][i] if c.get(b) else None) for _, c, _ in lines] for b in BEN for i in range(3)]
    cs = [bold_best(c) for c in cols]
    return [f"{pre}{lab} & " + " & ".join(cs[j][k] for j in range(6)) + r" \\" for k, (lab, _, pre) in enumerate(lines)]


def m(r):
    return (float(r["ACC"]), float(r["AUROC"]), float(r["H"]))


OURS = r"\rowcolor{oursbg}" + "\n"


def t_main():
    a = {(r["benchmark"], r["arm"]): r for r in rows("01_main/main_summary.csv") if r["ood"] == "avg"}
    names = [("M0", "Source-only ViT-B/16", ""), ("M1", "DOCO+P1", ""), ("M3", "DINOv2-L (frozen)", ""),
             ("M4", "DOCO+P1+DINOv2", ""), ("M2", "PACE w/o DINOv2 (F+K2)", OURS),
             ("M5", "PACE (F+K2+DINOv2)", OURS), ("M6", "TRIADE+DINOv2", ""), ("M7", "TRIADE+K2+DINOv2", "")]
    lines = [(lab, {b: (float(a[b, k]["ACC_mean"]), float(a[b, k]["AUROC_mean"]), float(a[b, k]["H_mean"]))
                    for b in BEN}, pre) for k, lab, pre in names]
    body = six_cols(lines)
    sd = [" & ".join(f"{float(a[b, k]['H_sd']):.2f}" for b in BEN) for k, _, _ in names]
    body = [ln.replace(r" \\", f" & {s} \\\\") for ln, s in zip(body, sd)]
    return table("tab:5080main", "Hasil utama OCTTA (\\%), RTX 5080, rata-rata seed 1--3 dan enam dataset OOD. SD = "
                 "simpangan baku H antar seed. TRIADE = dua prompt (kelas dari PO\\_LR, skor dari PO\\_LR\\_ALL).",
                 "lcccccccc", hdr6("Sistem", r"& \multicolumn{2}{c}{SD H} ", r"& IN-C & LAI. "), body)


def t_tests():
    rs = rows("paper_outputs/tables/T3_paired_tests.csv")
    lab = {"M2-M1": "PACE w/o DINOv2 $-$ DOCO+P1", "M5-M4": r"PACE $-$ DOCO+P1+DINOv2",
           "P2-P1": r"K2 routed known $-$ semua target", "P2-P5": r"K2 routed known $-$ acak (laju sama)",
           "M5-M7": r"PACE $-$ TRIADE+K2+DINOv2", "PS80-RS65 (F)": r"F: persistent $\gamma$8 $-$ reset $\gamma$6.5"}
    body = []
    for r in rs:
        cmp_ = lab.get(r["comparison"], r"K2: fraksi pasangan bersih (WC$-$CW), F$\to$F+K2")
        met = r"pasangan (\%)" if r["id"].startswith("H4") else r["metric"]
        if r["id"].startswith("H4"):   # stored as a fraction; FINAL_TABLES.md reports it in percent
            r = dict(r, **{c: str(100 * float(r[c])) for c in ("mean", "ci_lo", "ci_hi")})
        if r["noninferior"]:
            st = "non-inferior" if r["noninferior"] == "True" else "tidak terbukti"
        elif r["supported"] == "True":
            st = "didukung"
        elif r["id"].startswith("H2"):
            st = "terbalik (CI $<$ 0)"
        else:
            st = "tidak didukung"
        wl = f"{r['wins']}/{r['n_units']}" if r["wins"] else "--"
        body.append(f"{r['id'].split('|')[0]} & {'IN-C' if r['benchmark'] == 'imagenet_c' else 'LAION-C'} & {cmp_} & "
                    f"{met} & {sg(r['mean'])} & [{f2(r['ci_lo'])}, {f2(r['ci_hi'])}] & {wl} & "
                    f"{float(r['p_holm']):.4f} & {st}" + r" \\")
    hdr = [r"ID & Bench. & Perbandingan & Metrik & $\Delta$ & CI95 & Menang & $p_\mathrm{Holm}$ & Status \\"]
    return table("tab:5080tests", "Uji berpasangan family primer (Holm), RTX 5080. $\Delta$ = pertama $-$ kedua; "
                 "CI95 bootstrap klaster stream (IN-C: 5 stream konfirmatori, LAION-C: 6) $\\times$ 3 seed "
                 "(H3: seed 1); H5 = non-inferiority dengan margin $-0.50$ H; $p$ terendah $10^{-4}$ (1/B) sebelum Holm.",
                 "llllcclcl", hdr, body, wide=True)


def t_fact():
    rs = [r for r in rows("02_factorial/factorial_ablation.csv") if r["streams"] == "all6"]
    cells = {(r["benchmark"], r["name"]): r for r in rs if r["kind"] == "cell"}
    eff = {(r["benchmark"], r["name"], r["metric"]): float(r["value"]) for r in rs if r["kind"] == "effect"}
    ck = lambda on: r"\checkmark" if on == "1" else ""
    order = ["A000", "A100", "A010", "A110", "A001", "A101", "A011", "A111"]
    lines = [(f"{ck(c[1])} & {ck(c[2])} & {ck(c[3])}", {b: m(cells[b, c]) for b in BEN},
              OURS if c == "A111" else "") for c in order]
    body = six_cols(lines)
    body.append(r"\midrule")
    body.append(r"\multicolumn{9}{l}{\textit{Efek kondisional dan interaksi pada H ($\Delta$H)}} \\")
    for nm, lab in (("F|K2=0,D=0", "F $|$ K2=0, D=0"), ("F|K2=1,D=1", "F $|$ K2=1, D=1"),
                    ("K2|F=0,D=0", "K2 $|$ F=0, D=0"), ("K2|F=1,D=1", "K2 $|$ F=1, D=1"),
                    ("D|F=0,K2=0", "D $|$ F=0, K2=0"), ("D|F=1,K2=1", "D $|$ F=1, K2=1"),
                    ("interaction FxK2", r"Interaksi F$\times$K2"), ("interaction FxD", r"Interaksi F$\times$D"),
                    ("interaction K2xD", r"Interaksi K2$\times$D"), ("interaction FxK2xD", r"Interaksi F$\times$K2$\times$D")):
        body.append(rf"\multicolumn{{3}}{{l}}{{{lab}}} & \multicolumn{{3}}{{c}}{{{sg(eff['imagenet_c', nm, 'H'])}}} & "
                    rf"\multicolumn{{3}}{{c}}{{{sg(eff['laion_c', nm, 'H'])}}} \\")
    hdr = [r"F & K2 & D & \multicolumn{3}{c}{ImageNet-C} & \multicolumn{3}{c}{LAION-C} \\",
           r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}", r" & & & ACC & AUC & H & ACC & AUC & H \\"]
    return table("tab:5080fact", "Faktorial penuh F $\\times$ K2 $\\times$ DINOv2 (D) (\\%), RTX 5080, seed 1--3, enam "
                 "stream. Baris pertama = DOCO+P1; baris terakhir = PACE.", "ccccccccc", hdr, body)


def t_pop():
    a = avg(rows("04_population/population_ablation.csv"))
    names = [("P0", "Tanpa K2 (F)", ""), ("P1", "Semua target (PACE)", OURS), ("P2", "Routed known", ""),
             ("P3", "Routed rejected", ""), ("P4", "Acak, $N$ = routed per batch", ""),
             ("P5", "Acak, laju = routed", "")]
    orc = [("P6", r"\textit{Oracle: known saja}"), ("P7", r"\textit{Oracle: unknown saja}")]
    lines = [(lab, {b: m(a[b, k]) for b in BEN}, pre) for k, lab, pre in names]
    ext = lambda k: (" & --" * 2) if k == "P0" else \
        f" & {float(a['imagenet_c', k]['n_eff']):.1f} & {float(a['imagenet_c', k]['contamination']):.2f}"
    body = [ln.replace(r" \\", ext(k) + r" \\") for ln, (k, _, _) in zip(six_cols(lines), names)]
    body.append(r"\midrule")
    for k, lab in orc:
        body.append(lab + " & " + " & ".join(f2(x) for b in BEN for x in m(a[b, k])) + ext(k) + r" \\")
    return table("tab:5080pop", "Pengaruh populasi estimasi statistik K2 (\\%), F aktif, tanpa DINOv2, RTX 5080, seed "
                 "1--3, enam stream. $N_\\mathrm{eff}$ = sampel per batch untuk estimasi; Unk. = proporsi unknown di "
                 "dalamnya (IN-C). Oracle memakai label, hanya diagnostik.", "lcccccccc",
                 hdr6("Populasi K2", r"& \multirow{2}{*}{$N_\mathrm{eff}$} & \multirow{2}{*}{Unk.} ", "& & "), body)


def t_ratio():
    rs = rows("05_unknown_ratio/e5a_summary.csv")
    cell = {(r["ratio"], r["system"]): r for r in rs if r["metric"] == ""}
    con = {(r["ratio"], r["system"], r["metric"]): r for r in rs if r["metric"]}
    R = ["0.1", "0.25", "0.5"]
    sysn = [("DOCO", "DOCO+P1"), ("F", "F"), ("F+K2 routed-known", "F+K2 routed known"),
            ("F+K2 all-target", "F+K2 semua target")]
    cols = [[float(cell["0.0", s]["ACC"]) for s, _ in sysn]]
    for r in R:
        for k in ("ACC", "AUROC", "H"):
            cols.append([float(cell[r, s][k]) for s, _ in sysn])
    cs = [bold_best(c) for c in cols]
    body = [(OURS if s == "F+K2 all-target" else "") + lab + " & " + " & ".join(c[i] for c in cs) + r" \\"
            for i, (s, lab) in enumerate(sysn)]
    body.append(r"\midrule")
    for s, lab in (("F+K2 all-target - F", r"$\Delta$H semua target $-$ F"),
                   ("F+K2 all-target - F+K2 routed-known", r"$\Delta$H semua target $-$ routed")):
        parts = [rf"\multicolumn{{3}}{{c}}{{{sg(con[r, s, 'H']['mean'])} [{f2(con[r, s, 'H']['ci_lo'])}, "
                 rf"{f2(con[r, s, 'H']['ci_hi'])}]}}" for r in R]
        body.append(f"{lab} & -- & " + " & ".join(parts) + r" \\")
    hdr = [r"\multirow{2}{*}{Metode} & $r$=0 & \multicolumn{3}{c}{$r$=0.10} & \multicolumn{3}{c}{$r$=0.25} & "
           r"\multicolumn{3}{c}{$r$=0.50} \\", r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
           r" & ACC & ACC & AUC & H & ACC & AUC & H & ACC & AUC & H \\"]
    return table("tab:5080ratio", "Sensitivitas terhadap proporsi unknown $r$ (\\%), ImageNet-C, RTX 5080, \\textbf{seed 1, "
                 "eksploratif}; adaptasi dijalankan ulang pada tiap $r$; 6 stream $\\times$ 15 domain; tanpa DINOv2. "
                 "CI95 bootstrap klaster stream. Pada $r=0$ hanya ACC terdefinisi.", "lcccccccccc", hdr, body, wide=True)


def t_calib():
    a = avg(rows("11_calibration/calibration_alternatives.csv"))
    names = [("C0", "Tanpa K2", ""), ("C1", "Koreksi mean saja", ""), ("C2", "Skala SD saja", ""),
             ("C3", "Affine batch, tanpa EMA", ""), ("C5_lam0.25", r"Affine EMA, shrinkage $\lambda$=0.25", ""),
             ("C5_lam0.5", r"Affine EMA, shrinkage $\lambda$=0.50", ""),
             ("C5_lam0.75", r"Affine EMA, shrinkage $\lambda$=0.75", ""),
             ("C4", r"Affine EMA $\rho$=0.9 (K2 default, $\lambda$=1)", OURS)]
    return table("tab:5080calib", "Alternatif kalibrasi (\\%), F aktif, tanpa DINOv2, RTX 5080, seed 1--3, enam stream. "
                 "Shrinkage $\\lambda$: interpolasi antara identitas ($\\lambda$=0) dan K2 penuh ($\\lambda$=1).",
                 "lcccccc", hdr6("Kalibrasi"), six_cols([(lab, {b: m(a[b, k]) for b in BEN}, pre) for k, lab, pre in names]))


def t_fusion():
    a = avg(rows("12_fusion/fusion_ablation.csv"))
    names = [("U00", "Tanpa fusi (PACE w/o DINOv2)", ""), ("U10", "Fusi kelas saja", ""),
             ("U01", "Fusi skor saja", ""), ("U11|cls_prob", "Keduanya, kelas = rata-rata probabilitas", ""),
             ("U11|det_raw", "Keduanya, skor = energi mentah (tanpa RunningZ)", ""),
             ("U11", "Keduanya, log-softmax + RunningZ (PACE)", OURS)]
    return table("tab:5080fusion", "Ablasi fusi DINOv2 (\\%), RTX 5080, seed 1--3, enam stream. Varian "
                 "\\texttt{cls\\_rawlogit} identik dengan PACE (argmax sama) dan tidak ditampilkan.", "lcccccc",
                 hdr6("Fusi"), six_cols([(lab, {b: m(a[b, k]) for b in BEN}, pre) for k, lab, pre in names]))


def t_sens():
    a = avg(rows("09_sensitivity/parameter_sensitivity.csv"))
    body = []
    groups = [("PACE", "rho", ["0.0", "0.5", "0.7", "0.9", "0.95", "0.99"], r"EMA K2 $\rho$", "0.9"),
              ("PACE", "eps", ["1e-05", "1e-06", "1e-07"], r"$\epsilon$ K2", "1e-06"),
              ("PACE", "alpha_cls", ["0.0", "0.25", "0.5", "0.75", "1.0"], r"Bobot fusi kelas $\alpha_\mathrm{cls}$", "0.5"),
              ("PACE", "alpha_det", ["0.0", "0.25", "0.5", "0.75", "1.0"], r"Bobot fusi skor $\alpha_\mathrm{det}$", "0.5"),
              ("F+K2", "rho", ["0.0", "0.5", "0.7", "0.9", "0.95", "0.99"], r"EMA K2 $\rho$ (tanpa DINOv2)", "0.9")]
    for sysn, p, vals, lab, dflt in groups:
        body.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{lab}}}}} \\")
        lines = [(("" if v != dflt else r"\textbf{*}~") + v, {b: m(a[b, f"{sysn}|{p}{v}"]) for b in BEN}, "")
                 for v in vals]
        body += six_cols(lines)
    return table("tab:5080sens", "Sensitivitas parameter (\\%), RTX 5080, seed 1--3, enam stream. * = nilai default "
                 "(dibekukan sebelum run). $\\alpha$ = bobot cabang ViT (1 = ViT saja, 0 = DINOv2 saja). Bold/underline "
                 "dihitung per blok.", "lcccccc", hdr6("Nilai"), body)


def t_cont():
    rs = rows("10_continual/e10_summary.csv")
    cell = {(r["order"], r["system"]): r for r in rs if r["metric"] == ""}
    dif = {r["system"]: r for r in rs if r["order"] == "S1 - S0" and r["metric"] == "H"}
    body = []
    for s in ("DOCO", "F", "F+K2", "PACE (F+K2+DINO)"):
        d = dif[s]
        lab = {"DOCO": "DOCO+P1", "PACE (F+K2+DINO)": "PACE"}.get(s, s)
        body.append(f"{lab} & " + " & ".join(f2(cell[o, s][k]) for o in ("S0", "S1") for k in ("ACC", "AUROC", "H"))
                    + f" & {sg(d['mean'])} [{f2(d['ci_lo'])}, {f2(d['ci_hi'])}] & {float(d['p']):.2f}" + r" \\")
    hdr = [r"\multirow{2}{*}{Sistem} & \multicolumn{3}{c}{Urutan S0 (native)} & \multicolumn{3}{c}{Urutan S1} & "
           r"\multirow{2}{*}{$\Delta$H S1$-$S0 [CI95]} & \multirow{2}{*}{$p$} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r" & ACC & AUC & H & ACC & AUC & H & & \\"]
    return table("tab:5080order", "Efek urutan domain (\\%), ImageNet-C, RTX 5080, \\textbf{seed 1, eksploratif}, 6 "
                 "stream. Tidak ada efek urutan yang signifikan.", "lcccccccc", hdr, body)


def t_eff():
    rs = rows("paper_outputs/tables/T6_efficiency.csv")
    nm = {"DOCO+P1": "DOCO+P1", "F": "F", "F+K2": "PACE w/o DINOv2", "TRIADE": "TRIADE",
          "DOCO+DINOv2": "DOCO+P1+DINOv2", "F+K2+DINOv2": "PACE", "TRIADE+DINOv2+K2": "TRIADE+K2+DINOv2"}
    body = []
    for r in rs:
        if r["variant"] != "B0 native":
            continue
        bw = "2" if "TRIADE" in r["system"] else "1"
        par = f2(r["vram_par_gib"]) if r["vram_par_gib"] != r["vram_seq_gib"] else "--"
        body.append(rf"{nm[r['system']]} & {bw} & {float(r['s_per_domain']):.1f} & {float(r['rel_doco']):.2f}$\times$ & "
                    f"{f2(r['vram_seq_gib'])} & {par} & {r['H_imagenet_c'] or '--'}" + r" \\")
    b1 = {(r["streams"], r["system"]): r for r in rows("08_efficiency/e8_b1_summary.csv")}
    c = "confirmatory5"
    body += [r"\midrule", r"\multicolumn{7}{l}{\textit{B1: satu backward per batch untuk TRIADE (seed 1, 5 stream konfirmatori)}} \\"]
    for k, lab in (("M7-B1 (TRIADE-B1+K2+DINO)", "TRIADE-B1+K2+DINOv2"), ("M5 (PACE+DINO)", "PACE")):
        body.append(rf"{lab} & 1 & -- & -- & -- & -- & {f2(b1[c, k]['H'])} \\")
    d = [r for r in rows("08_efficiency/e8_b1_summary.csv") if r["streams"] == c and r["metric"] == "H"
         and r["system"].startswith("M5")][0]
    body.append(rf"\multicolumn{{6}}{{l}}{{$\Delta$H PACE $-$ TRIADE-B1+K2+DINOv2 [CI95]}} & "
                rf"{sg(d['mean'])} [{f2(d['ci_lo'])}, {f2(d['ci_hi'])}] \\")
    body += [r"\midrule", r"\multicolumn{7}{l}{\textit{B2: waktu disamakan dengan PACE --- tidak layak: dua trajektori "
             r"TRIADE tanpa refine 226 s vs PACE 207 s per domain}} \\"]
    hdr = [r"Sistem & Backward/batch & s/domain & Rel. DOCO & VRAM seq. (GiB) & VRAM par. (GiB) & H IN-C \\"]
    return table("tab:5080eff", "Biaya single vs dual branch, RTX 5080. B0 = waktu per domain IN-C (9.984 citra, termasuk "
                 "loading) pada GPU idle dan VRAM reserved puncak (cabang berurutan / paralel). H = 5 stream "
                 "konfirmatori, seed 1--3 (B0) atau seed 1 (B1).", "lcccccc", hdr, body, wide=True)


def main():
    parts = [f"%% Generated by make_tables_5080_all.py from {REF} @ {commit()} ({ROOT}). Do not edit numbers by hand.",
             r"\documentclass[journal]{IEEEtran}", r"\usepackage{booktabs,multirow,graphicx,amssymb,adjustbox}",
             r"\usepackage[table]{xcolor}", r"\definecolor{oursbg}{RGB}{232,240,252}", r"\begin{document}",
             r"\section*{Ringkasan tabel hasil RTX 5080 (PACE\_FINAL)}",
             r"Tabel per-dataset OOD (ImageNet-C, LAION-C) dan closed-set ada di \texttt{paper\_tables/TABLES\_PACE\_5080\_paper.tex}.",
             r"Semua rata-rata di bawah memakai enam stream OOD, kecuali Tabel uji berpasangan dan efisiensi (stream konfirmatori).",
             ""]
    for fn in (t_main, t_tests, t_fact, t_pop, t_ratio, t_calib, t_fusion, t_sens, t_cont, t_eff):
        parts.append(fn())
    parts.append(r"\end{document}")
    OUT.write_bytes(("\n".join(parts) + "\n").encode("utf-8"))
    print(OUT)


if __name__ == "__main__":
    main()

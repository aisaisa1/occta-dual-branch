"""Mechanism analysis by factor (CPU, read-only, post-hoc on stored logits; no GPU; labels only for offline evaluation).
One machine per run (roots/env identical to tables_part2.py; never mix machines). Per benchmark (ImageNet-C, LAION-C):
  F1 corruption family  noise / blur / weather / digital (Hendrycks & Dietterich 2019 grouping) for IN-C; per corruption for
                        LAION. Component deltas per family, Kruskal-Wallis across families, and Spearman between the
                        label-free feature-statistic shift of a domain and the K2 gain on that domain.
  F2 OOD source         component deltas per OOD stream; near (SSB-Hard, NINCO) vs far; frozen DINOv2-L AUROC as proximity proxy.
  F3 unknown proportion post-hoc re-run of the post-hoc components (K2, RunningZ, fusion) on order-preserving subsampled streams
                        with unknown fraction 0.10/0.25/0.50/0.75. The ViT-B adaptation itself saw the 1:1 stream (fixed); this
                        is a sensitivity check of the calibration/fusion only, not of the adaptation. 0.50 = no subsampling
                        (must equal the main table).
  F4 domain order       deltas by position in the stream (Spearman vs position, early vs late domains; position is confounded with
                        the corruption because the order is fixed) and first vs last 20% of batches inside each domain.
  F5 representation     in the space K2 standardises, f = (logits - b) W^+ (768-d pre-head features recovered from the head):
                        per-dimension mean shift |mu-mu_src|/sd_src, log std ratio vs source, mean |feature correlation|,
                        top-1 margin (known vs unknown), energy separation d', ViT-DINO score rank correlation; before and after
                        K2; Spearman of each against the per-domain K2 AUROC gain.
Arms and their definitions are identical to tables_part2.py (asserted by reproducing its averages in the control line).
  PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.mechanism_factors > research_integration/port_5080/MECHANISM_FACTORS_5080.md
Env: tables_part2 roots, T2_MACHINE, MF_OUT (json, default port_5080/MECHANISM_FACTORS_5080.json), MF_BENCH (default imagenet_c,laion_c).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.port_5080 import tables_part2 as T
from research_integration.strong_method.diag import final_tables_k2 as FK

E = os.environ.get
OUT = Path(E("MF_OUT", str(T.REPO / "research_integration/port_5080/MECHANISM_FACTORS_5080.json")))
BENCHES = E("MF_BENCH", "imagenet_c,laion_c").split(",")
FAM = {"noise": [0, 1, 2], "blur": [3, 4, 5, 6], "weather": [7, 8, 9, 10], "digital": [11, 12, 13, 14]}
NEAR = {"ssb_hard", "ninco"}
RATIOS = [0.10, 0.25, 0.50, 0.75]
EDGE = 0.2
BS = 64
SIM_ARMS = ["DOCO+P1", "F", "F+K2", "DOCO+DINOv2", "F+K2+DINOv2", "TRIADE+DINOv2+K2"]
PAIRS = [("F", "DOCO+P1", "optimizer persisten (F − DOCO)"), ("F+K2", "F", "kalibrasi K2 (F+K2 − F)"),
         ("TRIADE", "F", "skor PO_LR_ALL (TRIADE − F)"), ("F+K2+DINOv2", "F+K2", "fusi DINOv2 (F+K2+DINOv2 − F+K2)"),
         ("TRIADE+DINOv2+K2", "DOCO+P1", "sistem penuh (TRIADE+DINOv2+K2 − DOCO)")]
CTRL_ARMS = ["DOCO+P1", "F+K2", "TRIADE", "TRIADE+K2", "DOCO+DINOv2", "F+K2+DINOv2", "TRIADE+DINOv2+K2"]
FUSED = ("DOCO+DINOv2", "F+K2+DINOv2", "TRIADE+DINOv2+K2")
MISSING = []


class System:
    """Continual post-hoc state of one stream (K2 and RunningZ), exactly as tables_part2.stream_seed."""

    def __init__(s, has_all):
        s.has_all, s.k1, s.k2 = has_all, FK.K2(), FK.K2()
        s.z = {a: (RunningZ(), RunningZ()) for a in FUSED}

    def step(s, L0, L1, L2, Ld):
        K1 = s.k1(L1); lpd, ed = logsm(Ld), lse(Ld); l0, lk = logsm(L0), logsm(K1); e0, ek = lse(L0), lse(K1)
        cls = {"DOCO+P1": l0, "DINOv2-L": lpd, "F": logsm(L1), "F+K2": lk, "DOCO+DINOv2": (l0 + lpd) / 2, "F+K2+DINOv2": (lk + lpd) / 2}
        det = {"DOCO+P1": e0, "DINOv2-L": ed, "F": lse(L1), "F+K2": ek,
               "DOCO+DINOv2": s.z["DOCO+DINOv2"][0](e0) + s.z["DOCO+DINOv2"][1](ed),
               "F+K2+DINOv2": s.z["F+K2+DINOv2"][0](ek) + s.z["F+K2+DINOv2"][1](ed)}
        if s.has_all:
            K2a = s.k2(L2); e2 = lse(K2a)
            cls.update({"TRIADE": cls["F"], "TRIADE+K2": lk, "TRIADE+DINOv2+K2": cls["F+K2+DINOv2"]})
            det.update({"TRIADE": lse(L2), "TRIADE+K2": e2,
                        "TRIADE+DINOv2+K2": s.z["TRIADE+DINOv2+K2"][0](e2) + s.z["TRIADE+DINOv2+K2"][1](ed)})
        return cls, det, K1, ed


def metrics(cls, det, y, idx=None, arms=None):
    idx = np.arange(len(y)) if idx is None else idx
    yy = y[idx]; kn = yy >= 0; r = {}
    for a in (arms or cls):
        if a not in cls:
            continue
        acc = 100 * float((cls[a][idx].argmax(1)[kn] == yy[kn]).mean()); r[f"{a}|acc"] = acc
        u = 100 * float(roc_auc_score(kn, det[a][idx])); r[f"{a}|auroc"] = u; r[f"{a}|h"] = 100 * hm(acc / 100, u / 100)
    return r


def rep_stats(L, ed, y, rng):
    """Label-free feature statistics in the K2 space (+ label-based separation, offline only)."""
    f = (L.astype(np.float64) - FK.B) @ FK.PINV.T
    mu, sd = f.mean(0), f.std(0) + 1e-6
    sub = rng.choice(len(f), size=min(4000, len(f)), replace=False)
    C = np.corrcoef(f[sub].T); C = np.abs(C[~np.eye(len(C), dtype=bool)])
    top = np.partition(L, -2, axis=1)[:, -2:]; mg = top[:, 1] - top[:, 0]
    kn = y >= 0; e = lse(L)
    dprime = (e[kn].mean() - e[~kn].mean()) / np.sqrt(0.5 * (e[kn].var() + e[~kn].var()))
    return {"shift": float(np.mean(np.abs(mu - FK.MU_SRC) / FK.SD_SRC)), "logsd": float(np.mean(np.log(sd / FK.SD_SRC))),
            "corr": float(np.nanmean(C)), "margin_kn": float(mg[kn].mean()), "margin_unk": float(mg[~kn].mean()),
            "margin_gap": float(mg[kn].mean() - mg[~kn].mean()), "dprime": float(dprime),
            "rho_vit_dino": float(spearmanr(e, ed)[0])}


def subsample(y, frac_unk, rng):
    """Order-preserving subsample with the requested unknown fraction (drops unknowns if frac<0.5, knowns if >0.5)."""
    kn = np.flatnonzero(y >= 0); un = np.flatnonzero(y < 0)
    if abs(frac_unk - 0.5) < 1e-9:
        return np.arange(len(y))
    if frac_unk < 0.5:
        un = rng.choice(un, size=int(round(len(kn) * frac_unk / (1 - frac_unk))), replace=False)
    else:
        kn = rng.choice(kn, size=int(round(len(un) * (1 - frac_unk) / frac_unk)), replace=False)
    return np.sort(np.concatenate([kn, un]))


def run_stream(bn, st, seed):
    b = T.BENCH[bn]; keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    has_all = all(T.load_run(b, st, seed, "PO_LR_ALL", k) is not None for k in keys)
    if not has_all:
        MISSING.append(f"{bn} {st} s{seed}: PO_LR_ALL incomplete (TRIADE arms absent)")
    main = System(has_all); sims = {r: System(has_all) for r in RATIOS if r != 0.5}
    rng = np.random.default_rng(1000 * seed + T.ST.index(st)); out = []
    for d, k in enumerate(keys):
        za, zf, fd = T.load_a0(b, st, seed, k), T.load_run(b, st, seed, "PO_LR", k), b["dino"] / st / f"{k}.npz"
        if za is None or zf is None or not fd.is_file():
            MISSING.append(f"{bn} {st} s{seed} {k}: A0={za is not None} PO_LR={zf is not None} DINO={fd.is_file()}")
            return None
        y = zf["labels"]; zd = np.load(fd)
        assert np.array_equal(za["labels"], y) and np.array_equal(zd["labels"], y), (bn, st, seed, k)
        L0, L1, Ld = za["logits"], zf["logits"], zd["logits"]
        L2 = T.load_run(b, st, seed, "PO_LR_ALL", k)["logits"] if has_all else None
        cls, det, K1, ed = main.step(L0, L1, L2, Ld)
        rec = {"bench": bn, "stream": st, "seed": seed, "d": d, "domain": k, **metrics(cls, det, y)}
        nb = -(-len(y) // BS); e = max(1, int(round(EDGE * nb))); bi = np.arange(len(y)) // BS
        for tag, idx in (("early", np.flatnonzero(bi < e)), ("late", np.flatnonzero(bi >= nb - e))):
            for kk, v in metrics(cls, det, y, idx, ["DOCO+P1", "F", "F+K2", "TRIADE+DINOv2+K2"]).items():
                rec[f"{tag}:{kk}"] = v
        for tag, L in (("raw", L1), ("k2", K1)):
            for kk, v in rep_stats(L, ed, y, rng).items():
                rec[f"rep_{tag}:{kk}"] = v
        for r, sy in sims.items():
            idx = subsample(y, r, np.random.default_rng(int(1e6 * r) + 100 * seed + 7 * d + T.ST.index(st)))
            c2, d2, _, _ = sy.step(L0[idx], L1[idx], None if L2 is None else L2[idx], Ld[idx])
            for kk, v in metrics(c2, d2, y[idx], arms=SIM_ARMS).items():
                rec[f"r{r:.2f}:{kk}"] = v
        for kk in SIM_ARMS:
            for m in ("acc", "auroc", "h"):
                if f"{kk}|{m}" in rec:
                    rec[f"r0.50:{kk}|{m}"] = rec[f"{kk}|{m}"]
        out.append(rec)
    return out


# ---------------------------------------------------------------- aggregation
def dom_table(recs):
    """Seed-mean per (bench, stream, d); value None when a key is missing in any seed."""
    g = {}
    for r in recs:
        g.setdefault((r["bench"], r["stream"], r["d"]), []).append(r)
    tab = {}
    for key, rs in g.items():
        keys = set.intersection(*[set(x) for x in rs]) - {"bench", "stream", "seed", "d", "domain"}
        tab[key] = {kk: float(np.mean([x[kk] for x in rs])) for kk in keys}
        tab[key]["n_seeds"] = len(rs); tab[key]["domain"] = rs[0]["domain"]
    return tab


def dv(row, a, b, m, pre=""):
    ka, kb = f"{pre}{a}|{m}", f"{pre}{b}|{m}"
    return row[ka] - row[kb] if ka in row and kb in row else None


def mean_or(v):
    v = [x for x in v if x is not None]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def f(x, sign=True, nd=2):
    return "–" if x is None else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def sp(x, y):
    m = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(m) < 5:
        return None, None, len(m)
    r = spearmanr([a for a, _ in m], [b for _, b in m]); return float(r[0]), float(r[1]), len(m)


def report(recs, tab, P):
    for bn in BENCHES:
        rows = {k: v for k, v in tab.items() if k[0] == bn}
        if not rows:
            P(f"\n## {bn}: tidak ada data lengkap\n"); continue
        nd = max(k[2] for k in rows) + 1; corr = T.BENCH[bn]["corr"]
        P(f"\n## {'ImageNet-C' if bn == 'imagenet_c' else 'LAION-C'} ({len({k[1] for k in rows})} aliran × {nd} domain, rata-rata seed)\n")
        # control: reproduce the table averages
        P("**Kontrol reproduksi** (rata-rata H atas aliran, harus sama dengan Tabel 1/2 mesin ini): " + ", ".join(
            f"{a} {f(mean_or([r.get(f'{a}|h') for r in rows.values()])[0], False)}" for a in CTRL_ARMS))
        # F1
        P("\n### F1. Jenis korupsi\n")
        groups = FAM if bn == "imagenet_c" else {c: [i] for i, c in enumerate(corr)}
        P("| Komponen | Metrik | " + " | ".join(groups) + " | Kruskal–Wallis p |"); P("|---|---|" + "---:|" * (len(groups) + 1))
        for a, b2, lab in PAIRS:
            for m in ("h", "auroc", "acc"):
                vals = {g: [dv(r, a, b2, m) for k, r in rows.items() if k[2] in ix] for g, ix in groups.items()}
                ms = [mean_or(v)[0] for v in vals.values()]
                pk = "–"
                if all(len([x for x in v if x is not None]) >= 3 for v in vals.values()) and len(groups) > 1:
                    try:
                        pk = f"{kruskal(*[[x for x in v if x is not None] for v in vals.values()]).pvalue:.3g}"
                    except ValueError:
                        pk = "–"
                P(f"| {lab} | Δ{m.upper()} | " + " | ".join(f(x) for x in ms) + f" | {pk} |")
        sh = {g: mean_or([r.get("rep_raw:shift") for k, r in rows.items() if k[2] in ix])[0] for g, ix in groups.items()}
        ls = {g: mean_or([r.get("rep_raw:logsd") for k, r in rows.items() if k[2] in ix])[0] for g, ix in groups.items()}
        P("| pergeseran statistik fitur (F, sebelum K2) | mean shift |μ−μ_src|/σ_src | " + " | ".join(f(sh[g], False, 3) for g in groups) + " | |")
        P("| | log(σ/σ_src) | " + " | ".join(f(ls[g], True, 3) for g in groups) + " | |")
        gain = [dv(r, "F+K2", "F", "auroc") for r in rows.values()]; gaina = [dv(r, "F+K2", "F", "acc") for r in rows.values()]
        for nm, xs in (("mean shift", [r.get("rep_raw:shift") for r in rows.values()]),
                       ("|log σ ratio|", [None if r.get("rep_raw:logsd") is None else abs(r["rep_raw:logsd"]) for r in rows.values()])):
            ra, pa, n = sp(xs, gain); rc, pc, _ = sp(xs, gaina)
            P(f"\nSpearman (n={n} domain×aliran) {nm} vs gain K2: ΔAUROC ρ={f(ra)} (p={f(pa, False, 3)}), ΔACC ρ={f(rc)} (p={f(pc, False, 3)})")
        # F2
        P("\n### F2. Sumber OOD\n")
        P("| Aliran | dekat? | AUROC DINOv2-L | " + " | ".join(f"ΔH {lab.split(' (')[0]}" for _, _, lab in PAIRS) + " | ΔAUROC K2 | ΔAUROC DINO |")
        P("|---|---|---:|" + "---:|" * (len(PAIRS) + 2))
        near_far = {True: {p[2]: [] for p in PAIRS}, False: {p[2]: [] for p in PAIRS}}
        for st in T.ST:
            rs = [r for k, r in rows.items() if k[1] == st]
            if not rs:
                continue
            ds = []
            for a, b2, lab in PAIRS:
                v = mean_or([dv(r, a, b2, "h") for r in rs])[0]; ds.append(v)
                if v is not None:
                    near_far[st in NEAR][lab].append(v)
            P(f"| {T.NAMES[st]} | {'ya' if st in NEAR else 'tidak'} | {f(mean_or([r.get('DINOv2-L|auroc') for r in rs])[0], False)} | "
              + " | ".join(f(x) for x in ds) + f" | {f(mean_or([dv(r, 'F+K2', 'F', 'auroc') for r in rs])[0])} | "
              f"{f(mean_or([dv(r, 'F+K2+DINOv2', 'F+K2', 'auroc') for r in rs])[0])} |")
        for nr in (True, False):
            P(f"| rata-rata {'dekat (SSB-H, NINCO)' if nr else 'jauh (4 lainnya)'} | | | "
              + " | ".join(f(mean_or(near_far[nr][p[2]])[0]) for p in PAIRS) + " | | |")
        # F3
        P("\n### F3. Proporsi unknown (simulasi post-hoc; adaptasi ViT tetap 1:1)\n")
        P("| fraksi unknown | " + " | ".join(f"{a} AUROC / H" for a in SIM_ARMS) + " | gain K2 ΔAUROC | sistem penuh − DOCO ΔH |")
        P("|---|" + "---:|" * (len(SIM_ARMS) + 2))
        for r in RATIOS:
            pre = f"r{r:.2f}:"
            cells = [f"{f(mean_or([x.get(f'{pre}{a}|auroc') for x in rows.values()])[0], False)} / "
                     f"{f(mean_or([x.get(f'{pre}{a}|h') for x in rows.values()])[0], False)}" for a in SIM_ARMS]
            P(f"| {r:.2f}{' (utama)' if r == 0.5 else ''} | " + " | ".join(cells)
              + f" | {f(mean_or([dv(x, 'F+K2', 'F', 'auroc', pre) for x in rows.values()])[0])}"
              f" | {f(mean_or([dv(x, 'TRIADE+DINOv2+K2', 'DOCO+P1', 'h', pre) for x in rows.values()])[0])} |")
        # F4
        P("\n### F4. Urutan domain\n")
        P("| posisi | domain | " + " | ".join(f"ΔH {lab.split(' (')[0]}" for _, _, lab in PAIRS) + " |"); P("|---:|---|" + "---:|" * len(PAIRS))
        per_pos = {p[2]: [] for p in PAIRS}
        for d in range(nd):
            rs = [r for k, r in rows.items() if k[2] == d]; vs = []
            for a, b2, lab in PAIRS:
                v = mean_or([dv(r, a, b2, "h") for r in rs])[0]; vs.append(v); per_pos[lab].append(v)
            P(f"| {d} | {corr[d]} | " + " | ".join(f(x) for x in vs) + " |")
        ln = ["Spearman posisi vs ΔH:"]
        for lab, v in per_pos.items():
            rr, pp, _ = sp(list(range(nd)), v) if nd >= 5 else (None, None, 0)
            q = max(1, nd // 3)
            ln.append(f"{lab.split(' (')[0]} ρ={f(rr)} (p={f(pp, False, 3)}), awal {f(mean_or(v[:q])[0])} vs akhir {f(mean_or(v[-q:])[0])}")
        P(ln[0] + " " + "; ".join(ln[1:]) + ". Posisi terkonfound dengan jenis korupsi karena urutan tetap.")
        P(f"\nDi dalam domain (batch {int(EDGE * 100)}% pertama vs {int(EDGE * 100)}% terakhir):\n")
        P("| Komponen | ΔACC awal | ΔACC akhir | ΔAUROC awal | ΔAUROC akhir |"); P("|---|---:|---:|---:|---:|")
        for a, b2, lab in [("F", "DOCO+P1", "optimizer persisten (F − DOCO)"), ("F+K2", "F", "kalibrasi K2 (F+K2 − F)"),
                           ("TRIADE+DINOv2+K2", "DOCO+P1", "sistem penuh − DOCO")]:
            P(f"| {lab} | " + " | ".join(f(mean_or([dv(r, a, b2, m, f'{t}:') for r in rows.values()])[0])
                                       for m in ("acc", "auroc") for t in ("early", "late")) + " |")
        # F5
        P("\n### F5. Sifat representasi (ruang fitur K2, aliran F)\n")
        P("| Statistik | sebelum K2 | sesudah K2 | Spearman (sebelum) vs ΔAUROC K2 | Spearman (perubahan) vs ΔAUROC K2 |")
        P("|---|---:|---:|---:|---:|")
        for s, lab in (("shift", "mean shift |μ−μ_src|/σ_src"), ("logsd", "log(σ/σ_src)"), ("corr", "mean |korelasi fitur|"),
                       ("margin_kn", "margin top-1 known"), ("margin_unk", "margin top-1 unknown"), ("margin_gap", "selisih margin known−unknown"),
                       ("dprime", "separasi energi d′ (label, offline)"), ("rho_vit_dino", "korelasi rank skor ViT–DINO")):
            pre = [r.get(f"rep_raw:{s}") for r in rows.values()]; post = [r.get(f"rep_k2:{s}") for r in rows.values()]
            ch = [None if a is None or b2 is None else b2 - a for a, b2 in zip(pre, post)]
            r1, p1, n = sp(pre, gain); r2, p2, _ = sp(ch, gain)
            P(f"| {lab} | {f(mean_or(pre)[0], False, 3)} | {f(mean_or(post)[0], False, 3)} | ρ={f(r1)} (p={f(p1, False, 3)}) | "
              f"ρ={f(r2)} (p={f(p2, False, 3)}) |")
        P(f"\nn = {len(gain)} pasangan domain×aliran (rata-rata seed). d′ dan AUROC hampir tautologis; statistik tanpa label "
          "(shift, σ, korelasi, margin, korelasi skor) adalah yang informatif.")


def main():
    t0 = time.perf_counter(); recs = []
    for bn in BENCHES:
        for st in E("MF_STREAMS", ",".join(T.ST)).split(","):
            for seed in (1, 2, 3):
                r = run_stream(bn, st, seed)
                if r:
                    recs += r
                print(f"{bn} {st} s{seed} {'ok' if r else 'MISSING'} {time.perf_counter() - t0:7.0f}s", file=os.sys.stderr, flush=True)
    tab = dom_table(recs); lines = []
    P = lambda s="": lines.append(s)  # noqa: E731
    P(f"# Analisis mekanisme per faktor ({T.MACHINE}, seed 1–3)\n")
    P("Dihasilkan oleh research_integration/port_5080/mechanism_factors.py (CPU, read-only, logit tersimpan). Definisi arm identik "
      "dengan tables_part2.py. Δ = komponen − pembanding, rata-rata domain lalu aliran, nilai per domain = rata-rata 3 seed. "
      "Uji lintas domain tidak independen penuh (domain berurutan dalam satu aliran); p dibaca sebagai deskriptif.")
    if MISSING:
        P("\n**Input belum lengkap:**\n"); [P(f"- {m}") for m in MISSING]
    report(recs, tab, P)
    print("\n".join(lines))
    OUT.write_text(json.dumps({"machine": T.MACHINE, "missing": MISSING, "records": recs}, indent=0))


if __name__ == "__main__":
    main()

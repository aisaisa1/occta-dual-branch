"""PACE final figures (spec P; Matplotlib, PDF + PNG) from the stage CSVs / per-sample predictions. Figures whose inputs are
not available yet (E3 for F5/F7, E5A for F6) are skipped and listed.
  F1 heatmap 15x6 dH / dACC / dAUROC (M5 - M4), IN-C and LAION-C (6x6)
  F2 before/after K2: margin change histogram and known/unknown energy (F vs F+K2), pooled over seeds
  F3 runtime (idle-GPU, Part 2 B0) vs H and vs AUROC per system
  F4 H per domain position (M1, M2, M4, M5), IN-C and LAION-C
  F5 gamma x rho heatmap on dev (needs E3 PS arms)     F6 unknown ratio (needs E5A)     F7 optimizer trajectories (E3 logs)
  F8 failure analysis: dH(M5 - M4) per corruption group x OOD, worst/best cells marked
  python -B -m research_integration.port_5080.pace_final.figures
"""
from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
EXP = Path(os.environ["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS"
FIG = EXP / "paper_outputs/figures"
MIR = REPO / "research_integration/port_5080/PACE_FINAL/paper_outputs/figures"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
STN = ["Places", "Textures", "iNat", "SUN", "SSB-H", "NINCO"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 150, "savefig.bbox": "tight"})
SKIPPED = []


def rd(p):
    return list(csv.DictReader(open(p))) if p.is_file() else []


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); MIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
        (MIR / f"{name}.{ext}").write_bytes((FIG / f"{name}.{ext}").read_bytes())
    plt.close(fig)


def f1():
    brk = rd(EXP / "07_dataset/ood_corruption_breakdown.csv")
    for bn, nd in (("imagenet_c", 15), ("laion_c", 6)):
        rows = [r for r in brk if r["benchmark"] == bn and r["comparison"] == "M5-M4"]
        doms = [r["corruption"] for r in sorted(rows, key=lambda r: int(r["domain_position"])) if r["ood"] == "places365"]
        fig, axs = plt.subplots(1, 3, figsize=(12, 0.32 * nd + 1.6))
        for ax, m in zip(axs, ("dH", "dACC", "dAUROC")):
            A = np.full((nd, 6), np.nan)
            for r in rows:
                A[int(r["domain_position"]), ST.index(r["ood"])] = float(r[m])
            v = np.nanmax(np.abs(A))
            im = ax.imshow(A, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
            ax.set_xticks(range(6)); ax.set_xticklabels(STN, rotation=45, ha="right"); ax.set_yticks(range(nd)); ax.set_yticklabels(doms)
            ax.set_title(f"{m} (M5 − M4), pts"); fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f"PACE+DINO − DOCO+DINO, {'ImageNet-C' if bn == 'imagenet_c' else 'LAION-C'} (mean of 3 seeds)")
        save(fig, f"F1_heatmap_{bn}")


def f2():
    fs = sorted(glob.glob(str(EXP / "predictions/imagenet_c__*__s1__*.npz")))
    if not fs:
        SKIPPED.append("F2: no predictions"); return
    dm, ek0, eu0, ek1, eu1 = [], [], [], [], []
    for f in fs:
        z = np.load(f); kn = z["y"] >= 0
        dm.append(z["margin_FK2"] - z["margin_F"])
        ek0.append(z["lse_F"][kn]); eu0.append(z["lse_F"][~kn]); ek1.append(z["lse_FK2"][kn]); eu1.append(z["lse_FK2"][~kn])
    dm = np.concatenate(dm)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    axs[0].hist(np.clip(dm, -5, 5), bins=100, color="0.3"); axs[0].axvline(0, color="r", lw=0.8)
    axs[0].set_xlabel("Δ margin (true − strongest other logit), K2 − F"); axs[0].set_ylabel("known samples"); axs[0].set_title("Classification margin")
    for ax, (k, u, t) in zip(axs[1:], ((ek0, eu0, "F (PO_LR)"), (ek1, eu1, "F+K2"))):
        k, u = np.concatenate(k), np.concatenate(u)
        b = np.linspace(min(k.min(), u.min()), max(k.max(), u.max()), 120)
        ax.hist(k, bins=b, alpha=0.6, label="known", density=True); ax.hist(u, bins=b, alpha=0.6, label="unknown", density=True)
        ax.set_xlabel("energy score lse(logits) (higher = known)"); ax.set_title(t); ax.legend()
    fig.suptitle("Before/after K2, ImageNet-C seed 1, all 6 streams × 15 domains (same samples, same prompt state)")
    save(fig, "F2_k2_before_after")


def f3():
    be = {r["system"]: r for r in rd(EXP / "08_efficiency/branch_efficiency.csv") if r["variant"] == "B0 native"}
    summ = rd(EXP / "01_main/main_summary.csv")
    sysmap = {"DOCO+P1": "M1", "F+K2": "M2", "DOCO+DINOv2": "M4", "F+K2+DINOv2": "M5", "TRIADE+DINOv2+K2": "M7"}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for bn, mk in (("imagenet_c", "o"), ("laion_c", "s")):
        for s, m in sysmap.items():
            if s not in be:
                continue
            r = next((x for x in summ if x["benchmark"] == bn and x["arm"] == m and x["ood"] == ("avg_confirmatory" if bn == "imagenet_c" else "avg")), None)
            if r is None:
                continue
            t = float(be[s]["s_per_domain"])
            for ax, k in zip(axs, ("H", "AUROC")):
                ax.errorbar(t, float(r[f"{k}_mean"]), yerr=float(r[f"{k}_sd"]), fmt=mk, capsize=2)
                ax.annotate(f"{m}", (t, float(r[f"{k}_mean"])), textcoords="offset points", xytext=(4, 2), fontsize=7)
    for ax, k in zip(axs, ("H", "AUROC")):
        ax.set_xlabel("wall time per domain, s (idle GPU, 9,984 images)"); ax.set_ylabel(f"{k} (%)"); ax.set_title(f"Runtime vs {k} (o IN-C, □ LAION-C)")
    save(fig, "F3_runtime_vs_H_AUROC")


def f4():
    per = rd(EXP / "01_main/main_results_per_domain.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, bn, nd in ((axs[0], "imagenet_c", 15), (axs[1], "laion_c", 6)):
        for m in ("M1", "M2", "M4", "M5"):
            v = np.array([[np.mean([float(r["H"]) for r in per if r["benchmark"] == bn and r["arm"] == m and int(r["domain_position"]) == i and int(r["seed"]) == sd])
                           for i in range(nd)] for sd in (1, 2, 3)])
            ax.errorbar(range(nd), v.mean(0), yerr=v.std(0, ddof=1), label=m, capsize=2, marker="o", ms=3)
        ax.set_xlabel("domain position in the stream"); ax.set_ylabel("H (%), mean of 6 OOD streams"); ax.legend(fontsize=7)
        ax.set_title("ImageNet-C" if bn == "imagenet_c" else "LAION-C")
    save(fig, "F4_domain_position")


def f8():
    brk = [r for r in rd(EXP / "07_dataset/ood_corruption_breakdown.csv") if r["comparison"] == "M5-M4"]
    groups = ["noise", "blur", "weather", "digital"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    A = np.array([[np.mean([float(r["dH"]) for r in brk if r["benchmark"] == "imagenet_c" and r["group"] == g and r["ood"] == s]) for s in ST] for g in groups])
    im = axs[0].imshow(A, cmap="RdBu", vmin=-np.abs(A).max(), vmax=np.abs(A).max()); fig.colorbar(im, ax=axs[0], fraction=0.046)
    axs[0].set_xticks(range(6)); axs[0].set_xticklabels(STN, rotation=45, ha="right"); axs[0].set_yticks(range(4)); axs[0].set_yticklabels(groups)
    axs[0].set_title("IN-C dH (M5 − M4) by corruption group")
    lb = sorted([r for r in brk if r["benchmark"] == "laion_c"], key=lambda r: float(r["dH"]))
    sel = lb[:3] + lb[-3:]
    axs[1].barh(range(6), [float(r["dH"]) for r in sel], color=["tab:red"] * 3 + ["tab:blue"] * 3)
    axs[1].set_yticks(range(6)); axs[1].set_yticklabels([f"{r['corruption']} / {r['ood']}" for r in sel]); axs[1].axvline(0, color="k", lw=0.6)
    axs[1].set_xlabel("dH (M5 − M4), pts"); axs[1].set_title("LAION-C 3 worst / 3 best cells (H6 rule)")
    save(fig, "F8_failure_analysis")


def f5_f7():
    sel = REPO / "research_integration/strong_method/LRF_SELECT.json"
    if not sel.is_file():
        SKIPPED.append("F5/F7: E3 dev not complete"); return
    s = json.loads(sel.read_text())
    g = s["grid"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for o, pre in (("reset", "RS"), ("persistent", "PS")):
        ks = [k for k in g if k.startswith(pre)]; ks.sort(key=lambda k: g[k]["s"])
        ax.plot([g[k]["s"] for k in ks], [g[k]["h"] for k in ks], marker="o", label=o)
    ax.set_xlabel("refine lr multiplier s"); ax.set_ylabel("H (%), Places365 dev, F alone"); ax.legend(); ax.set_title("E3 dev grid")
    save(fig, "F5_E3_dev_grid")
    runs = Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_SM/runs/main/places365"
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    for arm in [k for k in g if (runs / k).is_dir()]:
        rows = []
        for f in sorted((runs / arm).glob("*/e3_steps.csv")):
            rows += [r for r in csv.DictReader(open(f)) if r["step_in_batch"] == "0"]
        if not rows:
            continue
        x = np.arange(len(rows))
        for ax, k in zip(axs, ("grad_norm", "dprompt_norm", "cos_grad_prev")):
            v = np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
            ax.plot(x, np.convolve(np.nan_to_num(v), np.ones(50) / 50, "same"), lw=0.8, label=arm)
    for ax, k in zip(axs, ("grad norm", "Δ prompt norm", "cos(g_t, g_t−1)")):
        ax.set_xlabel("optimizer step (refine, 15 domains)"); ax.set_title(k + " (moving mean 50)")
    axs[0].legend(fontsize=6)
    save(fig, "F7_optimizer_trajectories")


def f6():
    S = rd(EXP / "05_unknown_ratio/e5a_summary.csv")
    if not S:
        SKIPPED.append("F6: unknown ratio (E5A, tier 2)"); return
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, m in zip(axs, ("ACC", "AUROC", "H")):
        for n in ("DOCO", "F", "F+K2 routed-known", "F+K2 all-target"):
            R = [r for r in S if r["system"] == n and not r.get("metric")]
            R = [r for r in R if r[m] not in ("", "nan")]
            x = [float(r["ratio"]) for r in R]; y = [float(r[m]) for r in R]
            if m in ("ACC", "H") and all(r.get(f"{m}_ci_lo") for r in R if float(r["ratio"]) > 0):
                lo = [float(r[f"{m}_ci_lo"]) if r.get(f"{m}_ci_lo") else v for r, v in zip(R, y)]
                hi = [float(r[f"{m}_ci_hi"]) if r.get(f"{m}_ci_hi") else v for r, v in zip(R, y)]
                ln = ax.errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], capsize=2, label=n)[0]
            else:
                ln = ax.plot(x, y, label=n)[0]
            # filled markers: native r <= 0.5; hollow: non-native r > 0.5 (amendment A7, known reduced)
            for xi, yi in zip(x, y):
                ax.plot([xi], [yi], marker="o", ms=4, color=ln.get_color(), mfc=ln.get_color() if xi <= 0.5 else "white")
        ax.set_xlabel("unknown ratio r"); ax.set_ylabel(f"{m} (%)")
        ax.set_xticks([0, 0.1, 0.25, 0.5] + ([0.75, 0.9] if any(float(r["ratio"]) > 0.5 for r in S) else []))
        if any(float(r["ratio"]) > 0.5 for r in S):
            ax.axvline(0.5, color="0.6", lw=0.6, ls=":")
        ax.set_title(m + (" (r 0: N/A)" if m != "ACC" else " (r 0: closed set)"))
    axs[0].legend(fontsize=7)
    fig.suptitle("E5A unknown ratio, ImageNet-C seed 1 (exploratory); CI95 = cluster bootstrap over 6 OOD streams"
                 + ("; hollow = non-native r > 0.5" if any(float(r["ratio"]) > 0.5 for r in S) else ""), fontsize=9)
    save(fig, "F6_unknown_ratio")


def main():
    for f in (f1, f2, f3, f4, f8, f5_f7, f6):
        f()
    print({"figures": sorted(p.name for p in FIG.glob("*.png")), "skipped": SKIPPED})


if __name__ == "__main__":
    main()

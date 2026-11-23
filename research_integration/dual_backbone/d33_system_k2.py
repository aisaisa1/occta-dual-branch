"""d33 (CPU, read-only, RTX 3060 runs only): K2 inside the DINOv2 late-fusion system. Fusion rules IDENTICAL to final_system.py
(FREEZE_DB1_SYSTEM: LOGP = mean of log-softmax for classification; ZRUN = RunningZ(energy ViT) + RunningZ(energy DINO)).
K2 (strong_method/diag/final_tables_k2.py: causal EMA(0.9) per-dim moment calibration of the ViT CLS to DOCO train_info,
carried across the domains of a stream) is applied to the ViT-B logits only; DINO logits are untouched (its linear4 head is
not invertible to a single CLS). One K2 state per ViT arm, stream and seed.
Arms: VRDD+DINO (reference, parity with FINAL_SYSTEM_TABLES.md) | VRDD+DINO+K2 | DOCO+DINO | DOCO+DINO+K2 (fair control:
K2 on DOCO's logits) | F+K2+DINO (one ViT branch: PO_LR+K2 for both classification and score, cost ~ DOCO+DINO).
Groups: ImageNet-C test (Textures, iNat, SUN, NINCO), ImageNet-C all 6, LAION-C all 6. Paired over (stream, domain) units,
seed-averaged: mean diff, wins, Wilcoxon p.
  PYTHONIOENCODING=utf-8 python -B -m research_integration.dual_backbone.d33_system_k2 > research_integration/FINAL_SYSTEM_K2.md
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone import final_system as FS
from research_integration.strong_method.diag import final_tables_k2 as FT

REPO = Path(__file__).resolve().parents[2]
ARMS = ["DOCO+DINO", "DOCO+DINO+K2", "F+K2+DINO", "VRDD+DINO", "VRDD+DINO+K2"]
COST = {"DOCO+DINO": "2,04×", "DOCO+DINO+K2": "2,04×", "F+K2+DINO": "≈2,04×", "VRDD+DINO": "3,19×", "VRDD+DINO+K2": "3,19×"}
GROUPS = [("ImageNet-C test (Textures, iNat, SUN, NINCO)", "imagenet_c", ["textures", "inaturalist", "sun", "ninco"]),
          ("ImageNet-C semua 6 aliran", "imagenet_c", FS.ST), ("LAION-C semua 6 aliran", "laion_c", FS.ST)]


def rows_for(p1, tag, si, sname, st):
    k0, k1, k2 = FT.K2(), FT.K2(), FT.K2()
    z = {a: (FS.RunningZ(), FS.RunningZ()) for a in ARMS}
    out = []
    for d in sorted(glob.glob(f"{p1}/{st}/domains/*")):
        k = Path(d).name
        fd = Path(FS.DINO) / sname / st / f"{k}.npz"
        if not fd.is_file():
            return None
        zd = np.load(fd); Ld, y = zd["logits"], zd["labels"]
        z0 = np.load(f"{d}/samples.npz") if si == 0 else np.load(f"{FS.R}/{tag}/{st}/A0/{k}/outputs.npz")
        L0 = z0["logits"]; assert np.array_equal(z0["labels"], y)
        o1 = np.load(f"{FS.R}/{tag}/{st}/PO_LR/{k}/outputs.npz"); o2 = np.load(f"{FS.R}/{tag}/{st}/PO_LR_ALL/{k}/outputs.npz")
        assert np.array_equal(o1["labels"], y) and np.array_equal(o2["labels"], y)
        L1, L2 = o1["logits"], o2["logits"]
        K0, K1, K2 = k0(L0), k1(L1), k2(L2)
        kn = y >= 0
        lpd, ed = FS.logsm(Ld), FS.lse(Ld)
        cls = {"DOCO+DINO": (FS.logsm(L0) + lpd) / 2, "DOCO+DINO+K2": (FS.logsm(K0) + lpd) / 2,
               "F+K2+DINO": (FS.logsm(K1) + lpd) / 2, "VRDD+DINO": (FS.logsm(L1) + lpd) / 2,
               "VRDD+DINO+K2": (FS.logsm(K1) + lpd) / 2}
        evit = {"DOCO+DINO": FS.lse(L0), "DOCO+DINO+K2": FS.lse(K0), "F+K2+DINO": FS.lse(K1), "VRDD+DINO": FS.lse(L2),
                "VRDD+DINO+K2": FS.lse(K2)}
        for a in ARMS:
            det = z[a][0](evit[a]) + z[a][1](ed)
            acc = float((cls[a].argmax(1)[kn] == y[kn]).mean()); au = float(roc_auc_score(kn, det))
            out.append({"set": sname, "stream": st, "seed": si + 1, "domain": k, "arm": a,
                        "acc": 100 * acc, "auroc": 100 * au, "h": 100 * FS.hm(acc, au)})
    return out


def main():
    rows, missing = [], []
    for sname, (p1, tags) in FS.SETS.items():
        for st in FS.ST:
            for si, tag in enumerate(tags):
                r = rows_for(p1, tag, si, sname, st)
                if r is None:
                    missing.append(f"{sname}/{st}/seed{si + 1}"); continue
                rows += r
                print(f"progress {sname}/{st}/seed{si + 1}", file=__import__("sys").stderr, flush=True)
    A = {}
    for r in rows:
        A.setdefault((r["set"], r["stream"], r["seed"], r["arm"]), []).append(r)
    P = print
    P("# Sistem DINOv2 dengan K2 (RTX 3060, seed 1–3; fusi identik dengan FINAL_SYSTEM_TABLES.md)\n")
    P("Dihasilkan oleh research_integration/dual_backbone/d33_system_k2.py. K2 hanya pada logit ViT-B; logit DINO tidak diubah. "
      "Rata-rata ± std antar-seed dari rata-rata per seed atas domain.\n")
    if missing:
        P(f"**Tidak lengkap:** {', '.join(missing)}\n")
    summ = {}
    for title, sname, sts in GROUPS:
        P(f"## {title}\n\n| Sistem | Biaya | ACC | AUROC | H |\n|---|---|---|---|---|")
        for a in ARMS:
            cells = []
            for m in ("acc", "auroc", "h"):
                v = np.array([np.mean([np.mean([x[m] for x in A[(sname, st, sd, a)]]) for st in sts]) for sd in (1, 2, 3)])
                cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"); summ[(title, a, m)] = float(v.mean())
            P(f"| {a} | {COST[a]} | " + " | ".join(cells) + " |")
        P("")
    P("## Uji berpasangan (unit aliran × domain, rata-rata seed)\n")
    P("| Kelompok | Perbandingan | metrik | selisih | menang | Wilcoxon p |\n|---|---|---|---|---|---|")
    for title, sname, sts in GROUPS:
        for a, b in (("VRDD+DINO+K2", "VRDD+DINO"), ("VRDD+DINO+K2", "DOCO+DINO+K2"), ("F+K2+DINO", "DOCO+DINO"),
                     ("VRDD+DINO+K2", "F+K2+DINO")):
            for m in ("h", "acc", "auroc"):
                d = []
                for st in sts:
                    nd = len(A[(sname, st, 1, a)])
                    for j in range(nd):
                        d.append(np.mean([A[(sname, st, sd, a)][j][m] - A[(sname, st, sd, b)][j][m] for sd in (1, 2, 3)]))
                d = np.array(d)
                pv = "identik" if np.allclose(d, 0) else f"{wilcoxon(d).pvalue:.1e}"   # fix 2026-11-23: ACC identical by construction
                P(f"| {title.split(' (')[0]} | {a} − {b} | {m.upper()} | {d.mean():+.2f} | {(d > 0).sum()}/{len(d)} | {pv} |")
    ref = {"ImageNet-C test (Textures, iNat, SUN, NINCO)": (70.98, 91.25, 79.64), "ImageNet-C semua 6 aliran": (71.02, 86.82, 77.78),
           "LAION-C semua 6 aliran": (27.20, 66.52, 35.05)}
    par = max(abs(round(summ[(t, "VRDD+DINO", m)], 2) - r) for t, rr in ref.items() for m, r in zip(("acc", "auroc", "h"), rr))
    P(f"\nParity VRDD+DINO vs FINAL_SYSTEM_TABLES.md (ACC/AUROC/H, 3 kelompok): max |diff| = {par:.3f}" + (" — PASS" if par <= 0.01 else " — FAIL"))
    (REPO / "research_integration/strong_method/logs/d33_system_k2.json").write_text(
        json.dumps({f"{t}|{a}|{m}": v for (t, a, m), v in summ.items()}, indent=1))


if __name__ == "__main__":
    main()

"""ICIP PACE tables, RTX 3060 only, seed 1 (DOCO paper protocol) + 3-seed mean/sd of PACE (CPU, stored logits).
Rows: DOCO (native A0, no P1), DOCO+P1, +F, +F+K2 (PACE w/o DINOv2), DINOv2-L, DOCO+P1+DINOv2, PACE (F+K2+DINOv2).
Metrics: per OOD mean ACC / energy AUROC over domains; Avg ACC / AUROC / H (H per domain, then mean).
  python -B -m research_integration.paper_tables.icip_tables_3060 > research_integration/paper_tables/ICIP_TABLES_3060.md
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK

R = "E:/DOCO_SM/runs"
DR = "E:/DOCO_DB_3060/dinov2_l14_lc"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
NM = {"places365": "Places", "textures": "Textures", "inaturalist": "iNat.", "sun": "SUN", "ssb_hard": "SSB-H.",
      "ninco": "NINCO"}
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
B = {"imagenet_c": dict(p1="E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1", a0="E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/A0",
                        tags={1: "main", 2: "seed2", 3: "seed3"}, keys=[f"{i:02d}_{c}" for i, c in enumerate(CORR)]),
     "laion_c": dict(p1="E:/DOCO_PREPROCESSING/LAION_P1/P1", a0=None, tags={1: "L_main", 2: "seed2_laion", 3: "seed3_laion"},
                     keys=["00_mosaic", "01_vertical_lines", "02_glitched", "03_luminance", "04_geometric_shapes",
                           "05_sticker"])}
ROWS = ["DOCO", "DOCO+P1", "DOCO+P1+F", "DOCO+P1+F+K2", "DINOv2-L", "DOCO+P1+DINOv2", "PACE"]


def stream(b, st, sd):
    """per-domain [acc, auc, h] per row for one stream and seed (continual K2 / RunningZ)."""
    k2 = FK.K2(); z = {r: (RunningZ(), RunningZ()) for r in ("DOCO+P1+DINOv2", "PACE")}
    out = {r: [] for r in ROWS}
    for k in b["keys"]:
        zp = np.load(f"{b['p1']}/{st}/domains/{k}/samples.npz") if sd == 1 else np.load(f"{R}/{b['tags'][sd]}/{st}/A0/{k}/outputs.npz")
        zf = np.load(f"{R}/{b['tags'][sd]}/{st}/PO_LR/{k}/outputs.npz")
        zd = np.load(f"{DR}/{'imagenet_c' if 'FULL' in b['p1'] else 'laion_c'}/{st}/{k}.npz")
        y = zf["labels"]; assert np.array_equal(zp["labels"], y) and np.array_equal(zd["labels"], y)
        L0, L1, Ld = zp["logits"], zf["logits"], zd["logits"]; K1 = k2(L1)
        L = {"DOCO+P1": L0, "DOCO+P1+F": L1, "DOCO+P1+F+K2": K1, "DINOv2-L": Ld}
        if b["a0"] and sd == 1:
            za = np.load(f"{b['a0']}/{st}/domains/{k}/samples.npz"); assert np.array_equal(za["labels"], y)
            L["DOCO"] = za["logits"]
        kn = y >= 0
        for r, l in L.items():
            a = float((l.argmax(1)[kn] == y[kn]).mean()); u = float(roc_auc_score(kn, lse(l)))
            out[r].append([100 * a, 100 * u, 100 * hm(a, u)])
        for r, base in (("DOCO+P1+DINOv2", L0), ("PACE", K1)):
            cls = (logsm(base) + logsm(Ld)) / 2
            a = float((cls.argmax(1)[kn] == y[kn]).mean())
            u = float(roc_auc_score(kn, z[r][0](lse(base)) + z[r][1](lse(Ld))))
            out[r].append([100 * a, 100 * u, 100 * hm(a, u)])
    return {r: np.array(v) for r, v in out.items() if v}


def main():
    P = print
    P("# ICIP PACE tables (RTX 3060 only). Seed 1 = DOCO paper protocol; energy AUROC; H per domain then mean.\n")
    for bn, b in B.items():
        S1 = {st: stream(b, st, 1) for st in ST}
        P(f"## {bn}, seed 1\n")
        P("| Method | " + " | ".join(f"{NM[s]} ACC | {NM[s]} AUC" for s in ST) + " | Avg ACC | Avg AUC | Avg H |")
        P("|---" * (2 * len(ST) + 4) + "|")
        for r in ROWS:
            if r not in S1[ST[0]]:
                P(f"| {r} | " + " | ".join(["--"] * (2 * len(ST) + 3)) + " |"); continue
            cells = [f"{S1[s][r][:, 0].mean():.2f} | {S1[s][r][:, 1].mean():.2f}" for s in ST]
            al = np.concatenate([S1[s][r] for s in ST]).mean(0)
            P(f"| {r} | " + " | ".join(cells) + f" | {al[0]:.2f} | {al[1]:.2f} | {al[2]:.2f} |")
        P("")
        ms = {}
        for sd in (1, 2, 3):
            S = S1 if sd == 1 else {st: stream(b, st, sd) for st in ST}
            for r in ROWS:
                if r in S[ST[0]]:
                    ms.setdefault(r, []).append(np.concatenate([S[s][r] for s in ST]).mean(0))
        P(f"### {bn}, seeds 1-3: mean ± sd over seeds (Avg ACC / AUC / H)\n")
        for r, v in ms.items():
            v = np.array(v)
            P(f"- {r} (n={len(v)}): " + " / ".join(f"{m:.2f} ± {s:.2f}" for m, s in zip(v.mean(0), v.std(0, ddof=1) if len(v) > 1 else [0, 0, 0])))
        P("")


if __name__ == "__main__":
    main()

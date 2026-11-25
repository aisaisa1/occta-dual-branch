"""Identification of class-conditional K2 (PILOT_CK2_ID.md). CPU only, RTX 3060 IN-C stored logits; labels used on purpose.
  <doco python> -B -m research_integration.strong_method.diag.pilot_ck2_id clean     # clean source logits (cache)
  <doco python> -B -m research_integration.strong_method.diag.pilot_ck2_id analyze   # Q1 + Q2 -> markdown on stdout, figure
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
P1 = Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1")
RUNS = Path("E:/DOCO_SM/runs")
DINO = Path("E:/DOCO_DB_3060/dinov2_l14_lc/imagenet_c")
VAL = Path("D:/datasets/DOCO/ImageNet/val")
CACHE = Path("E:/DOCO_SM/ck2/clean_logits.npz")
FIG = REPO / "research_integration/strong_method/logs/ck2_whisker.png"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
KEYS = [f"{i:02d}_{c}" for i, c in enumerate(CORR)]
TAGS = {1: "main", 2: "seed2", 3: "seed3"}
CKPT = REPO / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
               "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")


def img_key(p):
    p = str(p).replace("\\", "/").split("/")
    return f"{p[-2]}/{p[-1]}"


def paths(st, k):
    return np.load(P1 / st / "domains" / k / "samples.npz")["paths"]


# ------------------------------------------------------------------ clean source logits
def clean():
    import torch
    import timm
    from PIL import Image
    from safetensors.torch import load_file
    from torchvision import transforms as T
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, os.cpu_count() - 2))
    keys = set()
    for st in ST:
        for k in KEYS:
            for p in paths(st, k):
                if "ImageNet-C" in p:
                    keys.add(img_key(p))
    keys = sorted(keys)
    print("unique clean images:", len(keys), flush=True)
    m = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    m.load_state_dict(load_file(str(CKPT))); m.eval()
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    out = []
    for s in range(0, len(keys), 64):
        x = torch.stack([tf(Image.open(VAL / kk).convert("RGB")) for kk in keys[s:s + 64]])
        out.append(m(x).numpy().astype(np.float32))
        if s % 640 == 0:
            print(s, flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, keys=np.array(keys), logits=np.concatenate(out))
    print("wrote", CACHE)


# ------------------------------------------------------------------ analysis
def analyze():
    from scipy.stats import wilcoxon
    from sklearn.cluster import KMeans
    from sklearn.metrics import roc_auc_score
    from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
    from research_integration.strong_method.diag import final_tables_k2 as FK
    K2, W, B, PINV = FK.K2, FK.W, FK.B, FK.PINV
    feat = lambda L: (L.astype(np.float64) - B) @ PINV.T          # noqa: E731
    logit = lambda f: f @ W.T + B                                  # noqa: E731
    cz = np.load(CACHE)
    cidx = {k: i for i, k in enumerate(cz["keys"])}
    Fclean = feat(cz["logits"])
    print(f"clean source top-1 on these val images: (labels checked per stream below)\n")
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    grp = KMeans(16, n_init=20, random_state=0).fit_predict(Wn)
    rng = np.random.default_rng(0)
    NP = 200
    q1 = {k: {"obs": [], "null": [], "obs_raw": [], "obs_cls": []} for k in KEYS}
    fig_rows = {k: {"rel": [], "cos": [], "rel0": [], "cos0": []} for k in KEYS}
    ARMS = ["base", "O-global", "O-group16", "O-class"]
    res = {c: {a: {} for a in ARMS} for c in ("TK", "T")}   # [cfg][arm][(st,k)] -> list over seeds of (acc, auc, h)

    def eta2(d, y):
        mu = d.mean(0); tot = ((d - mu) ** 2).sum()
        cs, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
        S = np.zeros((len(cs), d.shape[1])); np.add.at(S, inv, d)
        M = S / cnt[:, None]
        return float((cnt[:, None] * (M - mu) ** 2).sum() / tot)

    def class_means(d, y):
        cs, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
        S = np.zeros((len(cs), d.shape[1])); np.add.at(S, inv, d)
        return cs, S / cnt[:, None], cnt

    def correct(fG, kn, y, d, mode):
        """f'' for all samples given residual d of knowns (rows aligned with kn)."""
        D = d.mean(0)
        if mode == "O-global":
            return fG - D
        c_hat = logit(fG).argmax(1)
        if mode == "O-class":
            cs, M, _ = class_means(d, y[kn])
            tab = np.tile(D, (1000, 1)); tab[cs] = M
            return fG - tab[c_hat]
        g_kn = grp[y[kn]]
        tab = np.tile(D, (16, 1))
        for g in np.unique(g_kn):
            tab[g] = d[g_kn == g].mean(0)
        return fG - tab[grp[c_hat]]

    for st in ST:
        for sd in (1, 2, 3):
            kL, kA = K2(), K2()
            zz = {a: (RunningZ(), RunningZ()) for a in ARMS}
            for k in KEYS:
                r = lambda arm: np.load(RUNS / TAGS[sd] / st / arm / k / "outputs.npz")  # noqa: E731
                zL, zA = r("PO_LR"), r("PO_LR_ALL")
                y = zL["labels"]; assert np.array_equal(zA["labels"], y)
                pth = paths(st, k); kn = y >= 0
                assert all("ImageNet-C" in p for p in pth[kn])
                ci = np.array([cidx[img_key(p)] for p in pth[kn]])
                Ld = np.load(DINO / st / f"{k}.npz")["logits"]
                GL, GA = kL(zL["logits"]), kA(zA["logits"])
                fGL, fGA = feat(GL), feat(GA)
                dA, dL = fGA[kn] - Fclean[ci], fGL[kn] - Fclean[ci]
                yk = y[kn]
                # Q1 on PO_LR_ALL after K2
                cs, inv, cnt = np.unique(yk, return_inverse=True, return_counts=True)
                keep = cnt[inv] >= 2
                q1[k]["obs"].append(eta2(dA[keep], yk[keep]))
                q1[k]["null"].append([eta2(dA[keep], rng.permutation(yk[keep])) for _ in range(NP)])
                q1[k]["obs_raw"].append(eta2((feat(zA["logits"])[kn] - Fclean[ci])[keep], yk[keep]))
                q1[k]["obs_cls"].append(eta2(dL[keep], yk[keep]))
                if sd == 1:
                    D = dA.mean(0); cs2, M, cnt2 = class_means(dA, yk); mk = cnt2 >= 2
                    M = M[mk]; nD = np.linalg.norm(D)
                    fig_rows[k]["rel"] += list(np.linalg.norm(M - D, axis=1) / nD)
                    fig_rows[k]["cos"] += list(M @ D / (np.linalg.norm(M, axis=1) * nD))
                    yp = rng.permutation(yk); cs3, M0, cnt3 = class_means(dA, yp); M0 = M0[cnt3 >= 2]
                    fig_rows[k]["rel0"] += list(np.linalg.norm(M0 - D, axis=1) / nD)
                    fig_rows[k]["cos0"] += list(M0 @ D / (np.linalg.norm(M0, axis=1) * nD))
                # Q2
                lpd, ed = logsm(Ld), lse(Ld)
                for a in ARMS:
                    if a == "base":
                        L2, A2 = GL, GA
                    else:
                        L2, A2 = logit(correct(fGL, kn, y, dL, a)), logit(correct(fGA, kn, y, dA, a))
                    for cfg in ("TK", "T"):
                        if cfg == "TK":
                            cls, sc = logsm(L2), lse(A2)
                        else:
                            cls = (logsm(L2) + lpd) / 2
                            sc = zz[a][0](lse(A2)) + zz[a][1](ed)
                        acc = float((cls.argmax(1)[kn] == y[kn]).mean())
                        auc = float(roc_auc_score(kn, sc))
                        res[cfg][a].setdefault((st, k), []).append((100 * acc, 100 * auc, 100 * hm(acc, auc)))
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)

    P = print
    P("# CK2 identification (PILOT_CK2_ID.md), RTX 3060 IN-C, seeds 1-3, ratio 0.50\n")
    P("## Q1. Between-class share of the residual (eta2) vs permuted-label null\n")
    P("| Corruption | eta2 PO_LR_ALL after K2 | null mean | null 95% | sig | eta2 raw (pre-K2) | eta2 PO_LR after K2 |")
    P("|---|---|---|---|---|---|---|")
    nsig = 0
    for k in KEYS:
        o = float(np.mean(q1[k]["obs"])); nl = np.array(q1[k]["null"]).mean(0)
        s = o > np.percentile(nl, 95); nsig += s
        P(f"| {k} | {o:.4f} | {nl.mean():.4f} | {np.percentile(nl, 95):.4f} | {'yes' if s else 'no'} | "
          f"{np.mean(q1[k]['obs_raw']):.4f} | {np.mean(q1[k]['obs_cls']):.4f} |")
    P(f"\nSignificant corruptions: {nsig} / 15 (criterion a: >= 10)\n")

    P("## Q2. Oracle ceiling (unit = stream x domain, seed mean, 90 units)\n")
    agg = {}
    for cfg in ("TK", "T"):
        P(f"### {cfg} ({'TRIADE+K2, no DINOv2' if cfg == 'TK' else 'TRIADE+DINOv2+K2'})\n")
        P("| Arm | ACC | AUROC | H |"); P("|---|---|---|---|")
        for a in ARMS:
            u = np.array([np.mean(v, 0) for _, v in sorted(res[cfg][a].items())]); agg[(cfg, a)] = u
            P(f"| {a} | {u[:, 0].mean():.2f} | {u[:, 1].mean():.2f} | {u[:, 2].mean():.2f} |")
        P("")
        P("| Contrast | dACC | dAUROC | dH | wins | Wilcoxon p |"); P("|---|---|---|---|---|---|")
        for x, z in (("O-global", "base"), ("O-group16", "O-global"), ("O-class", "O-global"), ("O-class", "base")):
            dd = agg[(cfg, x)] - agg[(cfg, z)]
            p = wilcoxon(dd[:, 2])[1] if np.any(dd[:, 2] != 0) else 1.0
            P(f"| {x} - {z} | {dd[:, 0].mean():+.2f} | {dd[:, 1].mean():+.2f} | {dd[:, 2].mean():+.2f} | "
              f"{int((dd[:, 2] > 0).sum())}/90 | {p:.1e} |")
        P("")
    dc = agg[("T", "O-class")][:, 2] - agg[("T", "O-global")][:, 2]
    dg = agg[("T", "O-group16")][:, 2] - agg[("T", "O-global")][:, 2]
    b_ok = (dc.mean() >= 0.5 and (dc > 0).sum() >= 60) or (dg.mean() >= 0.5 and (dg > 0).sum() >= 60)
    a_ok = nsig >= 10
    P(f"## Verdict\n(a) {nsig}/15 -> {'pass' if a_ok else 'fail'}; (b) O-class - O-global {dc.mean():+.2f} ({(dc > 0).sum()}/90), "
      f"O-group16 - O-global {dg.mean():+.2f} ({(dg > 0).sum()}/90) -> {'pass' if b_ok else 'fail'}\n")
    P(f"**{'GO' if a_ok and b_ok else 'NO-GO'}**")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    pos = np.arange(15)
    for j, (m, m0, lab) in enumerate((("rel", "rel0", "||mean_c(d) - mean(d)|| / ||mean(d)||"),
                                      ("cos", "cos0", "cos(mean_c(d), mean(d))"))):
        a = ax[j]
        b1 = a.boxplot([fig_rows[k][m] for k in KEYS], positions=pos - 0.18, widths=0.32, showfliers=False,
                       patch_artist=True)
        b2 = a.boxplot([fig_rows[k][m0] for k in KEYS], positions=pos + 0.18, widths=0.32, showfliers=False,
                       patch_artist=True)
        for p in b1["boxes"]:
            p.set_facecolor("#4C78A8")
        for p in b2["boxes"]:
            p.set_facecolor("#BBBBBB")
        a.set_ylabel(lab); a.grid(axis="y", alpha=.3)
        a.legend([b1["boxes"][0], b2["boxes"][0]], ["per class (true labels)", "permuted-label null"], loc="best")
    ax[1].set_xticks(pos); ax[1].set_xticklabels([c.replace("_", "\n") for c in CORR], fontsize=8)
    fig.suptitle("Residual feature shift after global K2, per class (PO_LR_ALL, seed 1, classes pooled over 6 streams)")
    fig.tight_layout(); FIG.parent.mkdir(parents=True, exist_ok=True); fig.savefig(FIG, dpi=130)
    print(f"\nFigure: {FIG.relative_to(REPO)}", file=sys.stderr)


if __name__ == "__main__":
    {"clean": clean, "analyze": analyze}[sys.argv[1]]()

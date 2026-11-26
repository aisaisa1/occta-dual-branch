"""AGR identification (PILOT_AGR_ID.md, frozen): agreement-gated ViT/DINOv2 class arbitration for TRIADE.
CPU only, RTX 3060 stored logits, IN-C dev, seeds 1-3. Labels used on purpose (strata + oracle ceiling).
  python -B -m research_integration.strong_method.diag.pilot_agr_id > research_integration/strong_method/logs/pilot_agr_id.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK

REPO = Path(__file__).resolve().parents[3]
RUNS = Path("E:/DOCO_SM/runs")
DINO = Path("E:/DOCO_DB_3060/dinov2_l14_lc/imagenet_c")
OUTJ = REPO / "research_integration/strong_method/logs/pilot_agr_id.json"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
KEYS = [f"{i:02d}_{c}" for i, c in enumerate(CORR)]
TAGS = {1: "main", 2: "seed2", 3: "seed3"}
WS = [0.0, 0.25, 0.5, 0.75, 1.0]
PAIRS = [(a, d) for a in WS for d in WS]


def run():
    acc = {p: {} for p in PAIRS}          # pair -> (st,k) -> [acc over seeds]
    auc = {}                              # (st,k) -> [auc over seeds]
    S = {s: {g: np.zeros(6) for g in ("agree", "disagree")} for s in (0, 1, 2, 3)}  # n, V, A, D, fused, union
    unk = {s: [0, 0] for s in (0, 1, 2, 3)}   # unknown n, unknown agree
    dis_auc = []
    for st in ST:
        for sd in (1, 2, 3):
            kV, kA = FK.K2(), FK.K2()
            zA, zD = RunningZ(), RunningZ()
            for k in KEYS:
                zl = np.load(RUNS / TAGS[sd] / st / "PO_LR" / k / "outputs.npz")
                za = np.load(RUNS / TAGS[sd] / st / "PO_LR_ALL" / k / "outputs.npz")
                dz = np.load(DINO / st / f"{k}.npz")
                y = zl["labels"]
                assert np.array_equal(za["labels"], y) and np.array_equal(dz["labels"], y), (st, sd, k)
                V, A, Ld = kV(zl["logits"]), kA(za["logits"]), dz["logits"]
                lv, ld = logsm(V), logsm(Ld)
                pv, pa, pd = lv.argmax(1), A.argmax(1), ld.argmax(1)
                g = pv == pa
                kn = y >= 0
                sc = zA(lse(A)) + zD(lse(Ld))
                au = float(roc_auc_score(kn, sc))
                auc.setdefault((st, k), []).append(au)
                dis_auc.append(float(roc_auc_score(~kn, (~g).astype(float))))
                yk = y[kn]; gk = g[kn]
                fused = ((lv + ld) / 2).argmax(1)
                for s in (0, sd):
                    for name, m in (("agree", gk), ("disagree", ~gk)):
                        cv, ca, cd = pv[kn][m] == yk[m], pa[kn][m] == yk[m], pd[kn][m] == yk[m]
                        S[s][name] += [m.sum(), cv.sum(), ca.sum(), cd.sum(), (fused[kn][m] == yk[m]).sum(), (cv | cd).sum()]
                    unk[s][0] += int((~kn).sum()); unk[s][1] += int(g[~kn].sum())
                for (wa, wd) in PAIRS:
                    w = np.where(g, wa, wd)[:, None]
                    pr = (w * lv + (1 - w) * ld).argmax(1)
                    acc[(wa, wd)].setdefault((st, k), []).append(float((pr[kn] == yk).mean()))
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    return acc, auc, S, unk, dis_auc


def report(acc, auc, S, unk, dis_auc):
    P = print; J = {}
    keys = sorted(auc)
    AU = np.array([np.mean(auc[u]) for u in keys])
    Hs = {}
    for p in PAIRS:
        a = np.array([np.mean(acc[p][u]) for u in keys])
        # H per domain then seed mean (as tables): recompute per seed
        h = np.array([np.mean([hm(x, y) for x, y in zip(acc[p][u], auc[u])]) for u in keys])
        Hs[p] = (100 * a, 100 * h)
    P("# AGR identification (PILOT_AGR_ID.md), RTX 3060 IN-C, seeds 1-3, ratio 0.50\n")
    P(f"Score (unchanged in every arm) AUROC mean {100 * AU.mean():.2f}. Unit = (stream, domain), seed mean, 90 units.\n")
    P("## Q1. Strata (knowns)\n")
    P("| Seed | stratum | share | ACC V (PO_LR) | ACC A (PO_LR_ALL) | ACC D (DINOv2) | ACC TRIADE fused | union V or D |")
    P("|---|---|---|---|---|---|---|---|")
    for s in (0, 1, 2, 3):
        n = S[s]["agree"][0] + S[s]["disagree"][0]
        for g in ("agree", "disagree"):
            v = S[s][g]
            P(f"| {'all' if s == 0 else s} | {g} | {100 * v[0] / n:.1f}% | {100 * v[1] / v[0]:.2f} | {100 * v[2] / v[0]:.2f} | "
              f"{100 * v[3] / v[0]:.2f} | {100 * v[4] / v[0]:.2f} | {100 * v[5] / v[0]:.2f} |")
            if s == 0:
                J[f"Q1/{g}"] = (100 * v / np.r_[n, [v[0]] * 5]).tolist()
    ua = unk[0][1] / unk[0][0]
    P(f"\nUnknowns: branch agreement {100 * ua:.1f}% (knowns {100 * S[0]['agree'][0] / (S[0]['agree'][0] + S[0]['disagree'][0]):.1f}%); "
      f"AUROC of disagreement as unknown indicator {100 * np.mean(dis_auc):.2f} (descriptive).\n")
    ag, di = S[0]["agree"], S[0]["disagree"]
    n = ag[0] + di[0]
    a_ok = (di[0] / n >= 0.10) and (di[3] > di[1]) and (ag[1] > ag[3])
    P(f"Criterion (a): disagree share {100 * di[0] / n:.1f}% (>= 10), disagree ACC D - V {100 * (di[3] - di[1]) / di[0]:+.2f}, "
      f"agree ACC V - D {100 * (ag[1] - ag[3]) / ag[0]:+.2f} -> {'pass' if a_ok else 'fail'}\n")

    P("## Q2. Two-weight oracle ceiling (rows w_agree, cols w_disagree; mean H over 90 units)\n")
    P("| w_agree \\ w_dis | " + " | ".join(f"{w}" for w in WS) + " |"); P("|---" * (len(WS) + 1) + "|")
    for wa in WS:
        P(f"| {wa} | " + " | ".join(f"{Hs[(wa, wd)][1].mean():.2f}" for wd in WS) + " |")
    base = (0.5, 0.5)
    blind = max(WS, key=lambda w: Hs[(w, w)][1].mean()); blind = (blind, blind)
    agr = max(PAIRS, key=lambda p: Hs[p][1].mean())
    P(f"\nbase {base}: ACC {Hs[base][0].mean():.2f}, H {Hs[base][1].mean():.2f}; BLIND* {blind}: ACC "
      f"{Hs[blind][0].mean():.2f}, H {Hs[blind][1].mean():.2f}; AGR* {agr}: ACC {Hs[agr][0].mean():.2f}, H {Hs[agr][1].mean():.2f}\n")
    P("| Contrast | dACC | dH | wins | Wilcoxon p |"); P("|---|---|---|---|---|")
    res = {}
    for nm, x, z in (("AGR* - BLIND*", agr, blind), ("AGR* - base", agr, base), ("BLIND* - base", blind, base)):
        d = Hs[x][1] - Hs[z][1]; da = Hs[x][0] - Hs[z][0]
        p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
        res[nm] = (float(d.mean()), int((d > 0).sum()))
        P(f"| {nm} | {da.mean():+.2f} | {d.mean():+.2f} | {int((d > 0).sum())}/90 | {p:.1e} |")
    P("\n### AGR* per stream (H, vs base)\n"); P("| Stream | base H | AGR* H | dH |"); P("|---|---|---|---|")
    for st in ST:
        ix = [i for i, u in enumerate(keys) if u[0] == st]
        b, a = Hs[base][1][ix].mean(), Hs[agr][1][ix].mean()
        P(f"| {st} | {b:.2f} | {a:.2f} | {a - b:+.2f} |")
    b1, b2 = res["AGR* - BLIND*"], res["AGR* - base"]
    b_ok = b1[0] >= 0.30 and b1[1] >= 60 and b2[0] >= 0.50 and b2[1] >= 60
    v = "GO" if (a_ok and b_ok) else "NO-GO"
    P(f"\n## Verdict\n(a) {'pass' if a_ok else 'fail'}; (b) AGR*-BLIND* {b1[0]:+.2f} ({b1[1]}/90), AGR*-base {b2[0]:+.2f} "
      f"({b2[1]}/90) -> {'pass' if b_ok else 'fail'}\n\n**{v}**")
    J.update({"grid_H": {f"{p[0]},{p[1]}": float(Hs[p][1].mean()) for p in PAIRS}, "blind": blind, "agr": agr,
              "contrasts": res, "verdict": v, "unknown_agree": ua, "dis_auroc": float(np.mean(dis_auc))})
    with open(OUTJ, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(J, indent=1))


if __name__ == "__main__":
    report(*run())

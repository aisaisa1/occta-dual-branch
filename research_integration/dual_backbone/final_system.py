"""System-level tables per FREEZE_DB1_SYSTEM.md (CPU, read-only, RTX 3060 runs only).
Arms: DOCO+P1, VRDD (VRDD-2x), DOCO+DINO (LOGP+ZRUN), VRDD+DINO (LOGP+ZRUN), DINO alone.
Outputs: research_integration/FINAL_SYSTEM_TABLES.md (summary, per-stream, statistics, compute) and FINAL_SYSTEM_PER_DOMAIN.csv.
  python -B -m research_integration.dual_backbone.final_system
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
R = "E:/DOCO_SM/runs"
import os
DINO = os.environ.get("DINO3060_OUT", "E:/DOCO_DB_3060/dinov2_l14_lc")
SETS = {"imagenet_c": ("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1", ["main", "seed2", "seed3"]),
        "laion_c": ("E:/DOCO_PREPROCESSING/LAION_P1/P1", ["L_main", "seed2_laion", "seed3_laion"])}
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
DEV = {"places365", "ssb_hard"}
ARMS = ["DOCO+P1", "VRDD", "DOCO+DINO", "VRDD+DINO", "DINO",
        # decomposition (reported, never used for selection; FREEZE amendment S1): DINO only in detection / only in classification
        "DOCO+DINO det-only", "DOCO+DINO cls-only", "VRDD+DINO det-only", "VRDD+DINO cls-only"]
MAIN_ARMS = ARMS[:5]
CAT = ["V+D+", "V+D-", "V-D+", "V-D-"]   # 2x2 on knowns: VRDD (V) and DOCO (D) correct (+) / wrong (-), ViT-B only
MET = ["acc", "auroc", "h", "fa_u", "fr_s"]
B, MOM = 64, 0.99


def logsm(l):
    l = l.astype(np.float64); l = l - l.max(1, keepdims=True); return l - np.log(np.exp(l).sum(1, keepdims=True))


def lse(l):
    l = l.astype(np.float64); m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))


class RunningZ:   # identical to db1_e1_fusion.RunningZ (frozen)
    def __init__(self):
        self.m = self.v = None

    def __call__(self, s):
        out = np.empty_like(s)
        for i in range(0, len(s), B):
            x = s[i:i + B]
            if self.m is None:
                self.m, self.v = float(x.mean()), float(x.var()) + 1e-8
            out[i:i + B] = (x - self.m) / np.sqrt(self.v)
            self.m = MOM * self.m + (1 - MOM) * float(x.mean())
            self.v = MOM * self.v + (1 - MOM) * float(x.var())
        return out


def hm(a, u):
    return 2 * a * u / (a + u) if a + u > 0 else 0.0


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}


def stream_rows(p1, tag, si, sname, st):
    """One seed, one stream: per-domain metrics for every arm (RunningZ continual over the stream)."""
    zs = {"DOCO+DINO": (RunningZ(), RunningZ()), "VRDD+DINO": (RunningZ(), RunningZ())}
    rows, comp, x22 = [], [], []
    for d in sorted(glob.glob(f"{p1}/{st}/domains/*")):
        k = Path(d).name
        fd = Path(DINO) / sname / st / f"{k}.npz"
        if not fd.is_file():
            return None, None, None
        zd = np.load(fd); Ld, y = zd["logits"], zd["labels"]
        if si == 0:
            z0 = np.load(f"{d}/samples.npz"); L0, u0 = z0["logits"], z0["native_routing_mask"].astype(bool)
        else:
            z0 = np.load(f"{R}/{tag}/{st}/A0/{k}/outputs.npz"); L0, u0 = z0["logits"], z0["used"].astype(bool)
        assert np.array_equal(z0["labels"], y), (st, k, tag)
        o1 = np.load(f"{R}/{tag}/{st}/PO_LR/{k}/outputs.npz"); o2 = np.load(f"{R}/{tag}/{st}/PO_LR_ALL/{k}/outputs.npz")
        assert np.array_equal(o1["labels"], y) and np.array_equal(o2["labels"], y)
        L1, L2, u1 = o1["logits"], o2["logits"], o1["used"].astype(bool)
        kn = y >= 0
        lpd = logsm(Ld); ed = lse(Ld)
        cls = {"DOCO+P1": logsm(L0), "VRDD": logsm(L1), "DINO": lpd}
        cls["DOCO+DINO"] = (cls["DOCO+P1"] + lpd) / 2
        cls["VRDD+DINO"] = (cls["VRDD"] + lpd) / 2
        e0, e2 = lse(L0), lse(L2)
        det = {"DOCO+P1": e0, "VRDD": e2, "DINO": ed,
               "DOCO+DINO": zs["DOCO+DINO"][0](e0) + zs["DOCO+DINO"][1](ed),
               "VRDD+DINO": zs["VRDD+DINO"][0](e2) + zs["VRDD+DINO"][1](ed)}
        for b in ("DOCO", "VRDD"):
            base = "DOCO+P1" if b == "DOCO" else "VRDD"
            cls[f"{b}+DINO det-only"], det[f"{b}+DINO det-only"] = cls[base], det[f"{b}+DINO"]
            cls[f"{b}+DINO cls-only"], det[f"{b}+DINO cls-only"] = cls[f"{b}+DINO"], det[base]
        route = {"DOCO+P1": u0, "DOCO+DINO": u0, "VRDD": u1, "VRDD+DINO": u1, "DINO": None,
                 "DOCO+DINO det-only": u0, "DOCO+DINO cls-only": u0, "VRDD+DINO det-only": u1, "VRDD+DINO cls-only": u1}
        # 2x2 analysis (knowns): which of VRDD's / DOCO's exclusive corrections DINO alone already gets right, and how the
        # fused systems end up on each cell
        cv, cd = cls["VRDD"].argmax(1)[kn] == y[kn], cls["DOCO+P1"].argmax(1)[kn] == y[kn]
        cdi = cls["DINO"].argmax(1)[kn] == y[kn]
        cvf, cdf = cls["VRDD+DINO"].argmax(1)[kn] == y[kn], cls["DOCO+DINO"].argmax(1)[kn] == y[kn]
        for cname, msk in zip(CAT, [cv & cd, cv & ~cd, ~cv & cd, ~cv & ~cd]):
            x22.append({"set": sname, "stream": st, "seed": si + 1, "domain": k, "cell": cname, "n": int(msk.sum()),
                        "dino_right": int((msk & cdi).sum()), "vrdd_dino_right": int((msk & cvf).sum()),
                        "doco_dino_right": int((msk & cdf).sum())})
        for arm in ARMS:
            a = float((cls[arm].argmax(1)[kn] == y[kn]).mean()); u = float(roc_auc_score(kn, det[arm]))
            r = route[arm]
            rows.append({"set": sname, "stream": st, "split": "dev" if (sname == "imagenet_c" and st in DEV) else "test",
                         "seed": si + 1, "domain": k, "arm": arm, "acc": 100 * a, "auroc": 100 * u, "h": 100 * hm(a, u),
                         "fa_u": np.nan if r is None else 100 * float(r[~kn].mean()),
                         "fr_s": np.nan if r is None else 100 * float((~r[kn]).mean())})
        if si > 0:   # compute, harness seeds only (RTX 3060)
            m0, m1, m2 = (jload(f"{R}/{tag}/{st}/{a}/{k}/metrics.json") for a in ("A0", "PO_LR", "PO_LR_ALL"))
            md = jload(fd.with_suffix(".json"))
            comp.append({"doco_s": m0.get("runtime_s"), "polr_s": m1.get("runtime_s"), "polrall_s": m2.get("runtime_s"),
                         "dino_s": md.get("runtime_s"), "doco_gib": m0.get("peak_reserved_gib"),
                         "polr_gib": m1.get("peak_reserved_gib"), "polrall_gib": m2.get("peak_reserved_gib"),
                         "dino_gib": md.get("peak_reserved_gib")})
    return rows, comp, x22


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out


def main():
    allrows, comp, missing, X22 = [], [], [], []
    for sname, (p1, tags) in SETS.items():
        for st in ST:
            for si, tag in enumerate(tags):
                rows, c, x = stream_rows(p1, tag, si, sname, st)
                if rows is None:
                    missing.append(f"{sname}/{st}/seed{si + 1}"); continue
                allrows += rows; comp += c; X22 += x
    out = REPO / "research_integration"
    with open(out / "FINAL_SYSTEM_PER_DOMAIN.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    L = []
    p = L.append
    p("# VRDD + DINO vs DOCO: system-level tables (RTX 3060, seeds 1-3; FREEZE_DB1_SYSTEM.md)\n")
    p("Generated by research_integration/dual_backbone/final_system.py. Mean ± std over seeds (ddof 1) of the per-seed mean over "
      "domains. AUROC: energy (DOCO+P1, VRDD = PO_LR_ALL energy, DINO) or ZRUN (fused). FA_U / FR_S: routing of the adapting "
      "arm (fusion does not change routing). Per-domain values: FINAL_SYSTEM_PER_DOMAIN.csv.\n")
    if missing:
        p(f"**Incomplete (DINO logits missing):** {', '.join(missing)}\n")
    A = {}
    for r in allrows:
        A.setdefault((r["set"], r["stream"], r["seed"], r["arm"]), []).append(r)

    def seedmeans(sname, streams, arm, m):
        sm = []
        for sd in (1, 2, 3):
            v = [np.mean([x[m] for x in A[(sname, st, sd, arm)]]) for st in streams if (sname, st, sd, arm) in A]
            if len(v) == len(streams):
                sm.append(np.mean(v))
        return np.array(sm)

    groups = [("ImageNet-C test (Textures, iNaturalist, SUN, NINCO)", "imagenet_c", ["textures", "inaturalist", "sun", "ninco"]),
              ("ImageNet-C dev (Places365, SSB-Hard; used for selection)", "imagenet_c", ["places365", "ssb_hard"]),
              ("ImageNet-C all 6", "imagenet_c", ST), ("LAION-C all 6 (test)", "laion_c", ST)]
    p("## Summary\n")
    for title, sname, sts in groups:
        p(f"### {title}\n")
        p("| Arm | backbones | ACC | AUROC | H | FA_U | FR_S |")
        p("|---|---|---|---|---|---|---|")
        for arm in ARMS:
            cells = []
            for m in MET:
                v = seedmeans(sname, sts, arm, m)
                cells.append("–" if len(v) == 0 or np.isnan(v).all() else f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}")
            bb = "ViT-B + DINOv2-L" if "+DINO" in arm else ("DINOv2-L" if arm == "DINO" else "ViT-B")
            p(f"| {arm} | {bb} | " + " | ".join(cells) + " |")
        p("")
    p("## Per stream (mean over seeds)\n")
    for sname in SETS:
        p(f"### {sname}\n")
        p("| Stream | split | " + " | ".join(f"{a} ACC / H" for a in MAIN_ARMS) + " |")
        p("|---|---|" + "---|" * len(MAIN_ARMS))
        for st in ST:
            if not all((sname, st, sd, "DOCO+P1") in A for sd in (1, 2, 3)):
                continue
            cells = []
            for arm in MAIN_ARMS:
                acc = np.mean([np.mean([x["acc"] for x in A[(sname, st, sd, arm)]]) for sd in (1, 2, 3)])
                h = np.mean([np.mean([x["h"] for x in A[(sname, st, sd, arm)]]) for sd in (1, 2, 3)])
                cells.append(f"{acc:.2f} / {h:.2f}")
            sp = "dev" if (sname == "imagenet_c" and st in DEV) else "test"
            p(f"| {st} | {sp} | " + " | ".join(cells) + " |")
        p("")
    p("## Statistics (test units only: ImageNet-C test streams and LAION-C; seed-averaged per (stream, domain))\n")
    comps = [("VRDD+DINO", "DOCO+P1", "primary, system"), ("VRDD+DINO", "DOCO+DINO", "VRDD's contribution inside the system"),
             ("VRDD", "DOCO+P1", "method level, one backbone"), ("DOCO+DINO", "DOCO+P1", "effect of adding DINO to DOCO")]
    rng = np.random.default_rng(0)
    for title, sname, sts in [groups[0], groups[3]]:
        p(f"### {title}\n")
        p("| Comparison | metric | mean diff | 95% bootstrap CI | paired t p | Holm p | Wilcoxon p | sign p | wins | streams + | seed-level t p (n=3) |")
        p("|---|---|---|---|---|---|---|---|---|---|---|")
        for m in ("acc", "h", "auroc"):
            res = []
            for a1, a0, why in comps:
                d, sp = [], 0
                for st in sts:
                    if not all((sname, st, sd, a1) in A for sd in (1, 2, 3)):
                        continue
                    v1 = np.mean([[x[m] for x in A[(sname, st, sd, a1)]] for sd in (1, 2, 3)], 0)
                    v0 = np.mean([[x[m] for x in A[(sname, st, sd, a0)]] for sd in (1, 2, 3)], 0)
                    d += list(v1 - v0); sp += int(np.mean(v1 - v0) > 0)
                if not d:
                    continue
                d = np.array(d)
                bs = rng.choice(d, (10000, len(d))).mean(1)
                s1, s0 = seedmeans(sname, sts, a1, m), seedmeans(sname, sts, a0, m)
                res.append([f"{a1} − {a0} ({why})", m.upper(), d.mean(), np.percentile(bs, [2.5, 97.5]), ttest_rel(d + 0, np.zeros_like(d)).pvalue,
                            wilcoxon(d).pvalue, binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue,
                            f"{int((d > 0).sum())}/{len(d)}", f"{sp}/{len(sts)}",
                            ttest_rel(s1, s0).pvalue if len(s1) == 3 and len(s0) == 3 else np.nan])
            hp = holm(np.array([r[4] for r in res]))
            for r, hpv in zip(res, hp):
                p(f"| {r[0]} | {r[1]} | {r[2]:+.2f} | [{r[3][0]:+.2f}, {r[3][1]:+.2f}] | {r[4]:.1e} | {hpv:.1e} | {r[5]:.1e} | {r[6]:.1e} | {r[7]} | {r[8]} | {r[9]:.2g} |")
        p("")
    p("## 2x2 analysis (knowns, test units, counts summed over domains and seeds)\n")
    p("V = VRDD (ViT-B) correct, D = DOCO+P1 correct. Per cell: share of known samples, share that DINO alone gets right, and "
      "share right after fusion (VRDD+DINO / DOCO+DINO). If DINO already gets most V+D- samples right, VRDD's exclusive "
      "corrections are absorbed by the fusion (overlap hypothesis).\n")
    for title, sname, sts in [groups[0], groups[3]]:
        sub = [x for x in X22 if x["set"] == sname and x["stream"] in sts]
        if not sub:
            continue
        tot = sum(x["n"] for x in sub)
        p(f"### {title}\n")
        p("| Cell | share of knowns | DINO alone right | VRDD+DINO right | DOCO+DINO right |")
        p("|---|---|---|---|---|")
        for cname in CAT:
            c = [x for x in sub if x["cell"] == cname]
            n = sum(x["n"] for x in c)
            f = lambda key: 100 * sum(x[key] for x in c) / n if n else float("nan")  # noqa: E731
            p(f"| {cname} | {100 * n / tot:.2f}% | {f('dino_right'):.1f}% | {f('vrdd_dino_right'):.1f}% | {f('doco_dino_right'):.1f}% |")
        nvd = sum(x["n"] for x in sub if x["cell"] == "V+D-")
        ndv = sum(x["n"] for x in sub if x["cell"] == "V-D+")
        p(f"\nNet exclusive advantage of VRDD over DOCO (ViT-B only): {100 * (nvd - ndv) / tot:+.2f} pp of knowns.\n")
    with open(out / "FINAL_SYSTEM_2X2.csv", "w", newline="", encoding="utf-8") as f2:
        w2 = csv.DictWriter(f2, fieldnames=list(X22[0])); w2.writeheader(); w2.writerows(X22)
    p("## Compute (RTX 3060 only; harness seeds 2-3; mean per domain)\n")
    if comp:
        c = {k: np.nanmean([x[k] if x[k] is not None else np.nan for x in comp]) for k in comp[0]}
        cg = {k: np.nanmax([x[k] if x[k] is not None else np.nan for x in comp]) for k in comp[0] if k.endswith("gib")}
        rows = [("DOCO+P1", c["doco_s"], cg["doco_gib"], cg["doco_gib"]),
                ("VRDD (PO_LR + PO_LR_ALL)", c["polr_s"] + c["polrall_s"], max(cg["polr_gib"], cg["polrall_gib"]), cg["polr_gib"] + cg["polrall_gib"]),
                ("DINO alone", c["dino_s"], cg["dino_gib"], cg["dino_gib"]),
                ("DOCO+DINO", c["doco_s"] + c["dino_s"], max(cg["doco_gib"], cg["dino_gib"]), cg["doco_gib"] + cg["dino_gib"]),
                ("VRDD+DINO", c["polr_s"] + c["polrall_s"] + c["dino_s"], max(cg["polr_gib"], cg["polrall_gib"], cg["dino_gib"]),
                 cg["polr_gib"] + cg["polrall_gib"] + cg["dino_gib"])]
        p("| System | runtime s / domain | × DOCO | peak GPU GiB (sequential) | peak GPU GiB (concurrent) |")
        p("|---|---|---|---|---|")
        for n, s, g1, g2 in rows:
            p(f"| {n} | {s:.0f} | {s / c['doco_s']:.2f} | {g1:.2f} | {g2:.2f} |")
        p("\nParameters: ViT-B/16 86.6 M (+ 8 prompts); DINOv2-L/14 + linear head 309.5 M (frozen).")
    (out / "FINAL_SYSTEM_TABLES.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("missing:", missing, file=sys.stderr)


if __name__ == "__main__":
    main()

"""DCP offline analysis and smoke gates (AUDIT_DCP.md section 7; labels only here, never during the stream). CPU.

s1         : PO_LR_DCPF (read-out frozen) domain 0 vs PO_LR domain 0: logits / pred / used bitwise; DINO parity gates from
             run_state.json (<= 0.05); runtime and peak VRAM. PASS only if all hold.
s2-choose  : lr_U for S2 = the one of PO_LR_DCP4 / PO_LR_DCP3 with the higher mean dACC vs PO_LR over domains 0-1
             (tie -> 1e-4). Prints the arm suffix (4 or 3).
s2-report  : (only after s2 GO; information, no gate) ACC; detection AUROC / H with the unchanged detector (PO_LR_ALL energy)
             and with the D1 fused detector (ZRUN of PO_LR_ALL energy + DINO energy, causal over domains 0-1) for the LOGP
             fusion with the cached DINO logits; rescue / harm vs PO_LR on identical knowns; paired vs shuffled; gradient,
             offset and gate summaries from batches.csv; runtime and peak VRAM.
full       : full-dev H_DCP gates (DESIGN_INTERACTIVE_DB.md; fixed before any full-dev run), dev = Places365 + SSB-Hard,
             15 domains, chosen lr suffix from S2. Detector for VRDD-based arms: D1 = ZRUN(PO_LR_ALL energy, DINO energy);
             for DOCO-based arms: ZRUN(DOCO P1 energy, DINO energy). Fusion = LOGP with the cached DINO logits.
             GO iff (a) DCP alone ACC >= PO_LR + 1.0; (b) DCP+DINO fused ACC >= DOCO+DINO + 1.0 and H >= DOCO+DINO + 1.0;
             (c) DCP alone ACC >= shuffled alone ACC + 0.5; (d) no domain with DCP alone ACC < PO_LR - 5.0 (collapse).
             Reported (no gate): CLS-only, DOCO_DCP vs DOCO (VRDD specificity), rescue / harm vs PO_LR.
s2         : gate for the chosen lr (fixed before any run): mean dACC vs PO_LR >= +0.3; no domain dACC < -1.0;
             predicted-class histogram entropy (per batch, from logits, mean over batches) >= 0.90 x PO_LR's;
             read-out offset norm finite and > 0 on refine steps; no moment hacking, operationalised as: L_stat mean of the
             second half of the S2 batches < first half AND dACC (second half - first half, vs PO_LR, same samples) < -0.5.
             Shuffled tokens at the chosen lr are reported (DCP - shuffled), information only at S2.
  python -B -m research_integration.dual_backbone.dcp_analyze s1|s2-choose|s2 [--runs <RUNS root>] [--tag main] [--stream places365]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]


def dom(i):
    return f"{i:02d}_{CORR[i]}"


def load(root, arm, i):
    d = root / arm / dom(i)
    return np.load(d / "outputs.npz"), d


def hist_entropy(logits):
    out = []
    for b in range(0, len(logits), 64):
        p = np.bincount(logits[b:b + 64].argmax(1), minlength=logits.shape[1]) / len(logits[b:b + 64])
        p = p[p > 0]
        out.append(float(-(p * np.log(p)).sum()))
    return np.array(out)


def acc(o):
    y = o["labels"]
    k = y >= 0
    return float((o["logits"].astype(np.float32).argmax(1)[k] == y[k]).mean())


def rows(d):
    with open(d / "batches.csv", newline="") as f:
        return list(csv.DictReader(f))


def s1(root):
    a, da = load(root, "PO_LR_DCPF", 0)
    b, db = load(root, "PO_LR", 0)
    st = json.loads((da / "run_state.json").read_text())
    stb = json.loads((db / "run_state.json").read_text())
    res = {k: bool(np.array_equal(a[k], b[k])) for k in ("logits", "pred", "used", "labels")}
    gates = st.get("gates", {})
    dp = {k: v for k, v in gates.items() if k.startswith("dino_parity")}
    res["dino_parity_max"] = max(dp.values()) if dp else None
    res["dino_parity_ok"] = bool(dp) and max(dp.values()) <= 0.05
    res["status"] = st.get("status")
    m = json.loads((da / "metrics.json").read_text())
    res["runtime_s"], res["runtime_s_PO_LR"] = m.get("runtime_s"), json.loads((db / "metrics.json").read_text()).get("runtime_s")
    res["peak_reserved_gib"] = st.get("peak_reserved_gib")
    res["PASS"] = all(res[k] for k in ("logits", "pred", "used", "labels", "dino_parity_ok")) and res["status"] == "COMPLETE"
    print(json.dumps(res, indent=1))
    return res


def s2_choose(root):
    base = [acc(load(root, "PO_LR", i)[0]) for i in (0, 1)]
    d = {s: np.mean([acc(load(root, f"PO_LR_DCP{s}", i)[0]) - base[i] for i in (0, 1)]) for s in ("4", "3")}
    ch = "3" if d["3"] > d["4"] else "4"
    print(ch)
    return ch, d


def s2(root):
    ch, dd = s2_choose(root)
    arm = f"PO_LR_DCP{ch}"
    res = {"chosen_lr_suffix": ch, "mean_dacc_by_lr_pp": {k: 100 * v for k, v in dd.items()}}
    dacc, he_ratio, off_ok, first, second, ls1, ls2 = [], [], True, [], [], [], []
    for i in (0, 1):
        o, d = load(root, arm, i)
        p, _ = load(root, "PO_LR", i)
        if not np.array_equal(o["labels"], p["labels"]):
            raise SystemExit("label order differs")
        dacc.append(100 * (acc(o) - acc(p)))
        he_ratio.append(float(hist_entropy(o["logits"].astype(np.float32)).mean() / hist_entropy(p["logits"].astype(np.float32)).mean()))
        rr = rows(d)
        offs = [float(r["dcp_offset_norm_refine"]) for r in rr if r.get("dcp_offset_norm_refine") not in ("", "None", None)]
        off_ok &= bool(offs) and np.isfinite(offs).all() and max(offs) > 0
        y = o["labels"]
        k = y >= 0
        okd = o["logits"].astype(np.float32).argmax(1) == y
        okp = p["logits"].astype(np.float32).argmax(1) == y
        half = len(y) // 2
        first.append(float(okd[:half][k[:half]].mean() - okp[:half][k[:half]].mean()))
        second.append(float(okd[half:][k[half:]].mean() - okp[half:][k[half:]].mean()))
        lst = [float(r["dcp_lstat"]) for r in rr if r.get("dcp_lstat") not in ("", None)]
        ls1.append(np.mean(lst[: len(lst) // 2])); ls2.append(np.mean(lst[len(lst) // 2:]))
    hack = (np.mean(ls2) < np.mean(ls1)) and (100 * (np.mean(second) - np.mean(first)) < -0.5)
    res.update({"dacc_per_domain_pp": dacc, "mean_dacc_pp": float(np.mean(dacc)), "class_hist_entropy_ratio": he_ratio,
                "offset_ok": off_ok, "moment_hacking_flag": bool(hack)})
    sh = f"PO_LR_DCPS{ch}"
    if (root / sh / dom(1) / "outputs.npz").is_file():
        res["dcp_minus_shuffled_pp"] = float(np.mean([100 * (acc(load(root, arm, i)[0]) - acc(load(root, sh, i)[0])) for i in (0, 1)]))
    res["GO_full_dev"] = (res["mean_dacc_pp"] >= 0.3 and min(dacc) >= -1.0 and min(he_ratio) >= 0.90 and off_ok and not hack)
    print(json.dumps(res, indent=1))
    return res


def s2_report(root, db0):
    from sklearn.metrics import roc_auc_score
    from research_integration.dual_backbone.db1_e1_fusion import RunningZ, h, logsm, lse
    ch, _ = s2_choose(root)
    arms = ["PO_LR", f"PO_LR_DCP{ch}", f"PO_LR_DCPS{ch}"]
    za, zb = RunningZ(), RunningZ()
    rep = {a: [] for a in arms}
    for i in (0, 1):
        det = np.load(root / "PO_LR_ALL" / dom(i) / "outputs.npz")
        cand = np.load(Path(db0) / "dinov2_l14_lc" / root.name / f"{dom(i)}.npz")
        y = det["labels"]
        k = y >= 0
        e_det = lse(det["logits"])
        auc_det = float(roc_auc_score(k, e_det))
        auc_d1 = float(roc_auc_score(k, za(e_det) + zb(lse(cand["logits"]))))
        lpc = logsm(cand["logits"])
        ref = load(root, "PO_LR", i)[0]
        okr = ref["logits"].astype(np.float32).argmax(1) == y
        for a in arms:
            o, d = load(root, a, i)
            if not np.array_equal(o["labels"], y) or not np.array_equal(cand["labels"], y):
                raise SystemExit("label order differs")
            L = o["logits"].astype(np.float32)
            ok = L.argmax(1) == y
            okf = ((logsm(L) + lpc) / 2).argmax(1) == y
            accv, accf = float(ok[k].mean()), float(okf[k].mean())
            r = {"domain": dom(i), "acc": accv, "auroc_det": auc_det, "H_det": h(accv, auc_det), "acc_fused_D1": accf,
                 "auroc_D1": auc_d1, "H_D1": h(accf, auc_d1), "rescue_vs_PO_LR": float((ok & ~okr)[k].mean()),
                 "harm_vs_PO_LR": float((~ok & okr)[k].mean())}
            m = json.loads((d / "metrics.json").read_text())
            st = json.loads((d / "run_state.json").read_text())
            r.update({"runtime_s": m.get("runtime_s"), "peak_reserved_gib": st.get("peak_reserved_gib")})
            if a != "PO_LR":
                rr = rows(d)
                num = lambda key: [float(x[key]) for x in rr if x.get(key) not in ("", "None", None)]  # noqa: E731
                for key in ("dcp_offset_norm_refine", "dcp_wo_norm", "dcp_g_norm", "grad_prompts", "grad_q.weight", "grad_k.weight",
                            "grad_v.weight", "grad_o.weight", "grad_g", "dcp_lstat", "dcp_lreg", "dcp_t_dino_s", "pred_entropy",
                            "class_hist_entropy"):
                    v = num(key)
                    r[f"{key}_mean"] = float(np.mean(v)) if v else None
                    r[f"{key}_last"] = v[-1] if v else None
            rep[a].append(r)
    summ = {a: {key: 100 * float(np.mean([r[key] for r in rs])) for key in ("acc", "H_det", "acc_fused_D1", "H_D1", "rescue_vs_PO_LR", "harm_vs_PO_LR")}
            for a, rs in rep.items()}
    out = {"chosen_lr_suffix": ch, "summary_pp": summ, "auroc_det_pp": 100 * float(np.mean([r["auroc_det"] for r in rep["PO_LR"]])),
           "auroc_D1_pp": 100 * float(np.mean([r["auroc_D1"] for r in rep["PO_LR"]])), "per_domain": rep}
    print(json.dumps(out, indent=1, default=float))
    return out


def full(runs_root, db0, p1root, ch):
    from sklearn.metrics import roc_auc_score
    from research_integration.dual_backbone.db1_e1_fusion import RunningZ, h, logsm, lse
    names = {"DOCO": None, "PO_LR": "PO_LR", "DCP": f"PO_LR_DCP{ch}", "SHUF": f"PO_LR_DCPS{ch}", "CLS": f"PO_LR_DCPC{ch}",
             "DOCO_DCP": f"A0_DCP{ch}"}
    res = {}
    for st in ("places365", "ssb_hard"):
        root = Path(runs_root) / "main" / st
        zv1, zv2, zd1, zd2 = RunningZ(), RunningZ(), RunningZ(), RunningZ()
        rows_ = []
        for i in range(15):
            cand = np.load(Path(db0) / "dinov2_l14_lc" / st / f"{dom(i)}.npz")
            y = cand["labels"]
            k = y >= 0
            lpc, ec = logsm(cand["logits"]), lse(cand["logits"])
            p1 = np.load(Path(p1root) / st / "domains" / dom(i) / "samples.npz")
            det = np.load(root / "PO_LR_ALL" / dom(i) / "outputs.npz")
            auc_v = float(roc_auc_score(k, zv1(lse(det["logits"])) + zv2(ec)))
            auc_d = float(roc_auc_score(k, zd1(lse(p1["logits"])) + zd2(ec)))
            r = {"domain": dom(i)}
            L = {"DOCO": p1["logits"]}
            for n, arm in names.items():
                if arm is None:
                    continue
                f = root / arm / dom(i) / "outputs.npz"
                if f.is_file():
                    o = np.load(f)
                    if not np.array_equal(o["labels"], y):
                        raise SystemExit(f"label order {st} {arm} {i}")
                    L[n] = o["logits"]
            okref = L["PO_LR"].astype(np.float32).argmax(1) == y
            for n, lg in L.items():
                lp = logsm(lg)
                ok = lp.argmax(1) == y
                okf = ((lp + lpc) / 2).argmax(1) == y
                u = auc_d if n in ("DOCO", "DOCO_DCP") else auc_v
                r[f"acc_{n}"], r[f"accF_{n}"], r[f"H_{n}"] = float(ok[k].mean()), float(okf[k].mean()), h(float(okf[k].mean()), u)
                r[f"rescue_{n}"], r[f"harm_{n}"] = float((ok & ~okref)[k].mean()), float((~ok & okref)[k].mean())
            rows_.append(r)
        res[st] = rows_
    have = lambda n: all(f"acc_{n}" in r for st in res for r in res[st])  # noqa: E731
    M = lambda key: 100 * float(np.mean([np.mean([r[key] for r in res[st]]) for st in res]))  # noqa: E731
    out = {"chosen_lr_suffix": ch, "complete_arms": [n for n in names if have(n)]}
    for n in out["complete_arms"]:
        out[n] = {"acc_alone": M(f"acc_{n}"), "acc_fused": M(f"accF_{n}"), "H": M(f"H_{n}"),
                  "rescue_vs_PO_LR": M(f"rescue_{n}"), "harm_vs_PO_LR": M(f"harm_{n}")}
    if all(have(n) for n in ("DCP", "SHUF", "PO_LR", "DOCO")):
        worst = min(100 * (r["acc_DCP"] - r["acc_PO_LR"]) for st in res for r in res[st])
        g = {"a_alone_vs_PO_LR": out["DCP"]["acc_alone"] - out["PO_LR"]["acc_alone"],
             "b_fused_acc_vs_DOCO+DINO": out["DCP"]["acc_fused"] - out["DOCO"]["acc_fused"],
             "b_H_vs_DOCO+DINO": out["DCP"]["H"] - out["DOCO"]["H"],
             "c_alone_vs_shuffled": out["DCP"]["acc_alone"] - out["SHUF"]["acc_alone"], "d_worst_domain_vs_PO_LR": worst}
        g["GO"] = (g["a_alone_vs_PO_LR"] >= 1.0 and g["b_fused_acc_vs_DOCO+DINO"] >= 1.0 and g["b_H_vs_DOCO+DINO"] >= 1.0
                   and g["c_alone_vs_shuffled"] >= 0.5 and worst >= -5.0)
        out["GATES"] = g
    out["per_domain"] = res
    print(json.dumps(out, indent=1, default=float))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["s1", "s2-choose", "s2", "s2-report", "full"])
    ap.add_argument("--p1root", default=os.environ.get("VRDD_P1_ROOT", "/media/aisya/Data/DOCO_5080/P1CACHE/P1"))
    ap.add_argument("--db0", default=os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0"))
    ap.add_argument("--runs", default=os.path.join(os.environ.get("VRDD_WORK_ROOT", "/media/aisya/Data/DOCO_5080/work"), "DOCO_SM", "runs"))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--stream", default="places365")
    a = ap.parse_args()
    root = Path(a.runs) / a.tag / a.stream
    if a.cmd == "full":
        full(a.runs, a.db0, a.p1root, s2_choose(root)[0])
        return
    if a.cmd == "s2-report":
        s2_report(root, a.db0)
    else:
        {"s1": s1, "s2-choose": s2_choose, "s2": s2}[a.cmd](root)


if __name__ == "__main__":
    main()

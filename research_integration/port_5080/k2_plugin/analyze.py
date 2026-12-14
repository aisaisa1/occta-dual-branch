"""PART 10 (A10) CPU analysis: inventory, validity gates, K2 plug-in replay, statistics, decision, figure.

Inputs: $K2P_ROOT/runs/<bench>/<method>/s<seed>/<stream>/{NN_<domain>.npz,.json, STREAM.json} written by run_native_logits.py.
K2 = pace_final/posthoc.K2G (the module that produced the PACE K2 numbers; rho 0.9, eps 1e-6, all samples, affine), on
f = W+(z - b), state continual over the domains of a stream and reset at stream start, batches of 64 in the native order.
Source moments: primary A0-matched ($K2P_ROOT/source_moments.npz, source_moments.py); sensitivity = transported
source_stats_3060.pt (posthoc default). Native score = the score the evaluator received from unpack_model_output
(octta_metrics.py:21-32); G-score accepts it as "function of the logits" iff it equals -entropy(softmax(logits)) to 1e-4,
and then recomputes it on the K2 logits; otherwise the native-score K2 column is n/a.
Outputs: PACE_FINAL/10_k2_plugin/ (INVENTORY.md, validity_checks.md, k2_plugin_per_domain.csv, k2_plugin_summary.csv,
k2_plugin_mechanism.csv, validation_report.md, fig_k2_plugin.pdf/png, DECISION.json).
  python -B research_integration/port_5080/k2_plugin/analyze.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from research_integration.port_5080.pace_final import posthoc as PH  # noqa: E402
from research_integration.port_5080.pace_final.analysis import boot  # noqa: E402
from research_integration.dual_backbone.final_system import hm, lse  # noqa: E402
from research_integration.strong_method.diag import final_tables_k2 as FK  # noqa: E402

K2P = Path(os.environ.get("K2P_ROOT", str(Path(os.environ["VRDD_5080_ROOT"]) / "K2_PLUGIN")))
RUNS = K2P / "runs"
OUT = REPO / "research_integration/port_5080/PACE_FINAL/10_k2_plugin"
METHODS = ["ostta", "eataunient", "stamp", "doco"]
STREAMS = ["places365", "textures", "inaturalist", "sun", "ssb-hard", "ninco_ood_classes"]
CORR_C = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
          "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
CORR_L = ["mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"]
TIERS = {"B1": ("imagenet_c", 1, CORR_C), "B2": ("laion_c", 1, CORR_L), "B3s2": ("imagenet_c", 2, CORR_C), "B3s3": ("imagenet_c", 3, CORR_C)}
ADAPTED = {"ostta": "LayerNorm affine only: imagenet/method/ostta.py:157-172 (requires_grad False for all, True for LayerNorm)",
           "eataunient": "LayerNorm affine only: imagenet/method/eata_unient.py:316-331",
           "doco": "prompt tokens only: imagenet/method/doco.py:382-394 (all params frozen, model.prompts trainable)",
           "stamp": "LayerNorm (stamp.py configure_model); output = mean softmax over views, stamp.py:186-217"}


def head_sha():
    h = hashlib.sha256(FK.HW["W"].astype(np.float32).tobytes()); h.update(FK.HW["b"].astype(np.float32).tobytes())
    return h.hexdigest()


def neg_ent(L):
    L = L.astype(np.float64); L = L - L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
    return (p * np.log(np.clip(p, 1e-300, None))).sum(1)


def metr(pred, score, y):
    kn = y >= 0
    a = 100 * float((pred[kn] == y[kn]).mean()); u = 100 * float(roc_auc_score(kn, score))
    return a, u, 100 * hm(a / 100, u / 100)


def k2_logits(K, L):
    return PH.to_logit(K(PH.feat(L)))


def stream_dir(bench, m, seed, st):
    return RUNS / bench / m / f"s{seed}" / st


def inventory():
    rows, sid = [], {}
    for tier, (bench, seed, corr) in TIERS.items():
        for m in METHODS:
            for st in STREAMS:
                d = stream_dir(bench, m, seed, st)
                S = json.loads((d / "STREAM.json").read_text()) if (d / "STREAM.json").is_file() else None
                status = "present" if (S and S.get("complete")) else ("failed" if d.exists() else "missing")
                if m == "stamp" and status == "missing":
                    status = "not run (G-lin BLOCKED from code)"
                rec = {"tier": tier, "method": m, "stream": st, "status": status}
                if status == "present":
                    doms = [json.loads((d / f"{i:02d}_{c}.json").read_text()) for i, c in enumerate(corr)]
                    rec.update({"domains": len(doms), "n_min": min(x["n"] for x in doms), "finite": all(x["finite"] for x in doms),
                                "order_verified": all(x["order_verified"] for x in doms), "head_unchanged": S["head_unchanged"]})
                    for x in doms:
                        sid.setdefault((tier, st, x["domain"]), {})[m] = x["sample_id_sha256"]
                rows.append(rec)
    same = {k: len(set(v.values())) == 1 for k, v in sid.items()}
    return rows, all(same.values()) if same else None


def native_recompute_ok(d, key):
    z = np.load(d / f"{key}.npz"); j = json.loads((d / f"{key}.json").read_text())["metrics"]
    L, s, y = z["logits"], z["score_native"], z["labels"]
    kn = y >= 0
    acc = float((L.argmax(1)[kn] == y[kn]).mean())
    au_ent = float(roc_auc_score(kn, s)); au_en = float(roc_auc_score(kn, lse(L)))
    return max(abs(acc - j["acc"]), abs(au_ent - j["auc_ent"]), abs(au_en - j["auc_energy"]))


def gates(m, tier="B1"):
    bench, seed, corr = TIERS[tier]
    d = stream_dir(bench, m, seed, STREAMS[0])
    z = np.load(d / f"00_{corr[0]}.npz")
    L = z["logits"].astype(np.float64)
    r = L - FK.B
    rel = np.linalg.norm(r - r @ FK.PINV.T @ FK.W.T, axis=1) / np.linalg.norm(r, axis=1)
    S = json.loads((d / "STREAM.json").read_text())
    ne = neg_ent(z["logits"])
    g_score = bool(np.abs(ne - z["score_native"].astype(np.float64)).max() <= 1e-4)
    heads = list(S["head_start"].values())
    return {"method": m, "G_head_code": ADAPTED[m], "G_head_start_equals_source": bool(heads and all(h == head_sha() for h in heads)),
            "G_head_unchanged_run": bool(S["head_unchanged"]), "G_lin_frac_below_1e-4": float((rel < 1e-4).mean()),
            "G_lin_max_rel": float(rel.max()), "G_lin_pass": bool((rel < 1e-4).mean() >= 0.999),
            "G_score_native_is_neg_entropy": g_score, "native_recompute_maxdiff": native_recompute_ok(d, f"00_{corr[0]}")}


def g_parity():
    """K2G on our F logits (Textures seed 1 PO_LR, 3060 moments as PACE) reproduces 01_main M2 F+K2 per-domain H to 1e-6."""
    from research_integration.port_5080 import tables_part2 as T2
    ref = {r["corruption"]: float(r["H"]) for r in csv.DictReader(open(REPO / "research_integration/port_5080/PACE_FINAL/01_main/main_results_per_domain.csv"))
           if r["benchmark"] == "imagenet_c" and r["ood"] == "textures" and r["seed"] == "1" and r["arm"] == "M2"}
    K = PH.K2G(); worst = 0.0
    for i, c in enumerate(CORR_C):
        z = T2.load_run(T2.BENCH["imagenet_c"], "textures", 1, "PO_LR", f"{i:02d}_{c}")
        V = k2_logits(K, z["logits"]); y = z["labels"]
        worst = max(worst, abs(metr(V.argmax(1), lse(V), y)[2] - ref[c]))
    return {"max_abs_dH_vs_01_main_M2": worst, "pass": worst <= 1e-6}


def replay(m, tier, moments):
    bench, seed, corr = TIERS[tier]
    rows, mech = [], []
    for st in STREAMS:
        d = stream_dir(bench, m, seed, st)
        if not (d / "STREAM.json").is_file():
            continue
        Ks = {k: PH.K2G() for k in moments}
        for i, c in enumerate(corr):
            key = f"{i:02d}_{c}"
            z = np.load(d / f"{key}.npz"); L, s, y = z["logits"], z["score_native"], z["labels"]
            base = {"method": m, "benchmark": bench, "tier": tier, "seed": seed, "stream": st, "domain": key}
            a = metr(L.argmax(1), s, y); rows.append({**base, "arm": "M", "score": "native", **dict(zip(("ACC", "AUROC", "H"), a))})
            a = metr(L.argmax(1), lse(L), y); rows.append({**base, "arm": "M", "score": "energy", **dict(zip(("ACC", "AUROC", "H"), a))})
            f = PH.feat(L)
            for name, (mu, sd) in moments.items():
                PH.MU_SRC, PH.SD_SRC = mu, sd
                Kf = Ks[name](f); V = PH.to_logit(Kf)
                arm = "M+K2" if name == "A0" else "M+K2(3060 stats)"
                a = metr(V.argmax(1), lse(V), y); rows.append({**base, "arm": arm, "score": "energy", **dict(zip(("ACC", "AUROC", "H"), a))})
                a = metr(V.argmax(1), neg_ent(V), y); rows.append({**base, "arm": arm, "score": "native", **dict(zip(("ACC", "AUROC", "H"), a))})
                if name == "A0":
                    kn = y >= 0
                    mech.append({**base, "median_sigma_hat_over_sigmaS": float(np.median(f.std(0) / sd)),
                                 "mu_hat_minus_muS_over_sigmaS": float(np.linalg.norm(f.mean(0) - mu) / np.linalg.norm(sd)),
                                 "lse_known_before": float(lse(L)[kn].mean()), "lse_unknown_before": float(lse(L)[~kn].mean()),
                                 "lse_known_after": float(lse(V)[kn].mean()), "lse_unknown_after": float(lse(V)[~kn].mean())})
    PH.MU_SRC, PH.SD_SRC = FK.MU_SRC, FK.SD_SRC
    return rows, mech


def summarize(rows):
    out = []
    keyset = sorted({(r["method"], r["tier"], r["score"]) for r in rows})
    for m, tier, score in keyset:
        R = [r for r in rows if r["method"] == m and r["tier"] == tier and r["score"] == score]
        base = {(r["stream"], r["domain"]): r for r in R if r["arm"] == "M"}
        for arm in ("M", "M+K2", "M+K2(3060 stats)"):
            A = {(r["stream"], r["domain"]): r for r in R if r["arm"] == arm}
            if not A:
                continue
            rec = {"method": m, "tier": tier, "benchmark": TIERS[tier][0], "arm": arm, "score": score,
                   **{k: float(np.mean([np.mean([a[k] for u, a in A.items() if u[0] == st]) for st in {u[0] for u in A}])) for k in ("ACC", "AUROC", "H")}}
            if arm != "M":
                for k in ("ACC", "AUROC", "H"):
                    units = {}
                    for u, a in A.items():
                        units.setdefault(u[0], []).append(a[k] - base[u][k])
                    bt = boot(units)
                    rec.update({f"d{k}": bt["mean"], f"d{k}_ci_lo": bt["ci_lo"], f"d{k}_ci_hi": bt["ci_hi"]})
                    if k == "H":
                        dd = np.concatenate(list(units.values()))
                        rec.update({"wins": int((dd > 0).sum()), "n_units": len(dd), "n_streams": len(units),
                                    "wilcoxon_p": float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0})
            out.append(rec)
    return out


def decide(summ, valid):
    def get(m, tier, score):
        return next((r for r in summ if r["method"] == m and r["tier"] == tier and r["arm"] == "M+K2" and r["score"] == score), None)
    if len(valid) < 3:
        return {"claim_G": "UNDETERMINED", "reason": f"only {len(valid)} valid methods (< 3)", "valid": valid}
    a = [m for m in valid if (x := get(m, "B1", "energy")) and x["dH"] > 0 and x["dH_ci_lo"] > 0]
    b = [m for m in valid if (x := get(m, "B2", "energy")) and x["dH"] > 0]
    c_bad = [m for m in valid for t in ("B1", "B2") if (x := get(m, t, "native")) and x["dH"] < -0.5]
    have_all = all(get(m, t, "energy") for m in valid for t in ("B1", "B2"))
    if not have_all:
        return {"claim_G": "UNDETERMINED", "reason": "B1 or B2 missing for a valid method", "valid": valid}
    ok = len(a) >= len(valid) - 1 and len(b) >= len(valid) - 1 and not c_bad
    return {"claim_G": "SUPPORTED" if ok else "NOT SUPPORTED", "valid": valid, "a_methods_pass": a, "b_methods_pass": b,
            "c_violations": c_bad, "rule": "section 6 (fixed in A10)"}


def wcsv(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n", restval=""); w.writeheader(); w.writerows(rows)


def figure(summ, valid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "font.size": 8})
    col = {"ostta": "#0072B2", "eataunient": "#D55E00", "doco": "#009E73", "stamp": "#CC79A7"}
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6))
    for j, tier in enumerate(("B1", "B2")):
        for k, m in enumerate(valid):
            for score, mk, off in (("energy", "o", -0.12), ("native", "^", 0.12)):
                x = next((r for r in summ if r["method"] == m and r["tier"] == tier and r["arm"] == "M+K2" and r["score"] == score), None)
                if not x:
                    continue
                xp = k + off + (len(valid) + 1) * j
                ax[0].errorbar(xp, x["dH"], yerr=[[x["dH"] - x["dH_ci_lo"]], [x["dH_ci_hi"] - x["dH"]]], fmt=mk, color=col[m],
                               mfc=col[m] if score == "energy" else "white", capsize=2, ms=4)
                ax[1].plot(x["dACC"], x["dAUROC"], mk, color=col[m], mfc=col[m] if tier == "B1" else "white", ms=5)
    ax[0].axhline(0, color="0.5", lw=0.8, ls="--")
    ticks = [k + (len(valid) + 1) * j for j in (0, 1) for k in range(len(valid))]
    ax[0].set_xticks(ticks); ax[0].set_xticklabels(valid * 2, rotation=30)
    ax[0].set_ylabel(r"$\Delta$H (M+K2 $-$ M), pp"); ax[0].set_title("(a) IN-C (left) | LAION-C (right); o energy, ^ native")
    ax[1].axhline(0, color="0.5", lw=0.8); ax[1].axvline(0, color="0.5", lw=0.8)
    ax[1].set_xlabel(r"$\Delta$ACC (pp)"); ax[1].set_ylabel(r"$\Delta$AUROC (pp)"); ax[1].set_title("(b) filled IN-C, hollow LAION-C")
    for m in valid:
        ax[1].plot([], [], "o", color=col[m], label=m)
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_k2_plugin.pdf"); fig.savefig(OUT / "fig_k2_plugin.png", dpi=300)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv, sid_same = inventory()
    wcsv(OUT / "inventory.csv", inv)
    L = ["# PART 10 inventory (5080)", "", f"sample_id_sha256 identical across methods for every present (tier, stream, domain): {sid_same}", "",
         "| tier | method | stream | status | domains | finite | order verified | head unchanged |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['tier']} | {r['method']} | {r['stream']} | {r['status']} | {r.get('domains', '')} | {r.get('finite', '')} | "
          f"{r.get('order_verified', '')} | {r.get('head_unchanged', '')} |" for r in inv]
    (OUT / "INVENTORY.md").write_text("\n".join(L) + "\n")
    G = {}
    for m in METHODS:
        if m == "stamp":
            G[m] = {"method": m, "G_head_code": ADAPTED[m], "G_lin_pass": False, "note": "BLOCKED from code (probability average)"}
            continue
        d = stream_dir("imagenet_c", m, 1, STREAMS[0])
        G[m] = gates(m) if (d / "STREAM.json").is_file() else {"method": m, "note": "no B1 places365 run"}
    par = g_parity()
    heads_all = {m: (all(r.get("head_unchanged") for r in inv if r["method"] == m and r["status"] == "present")
                     if any(r["method"] == m and r["status"] == "present" for r in inv) else "n/a (not run)") for m in METHODS}
    valid = [m for m in METHODS if G[m].get("G_lin_pass") and G[m].get("G_head_unchanged_run") and heads_all[m] is True]
    V = ["# PART 10 validity checks", "", f"G-parity (K2G on our F logits, Textures seed 1, vs 01_main M2 per domain): "
         f"max |dH| {par['max_abs_dH_vs_01_main_M2']:.2e} -> {'PASS' if par['pass'] else 'FAIL'}", "",
         "| method | adapted params (code) | head start == source | head unchanged (all streams) | G-lin frac < 1e-4 | G-lin max rel | "
         "native score = -entropy(logits) | native recompute max diff |", "|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        g = G[m]
        V.append(f"| {m} | {g.get('G_head_code', '')} | {g.get('G_head_start_equals_source', '')} | {heads_all[m]} | "
                 f"{g.get('G_lin_frac_below_1e-4', '')} | {g.get('G_lin_max_rel', '')} | {g.get('G_score_native_is_neg_entropy', '')} | "
                 f"{g.get('native_recompute_maxdiff', '')} |")
    V += ["", f"Valid methods (G-head and G-lin): {valid}", ""]
    (OUT / "validity_checks.md").write_text("\n".join(V))
    if not par["pass"]:
        (OUT / "DECISION.json").write_text(json.dumps({"claim_G": "BLOCKED", "reason": "G-parity failed", "parity": par}, indent=1))
        print("BLOCKED G-parity"); sys.exit(6)
    sm = np.load(K2P / "source_moments.npz")
    moments = {"A0": (sm["mu_A0"], sm["sd_A0"]), "3060": (FK.MU_SRC, FK.SD_SRC)}
    rows, mech = [], []
    for m in valid:
        for tier in TIERS:
            r, me = replay(m, tier, moments)
            rows += r; mech += me
    wcsv(OUT / "k2_plugin_per_domain.csv", rows)
    wcsv(OUT / "k2_plugin_mechanism.csv", mech)
    summ = summarize(rows)
    wcsv(OUT / "k2_plugin_summary.csv", summ)
    dec = decide(summ, valid)
    dec["G_parity"] = par
    (OUT / "DECISION.json").write_text(json.dumps(dec, indent=1))
    if valid:
        figure(summ, valid)
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()

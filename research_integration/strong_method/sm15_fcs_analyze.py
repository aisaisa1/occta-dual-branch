"""SM15 / TRIADE-FCS (PROTOCOL_SM15_TRIADE_FCS.md, frozen). CPU only, stored logits.

  python -B -m research_integration.strong_method.sm15_fcs_analyze selftest3060   # 3060: port check vs PILOT_TRIADE_FC
  python -B -m research_integration.strong_method.sm15_fcs_analyze stage1         # 5080: IN-C sev5 + LAION-C int 3, seeds 1-3
  python -B -m research_integration.strong_method.sm15_fcs_analyze stage2         # 5080: LAION-C int 1 (held-out)
Writes port_5080/PACE_FINAL/19_triade_fcs/.
Stage-2 inputs (env): SM15_I1_RUNS (default $VRDD_5080_ROOT/work_laion1/DOCO_SM/runs),
SM15_I1_DINO (default $DB0_OUT/dinov2_l14_lc/laion_c_i1); tags L1_main / seed2_laion1 / seed3_laion1.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "research_integration/port_5080/PACE_FINAL/19_triade_fcs"
SRC = REPO / "research_integration/strong_method/diag/fcs_source_stats_30k.npz"
SRC_SHA = "9dd99626469ece89085efcd4842833690ff82d6be54687063f38ffafc7c9983e"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
INC_CONF = ["textures", "inaturalist", "sun", "ssb_hard", "ninco"]
NEAR = ["ssb_hard", "ninco"]
REF3060 = {"imagenet_c": 0.9543, "laion_c": 0.2103}  # mean (FC-30k - T) H, all domains, seeds 1-3 (bbfd377)
ARMS = ["PACE", "T", "T-M1", "T-FCS", "T-M1-FCS", "T-M1-FCDIAG"]
CLS_ARM = os.environ.get("SM15_CLASS_ARM", "PO_LR_MLL2")  # selftest3060 only: PO_LR (3060 has no MLL2 runs)

W, B, PINV = FK.W, FK.B, FK.PINV
feat = lambda L: (L.astype(np.float64) - B) @ PINV.T  # noqa: E731
logit = lambda f: f @ W.T + B                          # noqa: E731


def sym_pow(C, p):
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 1e-12, None) ** p) @ V.T


class EMAFC:  # identical to strong_method/diag/pilot_fcr0.EMAFC
    def __init__(self, Ct_half, mu_t):
        self.Ct_half, self.mu_t, self.m, self.C = Ct_half, mu_t, None, None

    def _upd(self, x):
        mu = x.mean(0); xc = x - mu; Cb = xc.T @ xc / len(x)
        self.m = mu if self.m is None else 0.9 * self.m + 0.1 * mu
        self.C = Cb if self.C is None else 0.9 * self.C + 0.1 * Cb

    def __call__(self, f):
        out = np.empty_like(f)
        for i in range(0, len(f), 64):
            x = f[i:i + 64]; self._upd(x)
            Cs = 0.9 * self.C + 0.1 * np.diag(np.diag(self.C))
            out[i:i + 64] = (x - self.m) @ (self.Ct_half @ sym_pow(Cs, -0.5)).T + self.mu_t
        return out


class EMADiag(EMAFC):  # identical to strong_method/diag/pilot_fcr0c.EMADiag
    def __init__(self, sd_t, mu_t):
        super().__init__(None, mu_t); self.sd_t = sd_t

    def __call__(self, f):
        out = np.empty_like(f)
        for i in range(0, len(f), 64):
            x = f[i:i + 64]; self._upd(x)
            out[i:i + 64] = (x - self.m) * (self.sd_t / np.sqrt(np.clip(np.diag(self.C), 1e-12, None))) + self.mu_t
        return out


def source():
    h = hashlib.sha256(SRC.read_bytes()).hexdigest()
    z = np.load(SRC)
    return h, z["mu"], z["Ct_half"], z["sd"]


def bench_cfg(bn):
    if bn == "laion_c_i1":
        from research_integration.port_5080 import tables_part2 as T2
        E = os.environ.get
        return {"runs": Path(E("SM15_I1_RUNS", str(Path(E("VRDD_5080_ROOT", "")) / "work_laion1" / "DOCO_SM" / "runs"))),
                "dino": Path(E("SM15_I1_DINO", str(Path(E("DB0_OUT", "/home/aisya/DOCO_5080_rw/DB0")) / "dinov2_l14_lc" / "laion_c_i1"))),
                "tags": {1: "L1_main", 2: "seed2_laion1", 3: "seed3_laion1"}, "corr": T2.CORR_L}
    from research_integration.port_5080 import tables_part2 as T2
    return T2.BENCH[bn]


def load(b, st, seed, arm, k):
    d = b["runs"] / b["tags"][seed] / st / arm / k
    return np.load(d / "outputs.npz") if (d / "COMPLETE.json").is_file() else None


def met(c, s, y):
    kn = y >= 0
    a = 100 * float((c.argmax(1)[kn] == y[kn]).mean()); u = 100 * float(roc_auc_score(kn, s))
    return a, u, hm(a / 100, u / 100) * 100


def stream(bn, b, st, seed, src, nd=None):
    """Per-domain rows for one stream and seed (continual K2 / RunningZ / FC state), or (None, reason)."""
    _, mu_t, Ct_half, sd_t = src
    keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])][:nd]
    kF, kM, kA = FK.K2(), FK.K2(), FK.K2()
    fc, fd_ = EMAFC(Ct_half, mu_t), EMADiag(sd_t, mu_t)
    Z = {a: (RunningZ(), RunningZ()) for a in ARMS}
    rows, labels_ok, fc_ms = [], True, []
    for k in keys:
        zf, zm, za = (load(b, st, seed, a, k) for a in ("PO_LR", CLS_ARM, "PO_LR_ALL"))
        fdn = b["dino"] / st / f"{k}.npz"
        if zf is None or zm is None or za is None or not fdn.is_file():
            return None, f"{bn} {st} s{seed} {k}: PO_LR={zf is not None} {CLS_ARM}={zm is not None} PO_LR_ALL={za is not None} DINO={fdn.is_file()}"
        zd = np.load(fdn); y = zf["labels"]
        labels_ok &= bool(np.array_equal(zm["labels"], y) and np.array_equal(za["labels"], y)
                          and ("labels" not in zd.files or np.array_equal(zd["labels"], y)) and len(zd["logits"]) == len(y))
        KF, KM, KA = kF(zf["logits"]), kM(zm["logits"]), kA(za["logits"])
        lpd, ed = logsm(zd["logits"]), lse(zd["logits"])
        fA = feat(KA)
        t = time.perf_counter(); sFC = lse(logit(fc(fA))); fc_ms.append(1000 * (time.perf_counter() - t) / max(1, len(y) // 64))
        sDG = lse(logit(fd_(fA)))  # T-FCS shares the FC score (same branch-A input); only its class branch differs
        cF, cM = (logsm(KF) + lpd) / 2, (logsm(KM) + lpd) / 2
        spec = {"PACE": (cF, lse(KF)), "T": (cF, lse(KA)), "T-M1": (cM, lse(KA)), "T-FCS": (cF, sFC),
                "T-M1-FCS": (cM, sFC), "T-M1-FCDIAG": (cM, sDG)}
        r = {"benchmark": bn, "stream": st, "seed": seed, "domain": k}
        for a, (c, s) in spec.items():
            r[f"{a}|acc"], r[f"{a}|auroc"], r[f"{a}|h"] = met(c, Z[a][0](s) + Z[a][1](ed), y)
        rows.append(r)
    for r in rows:
        r["labels_ok_stream"] = labels_ok; r["fc_ms_per_batch"] = float(np.mean(fc_ms))
    return rows, None


def boot(clusters, B=10000, seed=0):
    S = list(clusters); arr = [np.asarray(clusters[s], float) for s in S]
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(S), (B, len(S)))
    stat = np.array([np.mean(np.concatenate([arr[i] for i in row])) for row in idx])
    return [float(x) for x in np.percentile(stat, [2.5, 97.5])]


def paired(rows, a, b, m="h", streams=None):
    sel = [r for r in rows if streams is None or r["stream"] in streams]
    units, cl = {}, {}
    for r in sel:
        d = r[f"{a}|{m}"] - r[f"{b}|{m}"]
        units.setdefault((r["stream"], r["domain"]), []).append(d)
        cl.setdefault(f"{r['stream']}|s{r['seed']}", []).append(d)
    u = np.array([np.mean(x) for x in units.values()])
    lo, hi = boot(cl)
    return {"mean": float(u.mean()), "ci_lo": lo, "ci_hi": hi, "wins": int((u > 0).sum()), "n": len(u), "n_clusters": len(cl)}


def collect(bn, seeds, src):
    b = bench_cfg(bn); rows, missing = [], []
    for st in ST:
        for sd in seeds:
            r, why = stream(bn, b, st, sd, src)
            rows += r or []; missing += [why] if why else []
            print(f"{bn} {st} s{sd} {'ok' if r else 'MISSING'}", file=sys.stderr, flush=True)
    return rows, missing


def wcsv(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def mean_arm(rows, a, m):
    return float(np.mean([r[f"{a}|{m}"] for r in rows]))


def arm_table(rows, title):
    L = [f"**{title}** (mean over domains and seeds)", "", "| arm | ACC | AUROC | H |", "|---|---|---|---|"]
    L += [f"| {a} | {mean_arm(rows, a, 'acc'):.2f} | {mean_arm(rows, a, 'auroc'):.2f} | {mean_arm(rows, a, 'h'):.2f} |" for a in ARMS]
    return L + [""]


def stream_table(rows, title):
    L = [f"**{title}** per stream (seed mean; dAUROC / dH)", "",
         "| stream | T-M1 H | FCS - T-M1 | FCS - PACE | FCS - FCDIAG | T-M1 - PACE |", "|---|---|---|---|---|---|"]
    for st in ST:
        x = [r for r in rows if r["stream"] == st]
        if not x:
            continue
        f = lambda a, b: f"{np.mean([r[f'{a}|auroc'] - r[f'{b}|auroc'] for r in x]):+.2f} / {np.mean([r[f'{a}|h'] - r[f'{b}|h'] for r in x]):+.2f}"  # noqa: E731
        L.append(f"| {st}{' (near)' if st in NEAR else ''} | {mean_arm(x, 'T-M1', 'h'):.2f} | {f('T-M1-FCS', 'T-M1')} | "
                 f"{f('T-M1-FCS', 'PACE')} | {f('T-M1-FCS', 'T-M1-FCDIAG')} | {f('T-M1', 'PACE')} |")
    return L + [""]


def fmt(p):
    return f"{p['mean']:+.3f} [{p['ci_lo']:+.3f}, {p['ci_hi']:+.3f}] {p['wins']}/{p['n']}"


def p1_p2(rows):
    """P1: T and PACE vs tables_part2; P2: T-M1 vs SM13 stage-2 CSV. Max |d| over all rows."""
    from research_integration.port_5080 import tables_part2 as T2
    d1 = 0.0
    for bn in ("imagenet_c", "laion_c"):
        for st in ST:
            for sd in (1, 2, 3):
                mine = [r for r in rows if r["benchmark"] == bn and r["stream"] == st and r["seed"] == sd]
                ref = T2.stream_seed(bn, st, sd)
                if not ref or len(ref) != len(mine):
                    return None, None
                for r, q in zip(mine, ref):
                    for m in ("acc", "auroc", "h"):
                        d1 = max(d1, abs(r[f"T|{m}"] - q[f"TRIADE+DINOv2+K2|{m}"]), abs(r[f"PACE|{m}"] - q[f"F+K2+DINOv2|{m}"]))
    ref2 = {}
    with open(REPO / "research_integration/port_5080/PACE_FINAL/16_triade_mll2/stage2_per_domain.csv") as f:
        for q in csv.DictReader(f):
            ref2[(q["benchmark"], q["stream"], int(q["seed"]), q["domain"])] = q
    d2 = 0.0
    for r in rows:
        q = ref2.get((r["benchmark"], r["stream"], r["seed"], r["domain"]))
        if q is None:
            return d1, None
        for m in ("acc", "auroc", "h"):
            d2 = max(d2, abs(r[f"T-M1|{m}"] - float(q[f"T-M1|{m}"])))
    return d1, d2


def stage1():
    OUT.mkdir(parents=True, exist_ok=True)
    src = source()
    inc, m1 = collect("imagenet_c", (1, 2, 3), src)
    lai, m2 = collect("laion_c", (1, 2, 3), src)
    rows = inc + lai; wcsv(OUT / "stage1_per_domain.csv", rows)
    v = {"missing": m1 + m2, "P5_sha_ok": src[0] == SRC_SHA, "P3_labels": all(r["labels_ok_stream"] for r in rows)}
    if v["missing"]:
        v["verdict"] = "BLOCKED"
    else:
        d1, d2 = p1_p2(rows)
        port = {bn: float(np.mean([r["T-FCS|h"] - r["T|h"] for r in rows if r["benchmark"] == bn])) for bn in REF3060}
        v.update({"P1_max_abs": d1, "P2_max_abs": d2, "P4_port": port,
                  "P4_ok": all(abs(port[bn] - REF3060[bn]) <= 0.20 for bn in REF3060)})
        gates = (d1 is not None and d1 <= 1e-9 and d2 is not None and d2 <= 1e-9 and v["P3_labels"] and v["P4_ok"] and v["P5_sha_ok"])
        v["gates_pass"] = bool(gates)
        conf = [r for r in inc if r["stream"] in INC_CONF]
        s = {"S1a": paired(conf, "T-M1-FCS", "T-M1"), "S1b": paired(conf, "T-M1-FCS", "PACE"),
             "S1c_pace": paired(lai, "T-M1-FCS", "PACE"), "S1c_tm1": paired(lai, "T-M1-FCS", "T-M1"),
             "S1d_auroc": paired(conf, "T-M1-FCS", "T-M1-FCDIAG", "auroc"),
             "desc_inc_TM1_PACE": paired(conf, "T-M1", "PACE"), "desc_lai_TM1_PACE": paired(lai, "T-M1", "PACE")}
        v["stats"] = s
        ok = {"S1a": s["S1a"]["mean"] >= 0.50 and s["S1a"]["ci_lo"] > 0 and s["S1a"]["wins"] >= 45,
              "S1b": s["S1b"]["mean"] >= 0.30, "S1c": s["S1c_pace"]["mean"] >= 0.30 and s["S1c_tm1"]["mean"] >= 0,
              "S1d": s["S1d_auroc"]["mean"] >= 0.50}
        v["rules"] = ok
        v["verdict"] = "BLOCKED" if not gates else ("PASS" if all(ok.values()) else "STOP")
    (OUT / "stage1_verdict.json").write_text(json.dumps(v, indent=1))
    L = ["# SM15 / TRIADE-FCS, stage 1: stacking check on seen images (RTX 5080 logits, CPU)", "",
         "Protocol: strong_method/PROTOCOL_SM15_TRIADE_FCS.md (frozen). T-M1-FCS = T-M1 with full-covariance recolouring of "
         "branch A to the offline 30k source statistics.", ""]
    if v.get("missing"):
        L += ["**BLOCKED, missing inputs:**", ""] + [f"- {m}" for m in v["missing"]]
    else:
        L += [f"Gates: P1 (T, PACE == tables_part2) max |d| {v['P1_max_abs']}; P2 (T-M1 == SM13 stage 2) max |d| {v['P2_max_abs']}; "
              f"P3 labels {v['P3_labels']}; P4 port (T-FCS - T) IN-C {v['P4_port']['imagenet_c']:+.4f} (3060 +0.9543), "
              f"LAION {v['P4_port']['laion_c']:+.4f} (3060 +0.2103) -> {v['P4_ok']}; P5 sha {v['P5_sha_ok']} -> "
              f"**{'PASS' if v['gates_pass'] else 'FAIL'}**", "",
              "| rule | comparison | mean [CI95] wins | threshold | ok |", "|---|---|---|---|---|",
              f"| S1a | IN-C T-M1-FCS - T-M1, dH | {fmt(s['S1a'])} | >= +0.50, CI lo > 0, >= 45/75 | {ok['S1a']} |",
              f"| S1b | IN-C T-M1-FCS - PACE, dH | {fmt(s['S1b'])} | >= +0.30 | {ok['S1b']} |",
              f"| S1c | LAION int3 T-M1-FCS - PACE, dH | {fmt(s['S1c_pace'])} | >= +0.30 | {ok['S1c']} |",
              f"| S1c | LAION int3 T-M1-FCS - T-M1, dH | {fmt(s['S1c_tm1'])} | >= 0 | |",
              f"| S1d | IN-C T-M1-FCS - T-M1-FCDIAG, dAUROC | {fmt(s['S1d_auroc'])} | >= +0.50 | {ok['S1d']} |",
              f"| desc | IN-C T-M1 - PACE, dH | {fmt(s['desc_inc_TM1_PACE'])} | | |",
              f"| desc | LAION int3 T-M1 - PACE, dH | {fmt(s['desc_lai_TM1_PACE'])} | | |", ""]
        L += arm_table([r for r in inc if r["stream"] in INC_CONF], "IN-C sev 5, 5 confirmatory streams, seeds 1-3")
        L += arm_table(lai, "LAION-C int 3, seeds 1-3")
        L += stream_table(inc, "IN-C") + stream_table(lai, "LAION-C int 3")
        L += [f"FC map cost: {np.mean([r['fc_ms_per_batch'] for r in rows]):.1f} ms per 64-sample batch (CPU, numpy).", ""]
    L += [f"## Stage 1: **{v['verdict']}**" + (" -> stage 2 (LAION-C int 1) authorised" if v["verdict"] == "PASS" else
                                                " -> stage 2 not run; SM15 closed: FC does not stack on T-M1" if v["verdict"] == "STOP" else ""), ""]
    (OUT / "STAGE1.md").write_text("\n".join(L))
    print(v["verdict"]); return v["verdict"]


def stage2():
    OUT.mkdir(parents=True, exist_ok=True)
    src = source()
    rows, missing = collect("laion_c_i1", (1, 2, 3), src)
    wcsv(OUT / "stage2_per_domain.csv", rows)
    v = {"missing": missing, "P5_sha_ok": src[0] == SRC_SHA, "P3_labels": all(r["labels_ok_stream"] for r in rows) if rows else False}
    if missing or not v["P5_sha_ok"] or not v["P3_labels"] or len(rows) != 108:
        v["verdict"] = "BLOCKED"
    else:
        s = {"D1": paired(rows, "T-M1-FCS", "PACE"), "D2": paired(rows, "T-M1-FCS", "T-M1"),
             "D3_near_auroc": paired(rows, "T-M1-FCS", "T-M1", "auroc", NEAR),
             "desc_far_auroc": paired(rows, "T-M1-FCS", "T-M1", "auroc", [x for x in ST if x not in NEAR]),
             "desc_diag_auroc": paired(rows, "T-M1-FCS", "T-M1-FCDIAG", "auroc"), "desc_TM1_PACE": paired(rows, "T-M1", "PACE")}
        ok = {"D1": s["D1"]["mean"] >= 0.30 and s["D1"]["ci_lo"] > 0 and s["D1"]["wins"] >= 24, "D2": s["D2"]["mean"] >= 0,
              "D3": s["D3_near_auroc"]["mean"] > 0}
        v.update({"stats": s, "rules": ok, "verdict": "CONFIRMED" if all(ok.values()) else "NOT CONFIRMED"})
    (OUT / "stage2_verdict.json").write_text(json.dumps(v, indent=1))
    L = ["# SM15 / TRIADE-FCS, stage 2: held-out LAION-C intensity 1 (RTX 5080)", ""]
    if v["verdict"] == "BLOCKED":
        L += ["**BLOCKED**", ""] + [f"- {m}" for m in missing]
    else:
        L += ["| rule | comparison | mean [CI95] wins | threshold | ok |", "|---|---|---|---|---|",
              f"| D1 | T-M1-FCS - PACE, dH | {fmt(s['D1'])} | >= +0.30, CI lo > 0, >= 24/36 | {ok['D1']} |",
              f"| D2 | T-M1-FCS - T-M1, dH | {fmt(s['D2'])} | >= 0 | {ok['D2']} |",
              f"| D3 | near-OOD T-M1-FCS - T-M1, dAUROC | {fmt(s['D3_near_auroc'])} | > 0 | {ok['D3']} |",
              f"| desc | far-OOD T-M1-FCS - T-M1, dAUROC | {fmt(s['desc_far_auroc'])} | | |",
              f"| desc | T-M1-FCS - T-M1-FCDIAG, dAUROC | {fmt(s['desc_diag_auroc'])} | | |",
              f"| desc | T-M1 - PACE, dH | {fmt(s['desc_TM1_PACE'])} | | |", ""]
        L += arm_table(rows, "LAION-C int 1, seeds 1-3") + stream_table(rows, "LAION-C int 1")
    L += [f"## Stage 2: **{v['verdict']}**", ""]
    (OUT / "STAGE2.md").write_text("\n".join(L))
    print(v["verdict"]); return v["verdict"]


def selftest3060():
    """3060 port check: T, PACE and T-FCS (class arm PO_LR) must equal PILOT_TRIADE_FC rows T, PACE, FC-30k exactly."""
    assert CLS_ARM == "PO_LR", "set SM15_CLASS_ARM=PO_LR for the 3060 self-test"
    src = source(); assert src[0] == SRC_SHA, src[0]
    log = REPO / "research_integration/strong_method/logs"
    ref = {}
    for f in log.glob("pilot_triade_fc_*_s*.json"):
        for q in json.load(open(f))["rows"]:
            ref[(q["bench"], q["seed"], q["stream"], q["domain"], q["arm"])] = q
    base = {"imagenet_c": {"runs": Path("E:/DOCO_SM/runs"), "dino": Path("E:/DOCO_DB_3060/dinov2_l14_lc/imagenet_c"),
                           "tags": {1: "main", 2: "seed2", 3: "seed3"},
                           "corr": ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
                                    "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]},
            "laion_c": {"runs": Path("E:/DOCO_SM/runs"), "dino": Path("E:/DOCO_DB_3060/dinov2_l14_lc/laion_c"),
                        "tags": {1: "L_main", 2: "seed2_laion", 3: "seed3_laion"},
                        "corr": ["mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"]}}
    worst = {"exact": 0.0, "fc": 0.0}
    for bn, st, sd, nd in (("imagenet_c", "ssb_hard", 2, 4), ("laion_c", "inaturalist", 1, 6)):
        rows, why = stream(bn, base[bn], st, sd, src, nd); assert rows, why
        for r in rows:
            for mine, theirs, kind in (("T", "T", "exact"), ("PACE", "PACE", "exact"), ("T-FCS", "FC-30k", "fc"), ("T-M1-FCS", "FC-30k", "fc")):
                q = ref[(bn, sd, st, r["domain"], theirs)]
                for m in ("acc", "auroc", "h"):
                    worst[kind] = max(worst[kind], abs(r[f"{mine}|{m}"] - q[m]))
        print(f"{bn} {st} s{sd}: {len(rows)} domains, labels {rows[0]['labels_ok_stream']}, FC {rows[0]['fc_ms_per_batch']:.1f} ms/batch")
    ok = worst["exact"] <= 1e-9 and worst["fc"] <= 1e-4  # FC: eigh round-off flips single AUROC pairs (1 pair = 4.0e-6 points)
    print(f"max |d| vs PILOT_TRIADE_FC: T/PACE {worst['exact']:.2e} (<= 1e-9), FC arms {worst['fc']:.2e} (<= 1e-4) -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    {"selftest3060": selftest3060, "stage1": stage1, "stage2": stage2}[sys.argv[1]]()

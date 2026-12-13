"""PILOT_TRIADE_LP (frozen spec: strong_method/PILOT_TRIADE_LP.md). Causal label propagation for TRIADE. CPU, 3060 logits.

Run from the repo root (C:\\Users\\s2\\cl try\\DOCO):
  python -B -m research_integration.strong_method.diag.pilot_triade_lp smoke            # 2 domains: does it run, gate G0
  python -B -m research_integration.strong_method.diag.pilot_triade_lp dev              # stage D: pick the config on Places s1
  python -B -m research_integration.strong_method.diag.pilot_triade_lp job imagenet_c 1 # stage C worker (one bench, one seed)
  python -B -m research_integration.strong_method.diag.pilot_triade_lp report           # stage C verdict (markdown)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK

REPO = Path(__file__).resolve().parents[3]
LOG = REPO / "research_integration/strong_method/logs"
RUNS = Path("E:/DOCO_SM/runs")                       # 3060 harness outputs (PO_LR = branch V, PO_LR_ALL = branch A)
DINO = Path("E:/DOCO_DB_3060/dinov2_l14_lc")         # frozen DINOv2-L logits
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
TEST = ["textures", "inaturalist", "sun", "ssb_hard", "ninco"]
NEAR = ["ssb_hard", "ninco"]
TAG = {("imagenet_c", 1): "main", ("imagenet_c", 2): "seed2", ("imagenet_c", 3): "seed3",
       ("laion_c", 1): "L_main", ("laion_c", 2): "seed2_laion", ("laion_c", 3): "seed3_laion"}
GRID = [("vit", 0.5), ("vit", 0.9), ("dino", 0.5), ("dino", 0.9)]   # fixed in the spec
MEM, KNN, BS = 448, 10, 64                                           # fixed in the spec
DEV_FILE = LOG / "pilot_triade_lp_dev.json"


# ---------------------------------------------------------------- the operator
def softmax(l):
    l = l - l.max(1, keepdims=True); e = np.exp(l); return e / e.sum(1, keepdims=True)


class CausalLP:
    """Graph over (memory of recent samples + current batch); propagate class probs Y0 and unknown score s0.
    Memory rows keep their ORIGINAL Y0/s0 (no feedback). Only current-batch rows are returned."""

    def __init__(self, alpha):
        self.a = alpha
        self.h = self.y = self.s = None   # memory

    def __call__(self, h, Y0, s0):
        F_cls, F_s = np.empty_like(Y0), np.empty_like(s0)
        for i in range(0, len(h), BS):
            hb, yb, sb = h[i:i + BS], Y0[i:i + BS], s0[i:i + BS]
            H = hb if self.h is None else np.vstack([self.h, hb])
            Y = yb if self.y is None else np.vstack([self.y, yb])
            S = sb if self.s is None else np.concatenate([self.s, sb])
            n = len(H)
            C = H @ H.T; np.fill_diagonal(C, -np.inf)                    # cosine (h is L2-normalised), no self-loops
            k = min(KNN, n - 1)
            idx = np.argpartition(-C, k, axis=1)[:, :k]                   # k nearest neighbours per row
            W = np.zeros((n, n)); r = np.arange(n)[:, None]
            W[r, idx] = np.maximum(C[r, idx], 0.0)
            W = (W + W.T) / 2                                              # symmetric graph
            d = W.sum(1) + 1e-12
            A = W / np.sqrt(d[:, None] * d[None, :])                       # D^-1/2 W D^-1/2
            RHS = np.hstack([Y, S[:, None]])
            Fm = (1 - self.a) * np.linalg.solve(np.eye(n) - self.a * A, RHS)   # Zhou et al. 2003, exact solution
            F_cls[i:i + BS], F_s[i:i + BS] = Fm[-len(hb):, :-1], Fm[-len(hb):, -1]
            self.h, self.y, self.s = H[-MEM:], Y[-MEM:], S[-MEM:]          # slide the memory window
        return F_cls, F_s


def node_feature(kind, KV, Ld):
    if kind == "vit":
        f = (KV - FK.B) @ FK.PINV.T - FK.MU_SRC                             # recovered ViT feature, source-centred
    else:
        f = np.sqrt(softmax(Ld.astype(np.float64)))                         # Hellinger embedding of DINOv2
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- one stream
def run_stream(bench, seed, st, configs, max_domains=None):
    tag = TAG[(bench, seed)]
    kV, kA = FK.K2(), FK.K2()                                               # continual K2 states (as in TRIADE)
    zT, zP = (RunningZ(), RunningZ()), (RunningZ(), RunningZ())
    lps = {c: CausalLP(c[1]) for c in configs}
    keys = sorted(p.name for p in (RUNS / tag / st / "PO_LR").iterdir() if p.is_dir())[:max_domains]
    rows, t_op, n_b = [], 0.0, 0
    for k in keys:
        zV = np.load(RUNS / tag / st / "PO_LR" / k / "outputs.npz")
        zA = np.load(RUNS / tag / st / "PO_LR_ALL" / k / "outputs.npz")
        dz = np.load(DINO / bench / st / f"{k}.npz")
        y = zV["labels"]
        assert np.array_equal(zA["labels"], y) and np.array_equal(dz["labels"], y), (bench, seed, st, k)
        kn = y >= 0                                                         # known = label >= 0, unknown = -1
        KV, KA, Ld = kV(zV["logits"]), kA(zA["logits"]), dz["logits"]
        fused = (logsm(KV) + logsm(Ld)) / 2                                 # TRIADE class branch
        ed = lse(Ld)
        s0 = zT[0](lse(KA)) + zT[1](ed)                                     # TRIADE unknown score
        sP = zP[0](lse(KV)) + zP[1](ed)                                     # PACE score
        Y0 = softmax(fused)

        def met(cls, s):
            a = float((cls.argmax(1)[kn] == y[kn]).mean()); u = float(roc_auc_score(kn, s))
            return 100 * a, 100 * u, 100 * hm(a, u)

        r = {"bench": bench, "seed": seed, "stream": st, "domain": k}
        r["T"] = met(Y0, s0); r["PACE"] = met(Y0, sP)
        for c in configs:
            t = time.perf_counter()
            Fc, Fs = lps[c](node_feature(c[0], KV, Ld), Y0, s0)
            t_op += time.perf_counter() - t; n_b += -(-len(y) // BS)
            name = f"{c[0]}-{c[1]}"
            r[f"T-LP|{name}"] = met(Fc, Fs); r[f"T-LPc|{name}"] = met(Fc, s0); r[f"T-LPs|{name}"] = met(Y0, Fs)
        rows.append(r)
        print(f"  {bench} s{seed} {st} {k}: T H {r['T'][2]:.2f}", file=sys.stderr, flush=True)
    return rows, 1000 * t_op / max(n_b, 1)


def gate_g0(rows):
    ref = {}
    for f in LOG.glob("pilot_triade_fc_imagenet_c_s1.json"):
        for q in json.load(open(f))["rows"]:
            if q["arm"] in ("T", "PACE"):
                ref[(q["stream"], q["domain"], q["arm"])] = q
    d = max(abs(r[a][i] - ref[(r["stream"], r["domain"], a)][m]) for r in rows for a in ("T", "PACE")
            for i, m in enumerate(("acc", "auroc", "h")))
    return d


# ---------------------------------------------------------------- modes
def smoke():
    t = time.time()
    rows, ms = run_stream("imagenet_c", 1, "places365", [GRID[0]], max_domains=2)
    d = gate_g0(rows)
    print(f"G0: T/PACE vs PILOT_TRIADE_FC max |d| = {d:.1e} -> {'PASS' if d <= 1e-9 else 'FAIL'}")
    print(f"operator {ms:.1f} ms/batch, wall {time.time() - t:.0f} s for 2 domains")


def dev():
    rows, ms = run_stream("imagenet_c", 1, "places365", GRID)
    d = gate_g0(rows)
    print(f"G0: max |d| = {d:.1e} -> {'PASS' if d <= 1e-9 else 'FAIL'}\n")
    if d > 1e-9:
        print("BLOCKED"); return
    m = lambda key, i: float(np.mean([r[key][i] for r in rows]))  # noqa: E731
    print("| config | T-LP ACC | T-LP AUROC | T-LP H | dH vs T | T-LPc H | T-LPs H |")
    print("|---|---|---|---|---|---|---|")
    print(f"| T (base) | {m('T', 0):.2f} | {m('T', 1):.2f} | {m('T', 2):.2f} | | | |")
    res = {}
    for c in GRID:
        n = f"{c[0]}-{c[1]}"; res[n] = m(f"T-LP|{n}", 2)
        print(f"| {n} | {m(f'T-LP|{n}', 0):.2f} | {m(f'T-LP|{n}', 1):.2f} | {res[n]:.2f} | {res[n] - m('T', 2):+.2f} | "
              f"{m(f'T-LPc|{n}', 2):.2f} | {m(f'T-LPs|{n}', 2):.2f} |")
    best = max(res.values())
    pick = sorted([c for c in GRID if res[f'{c[0]}-{c[1]}'] >= best - 0.01], key=lambda c: c[1])[0]  # tie -> smaller a
    out = {"feature": pick[0], "alpha": pick[1], "dev_H": res, "dev_T_H": m("T", 2), "ms_per_batch": ms}
    DEV_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nChosen (rule: highest T-LP H, tie -> smaller alpha): feature={pick[0]}, alpha={pick[1]}")
    print(f"Written {DEV_FILE.relative_to(REPO)} -> commit it before stage C (git add -f ... ; git commit).")


def frozen_config():
    if not DEV_FILE.is_file():
        sys.exit("Run `dev` first.")
    rel = str(DEV_FILE.relative_to(REPO)).replace("\\", "/")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=REPO, capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=REPO).returncode != 0
    if not tracked or dirty:
        sys.exit(f"{rel} is not committed (or changed since). Freeze it first: git add -f {rel} ; git commit -m ...")
    c = json.loads(DEV_FILE.read_text())
    return (c["feature"], c["alpha"])


def job(bench, seed):
    cfg = frozen_config(); rows, ms_all = [], []
    for st in ST:
        r, ms = run_stream(bench, seed, st, [cfg]); rows += r; ms_all.append(ms)
    n = f"{cfg[0]}-{cfg[1]}"
    for r in rows:
        r["T-LP"], r["T-LPc"], r["T-LPs"] = r.pop(f"T-LP|{n}"), r.pop(f"T-LPc|{n}"), r.pop(f"T-LPs|{n}")
    (LOG / f"pilot_triade_lp_{bench}_s{seed}.json").write_text(json.dumps({"config": n, "ms_per_batch": float(np.mean(ms_all)),
                                                                          "rows": rows}))
    print(f"done {bench} s{seed}")


def boot_ci(d, cl, B=10000):
    rng = np.random.default_rng(0); u = sorted(set(cl)); g = [d[np.array(cl) == c] for c in u]
    ms = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(B)]
    return np.percentile(ms, [2.5, 97.5])


def report():
    rows = []
    for f in sorted(LOG.glob("pilot_triade_lp_*_s*.json")):
        rows += json.load(open(f))["rows"]
    ARMS = ["PACE", "T", "T-LPc", "T-LPs", "T-LP"]
    P = print
    P(f"# PILOT_TRIADE_LP, stage C (config {json.loads(DEV_FILE.read_text())['feature']}, alpha {json.loads(DEV_FILE.read_text())['alpha']})\n")

    def paired(bench, streams, a, b, i=2):
        x = [r for r in rows if r["bench"] == bench and r["stream"] in streams]
        d = np.array([r[a][i] - r[b][i] for r in x]); cl = [f"{r['stream']}|{r['seed']}" for r in x]
        unit = {}
        for r, v in zip(x, d):
            unit.setdefault((r["stream"], r["domain"]), []).append(v)
        u = np.array([np.mean(v) for v in unit.values()]); lo, hi = boot_ci(d, cl)
        return dict(m=float(u.mean()), lo=float(lo), hi=float(hi), w=int((u > 0).sum()), n=len(u))

    P("| comparison | set | mean dH [CI95] | wins | mean dAUROC |"); P("|---|---|---|---|---|")
    R = {}
    for name, bench, streams in (("IN-C", "imagenet_c", TEST), ("LAION", "laion_c", ST)):
        for a, b in (("T-LP", "T"), ("T-LP", "PACE"), ("T-LPc", "T"), ("T-LPs", "T"), ("T", "PACE")):
            p = paired(bench, streams, a, b); pa = paired(bench, streams, a, b, 1); R[(name, a, b)] = p
            P(f"| {a} - {b} | {name} | {p['m']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] | {p['w']}/{p['n']} | {pa['m']:+.2f} |")
    P("\n## Per stream (seed mean): T-LP - T and T-LPs - T, dAUROC / dH\n")
    P("| bench | stream | T H | T-LP - T | T-LPs - T | T-LPc - T (dACC) |"); P("|---|---|---|---|---|---|")
    for bench in ("imagenet_c", "laion_c"):
        for st in ST:
            x = [r for r in rows if r["bench"] == bench and r["stream"] == st]
            f = lambda a: f"{np.mean([r[a][1] - r['T'][1] for r in x]):+.2f} / {np.mean([r[a][2] - r['T'][2] for r in x]):+.2f}"  # noqa: E731
            P(f"| {bench} | {st}{' (near)' if st in NEAR else ''} | {np.mean([r['T'][2] for r in x]):.2f} | {f('T-LP')} | "
              f"{f('T-LPs')} | {np.mean([r['T-LPc'][0] - r['T'][0] for r in x]):+.2f} |")
    P("\n## Means per arm (ACC / AUROC / H)\n")
    for name, bench, streams in (("IN-C 5 streams", "imagenet_c", TEST), ("LAION-C", "laion_c", ST)):
        x = [r for r in rows if r["bench"] == bench and r["stream"] in streams]
        P(f"- {name}: " + "; ".join(f"{a} " + "/".join(f"{np.mean([r[a][i] for r in x]):.2f}" for i in range(3)) for a in ARMS))
    c1 = R[("IN-C", "T-LP", "T")]; c2 = R[("IN-C", "T-LP", "PACE")]; l1 = R[("LAION", "T-LP", "T")]; l2 = R[("LAION", "T-LP", "PACE")]
    C1 = c1["m"] >= 0.50 and c1["lo"] > 0 and c1["w"] >= 45; C2 = c2["m"] >= 0.30; C3 = l1["m"] >= 0 and l2["m"] >= 0.30
    P(f"\n## Verdict\n- C1 IN-C T-LP - T {c1['m']:+.3f}, CI lo {c1['lo']:+.3f}, wins {c1['w']}/75: {'pass' if C1 else 'fail'}")
    P(f"- C2 IN-C T-LP - PACE {c2['m']:+.3f} (>= +0.30): {'pass' if C2 else 'fail'}")
    P(f"- C3 LAION T-LP - T {l1['m']:+.3f} (>= 0), T-LP - PACE {l2['m']:+.3f} (>= +0.30): {'pass' if C3 else 'fail'}")
    P(f"\n**{'GO' if C1 and C2 and C3 else 'NO-GO'}**")


if __name__ == "__main__":
    {"smoke": smoke, "dev": dev, "report": report}.get(sys.argv[1], lambda: job(sys.argv[2], int(sys.argv[3])))()

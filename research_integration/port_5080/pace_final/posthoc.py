"""PACE final stage 2 (CPU, read-only): every post-hoc arm from stored logits (PART5 section 3; frozen_config.yaml).

K2 and fusion never feed back into routing/loss/optimizer (implementation_audit.md E0.1), so E1 (M1-M7), E2 (A000-A111),
E4 (P0-P7), E6 (mechanism), E9 (rho / eps / alpha), E11 (C0-C5), E12 (U00-U11 + variants) are computed from the stored
A0 / PO_LR / PO_LR_ALL logits, the PO_LR routing mask `used` and the frozen DINOv2-L lc logits.
One worker per (benchmark, stream, seed); K2 / RunningZ states continue over the domains of the stream (reset per stream-seed).
Output (local, $VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/_posthoc): one JSON per stream-seed with per-domain rows
{experiment, arm, acc, auroc, h, extra...}; predictions/ keeps per-sample scores before/after K2 (npz, not committed).
  python -B -m research_integration.port_5080.pace_final.posthoc [--jobs 8] [--only imagenet_c:places365:1]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.port_5080 import tables_part2 as T2
from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK

EXP = Path(os.environ["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS"
OUT = EXP / "_posthoc"
PRED = EXP / "predictions"
W, B, PINV = FK.W, FK.B, FK.PINV
SD_SRC, MU_SRC = FK.SD_SRC, FK.MU_SRC
ST = T2.ST
BENCH = {"imagenet_c": T2.BENCH["imagenet_c"], "laion_c": T2.BENCH["laion_c"]}


def feat(L):
    return (L.astype(np.float64) - B) @ PINV.T


def to_logit(f):
    return f @ W.T + B


class K2G:
    """Generalised K2 on reconstructed CLS features. rho 0.9 / eps 1e-6 / all samples / affine / lam 1 == final_tables_k2.K2.
    mode: affine | mean | std. pop(mask per batch) selects the moment population; N < 2 -> EMA not updated (first batch: all)."""

    def __init__(self, rho=0.9, eps=1e-6, mode="affine", lam=1.0):
        self.rho, self.eps, self.mode, self.lam = rho, eps, mode, lam
        self.mu = self.sd = None
        self.fallback = 0
        self.n_used = []

    def __call__(self, f, masks=None):
        out = np.empty_like(f)
        for j, i in enumerate(range(0, len(f), 64)):
            x = f[i:i + 64]
            sel = x if masks is None else x[masks[j]]
            if len(sel) < 2:
                self.fallback += 1
                if self.mu is None:
                    sel = x
            if len(sel) >= 2:
                mu, sd = sel.mean(0), sel.std(0) + self.eps
                if self.mu is None or self.rho == 0:
                    self.mu, self.sd = mu, sd
                else:
                    wn = round(1 - self.rho, 12)  # 0.1 exactly for rho 0.9, as final_tables_k2.K2
                    self.mu = self.rho * self.mu + wn * mu
                    self.sd = self.rho * self.sd + wn * sd
            self.n_used.append(len(sel))
            if self.mode == "affine":
                c = (x - self.mu) / self.sd * SD_SRC + MU_SRC
            elif self.mode == "mean":
                c = x - self.mu + MU_SRC
            else:  # std-only scaling about the target mean
                c = (x - self.mu) / self.sd * SD_SRC + self.mu
            out[i:i + 64] = c if self.lam == 1.0 else (1 - self.lam) * x + self.lam * c
        return out


def metr(cls, det, y, kn):
    acc = 100 * float((cls.argmax(1)[kn] == y[kn]).mean())
    u = 100 * float(roc_auc_score(kn, det))
    return {"acc": acc, "auroc": u, "h": 100 * hm(acc / 100, u / 100)}


def pair_transitions(s0, s1, kn):
    """Exact known-unknown pair counts: correct = known scored above unknown. O(N log N) with a Fenwick tree.
    Returns C->C, W->C, C->W, W->W, ties (pairs tied before or after)."""
    sk0, sk1, su0, su1 = s0[kn], s1[kn], s0[~kn], s1[~kn]
    nk, nu = len(sk0), len(su0)

    def dominated(a0, a1, b0, b1):
        # number of pairs (k, u) with b0_u < a0_k and b1_u < a1_k (strict both)
        r = np.searchsorted(np.unique(b1), b1, side="left") + 1
        ub = np.unique(b1)
        tree = np.zeros(len(ub) + 2, dtype=np.int64)
        ob, oa = np.argsort(b0, kind="mergesort"), np.argsort(a0, kind="mergesort")
        tot, p = 0, 0
        for k in oa:
            while p < len(ob) and b0[ob[p]] < a0[k]:
                i = r[ob[p]]
                while i < len(tree):
                    tree[i] += 1; i += i & -i
                p += 1
            q = np.searchsorted(ub, a1[k], side="left")  # ranks with b1 < a1_k
            i, s = int(q), 0
            while i > 0:
                s += tree[i]; i -= i & -i
            tot += s
        return tot

    cc = dominated(sk0, sk1, su0, su1)                          # before correct and after correct
    c0 = int(np.searchsorted(np.sort(su0), sk0, side="left").sum())  # before correct (strict)
    c1 = int(np.searchsorted(np.sort(su1), sk1, side="left").sum())  # after correct (strict)
    cw, wc = c0 - cc, c1 - cc
    t0 = int((np.searchsorted(np.sort(su0), sk0, side="right") - np.searchsorted(np.sort(su0), sk0, side="left")).sum())
    t1 = int((np.searchsorted(np.sort(su1), sk1, side="right") - np.searchsorted(np.sort(su1), sk1, side="left")).sum())
    ww = nk * nu - cc - cw - wc  # includes tied pairs
    return {"CC": int(cc), "WC": int(wc), "CW": int(cw), "WW": int(ww), "ties_before": t0, "ties_after": t1, "pairs": nk * nu}


def margin(L, y, kn):
    Lk, yk = L[kn].astype(np.float64), y[kn]
    t = Lk[np.arange(len(yk)), yk]
    o = Lk.copy(); o[np.arange(len(yk)), yk] = -np.inf
    return t - o.max(1)


def load(bench, st, seed, k):
    b = BENCH[bench]
    za, zf, za2 = T2.load_a0(b, st, seed, k), T2.load_run(b, st, seed, "PO_LR", k), T2.load_run(b, st, seed, "PO_LR_ALL", k)
    fd = b["dino"] / st / f"{k}.npz"
    if za is None or zf is None or za2 is None or not fd.is_file():
        raise FileNotFoundError(f"{bench} {st} s{seed} {k}")
    zd = np.load(fd)
    y = zf["labels"]
    for z in (za, za2, zd):
        assert np.array_equal(z["labels"], y)
    used0 = (za["native_routing_mask"] if "native_routing_mask" in za.files else za["used"]).astype(bool)
    return {"L0": za["logits"], "L1": zf["logits"], "L2": za2["logits"], "Ld": zd["logits"], "y": y, "used1": zf["used"].astype(bool),
            "used0": used0}


def run_stream(job):
    bench, st, seed = job
    t0 = time.perf_counter()
    b = BENCH[bench]
    keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    sidx = ST.index(st)
    # P5 rate q: mean routed-known fraction of the PO_LR run over the whole stream (documented: N matched in expectation)
    q = float(np.mean([T2.load_run(b, st, seed, "PO_LR", k)["used"].mean() for k in keys]))
    rng4, rng5 = np.random.default_rng(1000 * seed + sidx), np.random.default_rng(1000 * seed + sidx + 500)
    K = {  # all K2 variants, continual over the stream
        "k0": K2G(), "k1": K2G(), "k2": K2G(),
        **{f"P{i}": K2G() for i in range(2, 8)},
        "C1": K2G(mode="mean"), "C2": K2G(mode="std"), "C3": K2G(rho=0.0),
        **{f"C5_{l}": K2G(lam=l) for l in (0.25, 0.5, 0.75)},
        **{f"rho_{r}": K2G(rho=r) for r in (0.0, 0.5, 0.7, 0.95, 0.99)},
        **{f"eps_{e}": K2G(eps=e) for e in (1e-7, 1e-5)},
        **{f"rhoP_{r}": K2G(rho=r) for r in (0.0, 0.5, 0.7, 0.95, 0.99)}, **{f"epsP_{e}": K2G(eps=e) for e in (1e-7, 1e-5)},
    }
    Z = {}

    def z(name, s):
        if name not in Z:
            Z[name] = RunningZ()
        return Z[name](s)

    rows, diag = [], []
    PRED.mkdir(parents=True, exist_ok=True)
    for di, k in enumerate(keys):
        d = load(bench, st, seed, k)
        y, kn = d["y"], d["y"] >= 0
        nb = len(y) // 64
        L0, L1, L2, Ld = d["L0"], d["L1"], d["L2"], d["Ld"]
        f0, f1, f2 = feat(L0), feat(L1), feat(L2)
        K0, K1, K2a = to_logit(K["k0"](f0)), to_logit(K["k1"](f1)), to_logit(K["k2"](f2))
        lpd, ed = logsm(Ld), lse(Ld)
        R = {}

        def add(exp, arm, cls, det, **extra):
            R[(exp, arm)] = {**metr(cls, det, y, kn), **extra}

        # ---- E1 / E2 (names as tables_part2 for the parity gate)
        add("E2", "A000", logsm(L0), lse(L0)); add("E2", "A100", logsm(L1), lse(L1))
        add("E2", "A010", logsm(K0), lse(K0)); add("E2", "A110", logsm(K1), lse(K1))
        add("E2", "A001", (logsm(L0) + lpd) / 2, z("A001v", lse(L0)) + z("A001d", ed))
        add("E2", "A101", (logsm(L1) + lpd) / 2, z("A101v", lse(L1)) + z("A101d", ed))
        add("E2", "A011", (logsm(K0) + lpd) / 2, z("A011v", lse(K0)) + z("A011d", ed))
        add("E2", "A111", (logsm(K1) + lpd) / 2, z("A111v", lse(K1)) + z("A111d", ed))
        add("E1", "M3", lpd, ed)
        add("E1", "TRIADE", logsm(L1), lse(L2)); add("E1", "TRIADE+K2", logsm(K1), lse(K2a))
        add("E1", "M6", (logsm(L1) + lpd) / 2, z("M6v", lse(L2)) + z("M6d", ed))
        add("E1", "M7", (logsm(K1) + lpd) / 2, z("M7v", lse(K2a)) + z("M7d", ed))
        # ---- E4 populations (F = PO_LR, DINO off); masks per batch
        u1 = d["used1"].reshape(nb, 64)
        masks = {"P2": list(u1), "P3": list(~u1), "P6": list(kn.reshape(nb, 64)), "P7": list((~kn).reshape(nb, 64))}
        m4 = []
        for j in range(nb):
            m = np.zeros(64, bool); m[rng4.choice(64, int(u1[j].sum()), replace=False)] = True; m4.append(m)
        masks["P4"] = m4
        masks["P5"] = list(rng5.random((nb, 64)) < q)
        add("E4", "P0", logsm(L1), lse(L1)); R[("E4", "P1")] = dict(R[("E2", "A110")])
        for p in ("P2", "P3", "P4", "P5", "P6", "P7"):
            n0, fb0 = len(K[p].n_used), K[p].fallback
            Kp = to_logit(K[p](f1, masks[p]))
            mk = np.concatenate(masks[p])
            add("E4", p, logsm(Kp), lse(Kp), n_eff=float(np.mean(K[p].n_used[n0:])), fallback_batches=K[p].fallback - fb0,
                contamination=float((~kn[mk]).mean()) if mk.any() else float("nan"))
        R[("E4", "P1")].update(n_eff=64.0, fallback_batches=0, contamination=float((~kn).mean()))
        # ---- E11 alternatives (F, DINO off)
        R[("E11", "C0")] = dict(R[("E4", "P0")]); R[("E11", "C4")] = dict(R[("E2", "A110")])
        for c in ("C1", "C2", "C3"):
            Kc = to_logit(K[c](f1)); add("E11", c, logsm(Kc), lse(Kc))
        for l in (0.25, 0.5, 0.75):
            Kc = to_logit(K[f"C5_{l}"](f1)); add("E11", f"C5_lam{l}", logsm(Kc), lse(Kc))
        R[("E11", "C5_lam1.0")] = dict(R[("E2", "A110")])
        # ---- E9 rho / eps on F+K2 and on PACE (separate K2 states per configuration)
        for r in (0.0, 0.5, 0.7, 0.95, 0.99):
            Kr = to_logit(K[f"rho_{r}"](f1)); add("E9", f"F+K2|rho{r}", logsm(Kr), lse(Kr))
            KrP = to_logit(K[f"rhoP_{r}"](f1)); add("E9", f"PACE|rho{r}", (logsm(KrP) + lpd) / 2, z(f"PACErho{r}v", lse(KrP)) + z(f"PACErho{r}d", ed))
        R[("E9", "F+K2|rho0.9")] = dict(R[("E2", "A110")]); R[("E9", "PACE|rho0.9")] = dict(R[("E2", "A111")])
        for e in (1e-7, 1e-5):
            Ke = to_logit(K[f"eps_{e}"](f1)); add("E9", f"F+K2|eps{e:g}", logsm(Ke), lse(Ke))
            KeP = to_logit(K[f"epsP_{e}"](f1)); add("E9", f"PACE|eps{e:g}", (logsm(KeP) + lpd) / 2, z(f"PACEeps{e}v", lse(KeP)) + z(f"PACEeps{e}d", ed))
        R[("E9", "F+K2|eps1e-06")] = dict(R[("E2", "A110")]); R[("E9", "PACE|eps1e-06")] = dict(R[("E2", "A111")])
        zv, zd_ = z("A111v_alpha", lse(K1)), z("A111d_alpha", ed)  # same normalisation as the default (replay)
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            add("E9", f"PACE|alpha_cls{a}", a * logsm(K1) + (1 - a) * lpd, zv + zd_)
            add("E9", f"PACE|alpha_det{a}", (logsm(K1) + lpd) / 2, a * zv + (1 - a) * zd_)
        # ---- E12 fusion ablation (F+K2 on)
        R[("E12", "U00")] = dict(R[("E2", "A110")]); R[("E12", "U11")] = dict(R[("E2", "A111")])
        add("E12", "U10", (logsm(K1) + lpd) / 2, lse(K1)); add("E12", "U01", logsm(K1), zv + zd_)
        add("E12", "U11|cls_rawlogit", (K1 + Ld.astype(np.float64)) / 2, zv + zd_)
        pk, pdn = np.exp(logsm(K1)), np.exp(lpd)
        add("E12", "U11|cls_prob", (pk + pdn) / 2, zv + zd_)
        add("E12", "U11|det_raw", (logsm(K1) + lpd) / 2, (lse(K1) + ed) / 2)
        pv, pdd = logsm(K1).argmax(1)[kn] == y[kn], lpd.argmax(1)[kn] == y[kn]
        pf = ((logsm(K1) + lpd) / 2).argmax(1)[kn] == y[kn]
        R[("E12", "U11")].update(only_vit=float((pv & ~pdd).mean()), only_dino=float((~pv & pdd).mean()), both=float((pv & pdd).mean()),
                                 neither=float((~pv & ~pdd).mean()), fused_when_only_vit=float(pf[pv & ~pdd].mean()) if (pv & ~pdd).any() else float("nan"),
                                 fused_when_only_dino=float(pf[~pv & pdd].mean()) if (~pv & pdd).any() else float("nan"))
        # ---- E6 mechanism (F -> F+K2, same prompt state)
        g = {}
        fb = f1.reshape(nb, 64, -1)
        mu_b, sd_b = fb.mean(1), fb.std(1)
        dd = np.sqrt(f1.shape[1])
        g["D_mu_target_src"] = float(np.mean(np.linalg.norm(mu_b - MU_SRC, axis=1)) / dd)
        g["D_sigma_target_src"] = float(np.mean(np.linalg.norm(sd_b - SD_SRC, axis=1)) / dd)
        fk = feat(K1)
        g["feature_change_norm"] = float(np.mean(np.linalg.norm(fk - f1, axis=1)))
        g["A_mean"], g["c_norm"] = float(np.mean(SD_SRC / K["k1"].sd)), float(np.linalg.norm(MU_SRC - K["k1"].mu * SD_SRC / K["k1"].sd))
        knb = kn.reshape(nb, 64)
        mk_ = np.array([fb[j][knb[j]].mean(0) for j in range(nb)])
        g["mu_mix_minus_mu_known"] = float(np.mean(np.linalg.norm(mu_b - mk_, axis=1)) / dd)
        g["unknown_ratio"] = float((~kn).mean())
        g["D_mu_known_src"] = float(np.mean(np.linalg.norm(mk_ - MU_SRC, axis=1)) / dd)
        m0, m1 = margin(L1, y, kn), margin(K1, y, kn)
        c0, c1 = m0 > 0, m1 > 0
        g.update(CC=int((c0 & c1).sum()), WC=int((~c0 & c1).sum()), CW=int((c0 & ~c1).sum()), WW=int((~c0 & ~c1).sum()),
                 dmargin_mean=float((m1 - m0).mean()), dacc=R[("E2", "A110")]["acc"] - R[("E2", "A100")]["acc"])
        g["pairs_F_to_FK2"] = pair_transitions(lse(L1), lse(K1), kn)
        g["pairs_DOCO_to_DOCOK2"] = pair_transitions(lse(L0), lse(K0), kn)
        g["dauroc"] = R[("E2", "A110")]["auroc"] - R[("E2", "A100")]["auroc"]
        # per-sample store: same samples, same prompt state, before/after K2
        np.savez_compressed(PRED / f"{bench}__{st}__s{seed}__{k}.npz", y=y.astype(np.int16), used=d["used1"],
                            lse_F=lse(L1).astype(np.float32), lse_FK2=lse(K1).astype(np.float32), pred_F=L1.argmax(1).astype(np.int16),
                            pred_FK2=K1.argmax(1).astype(np.int16), margin_F=m0.astype(np.float32), margin_FK2=m1.astype(np.float32),
                            pred_DINO=Ld.argmax(1).astype(np.int16), lse_DINO=ed.astype(np.float32))
        for (e, a), v in R.items():
            rows.append({"benchmark": bench, "stream": st, "seed": seed, "domain_index": di, "domain": k[3:], "experiment": e, "arm": a, **v})
        diag.append({"benchmark": bench, "stream": st, "seed": seed, "domain_index": di, "domain": k[3:], **g})
    res = {"job": [bench, st, seed], "rows": rows, "diag": diag, "p5_q": q, "seconds": time.perf_counter() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{bench}__{st}__s{seed}.json").write_text(json.dumps(res, default=float))
    return f"{bench} {st} s{seed} {res['seconds']:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--only")
    a = ap.parse_args()
    jobs = [(bn, st, sd) for bn in BENCH for st in ST for sd in (1, 2, 3)]
    if a.only:
        bn, st, sd = a.only.split(":"); jobs = [(bn, st, int(sd))]
    jobs = [j for j in jobs if not (OUT / f"{j[0]}__{j[1]}__s{j[2]}.json").is_file()]
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    with ProcessPoolExecutor(a.jobs) as ex:
        for m in ex.map(run_stream, jobs):
            print(m, flush=True)


if __name__ == "__main__":
    main()

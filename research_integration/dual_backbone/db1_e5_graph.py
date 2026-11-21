"""DB1-DEV stage E5 (CPU; PROTOCOL_DB1_DEV.md Amendments D3, D3a). Labels only for evaluation and audit.

Online target memory over frozen DINOv2-L/14 CLS features (cached by E4), strictly causal:
  memory = FIFO of the last M samples of *earlier* batches (carried across domains) that the D1 detector (ZRUN of base
  energy + candidate energy) flagged as known (z > 0); stores feature, LOGP-fused probability, its hard pseudo-label,
  and (AUDIT ONLY, never used by any prediction) the true label.
Classifiers, each fused as LOGP + beta * log p_x, beta in BETAS:
  GRAPH  softmax(sim/tau)-weighted mean of the K neighbours' soft fused probabilities (label propagation);
  MAJ    unweighted majority vote of the K neighbours' hard pseudo-labels (simple kNN baseline);
  PROTO  cosine to per-class prototypes = mean memory feature per hard pseudo-label (T3A-style baseline);
  ORACLE same neighbours as GRAPH but their TRUE labels (diagnostic ceiling of the geometry; not a method).
Detection: TKNN (k-th similarity to known-memory), PROTO (max prototype cosine), DIS (-JS between branches), and
ZRUN combinations with the D1 rule ZRUN_E.
Audit: both-wrong rescue rate and LOGP-correct harm rate per classifier; neighbour true-label purity (geometry) vs
neighbour pseudo-label accuracy (label contamination), on all known queries and on both-wrong queries; memory
unknown fraction; how often unknown queries find unknown neighbours; DIS failure modes; per-domain deltas.
  CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_e5_graph --streams places365 ssb_hard
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.db1_e1_fusion import B, CORR, OUT, P1, RUNS, RunningZ, h, logsm, lse

CAND = "dinov2_l14_lc"
FEAT = OUT / "E4_dinov2_l14"
M = 4096
K = 10
TAU = 0.05
BETAS = (0.5, 1.0, 2.0)
CLFS = ("GRAPH", "MAJ", "PROTO", "ORACLE")
EPS = 1e-6


def js(lpa, lpb):
    pa, pb = np.exp(lpa), np.exp(lpb)
    lm = np.log((pa + pb) / 2 + 1e-300)
    return 0.5 * ((pa * (lpa - lm)).sum(1) + (pb * (lpb - lm)).sum(1))


class Memory:
    def __init__(self, dim, ncls):
        self.F = np.zeros((M, dim), np.float32)
        self.P = np.zeros((M, ncls), np.float32)
        self.yhat = np.zeros(M, np.int64)
        self.ytrue = np.zeros(M, np.int64)        # audit only
        self.psum = np.zeros((ncls, dim), np.float64)
        self.pcnt = np.zeros(ncls, np.int64)
        self.n = 0
        self.ptr = 0

    def add(self, f, p, ytrue):
        yh = p.argmax(1)
        for i in range(len(f)):
            j = self.ptr
            if self.n == M:  # evict the oldest entry from the prototypes
                self.psum[self.yhat[j]] -= self.F[j]
                self.pcnt[self.yhat[j]] -= 1
            self.F[j], self.P[j], self.yhat[j], self.ytrue[j] = f[i], p[i], yh[i], ytrue[i]
            self.psum[yh[i]] += f[i]
            self.pcnt[yh[i]] += 1
            self.ptr = (j + 1) % M
            self.n = min(self.n + 1, M)


def run_domain(mem, f, lpb, lpc, zdet, y):
    """One domain, batch by batch. y is used only for the memory audit field and the ORACLE diagnostic."""
    n, C = lpb.shape
    lp0 = (lpb + lpc) / 2
    out = {c: np.full((n, C), np.nan, np.float32) for c in CLFS}
    tknn, proto_s = np.full(n, np.nan), np.full(n, np.nan)
    pur, pacc, nunk = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    ar = np.arange(K)
    for i in range(0, n, B):
        sl = slice(i, i + B)
        fb = f[sl]
        if mem.n >= K:
            Fm = mem.F[:mem.n]
            S = fb @ Fm.T
            idx = np.argpartition(S, -K, axis=1)[:, -K:]
            s = np.take_along_axis(S, idx, 1)
            w = np.exp((s - s.max(1, keepdims=True)) / TAU)
            w /= w.sum(1, keepdims=True)
            out["GRAPH"][sl] = np.einsum("bk,bkc->bc", w, mem.P[:mem.n][idx])
            yh, yt = mem.yhat[:mem.n][idx], mem.ytrue[:mem.n][idx]
            maj = np.zeros((len(fb), C), np.float32)
            np.add.at(maj, (np.repeat(np.arange(len(fb)), K), yh.ravel()), 1.0 / K)
            out["MAJ"][sl] = maj
            orc = np.zeros((len(fb), C), np.float32)
            rows = np.repeat(np.arange(len(fb)), K)
            ok = yt.ravel() >= 0
            np.add.at(orc, (rows[ok], yt.ravel()[ok]), w.ravel()[ok])
            out["ORACLE"][sl] = orc
            have = mem.pcnt > 0
            pr = (mem.psum / np.maximum(mem.pcnt, 1)[:, None]).astype(np.float32)
            pr /= np.linalg.norm(pr, axis=1, keepdims=True) + 1e-12
            cs = fb @ pr.T
            cs[:, ~have] = -np.inf
            ls = cs / TAU
            ls -= ls.max(1, keepdims=True)
            pp = np.exp(ls)
            out["PROTO"][sl] = pp / pp.sum(1, keepdims=True)
            tknn[sl] = s.min(1)
            proto_s[sl] = cs.max(1)
            yq = y[sl]
            pur[sl] = (yt == yq[:, None]).mean(1)                       # geometry: neighbours of the true class
            known_nb = yt >= 0
            pacc[sl] = np.where(known_nb.any(1), ((yh == yt) & known_nb).sum(1) / np.maximum(known_nb.sum(1), 1), np.nan)
            nunk[sl] = (yt < 0).mean(1)                                  # contamination seen by this query
        keep = zdet[sl] > 0
        p0 = np.exp(lp0[sl] - lp0[sl].max(1, keepdims=True))
        p0 /= p0.sum(1, keepdims=True)
        mem.add(fb[keep], p0[keep], y[sl][keep])
    return lp0, out, tknn, proto_s, pur, pacc, nunk


def stream(st, base):
    zs = {n: RunningZ() for n in ("eb", "ec", "eb2", "ec2", "t2", "eb3", "ec3", "d3", "eb4", "ec4", "p4", "eb5", "ec5", "t5", "d5")}
    mem = None
    rows = []
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        fz = np.load(FEAT / st / f"{k}.npz")
        y = fz["labels"]
        f = fz["feats"].astype(np.float32)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        Lc = np.load(OUT / CAND / st / f"{k}.npz")["logits"]
        z1 = np.load(P1 / st / "domains" / k / "samples.npz")
        assert np.array_equal(z1["labels"], y)
        if base == "DOCO":
            Lcls = Ldet = z1["logits"]
        else:
            Lcls = np.load(RUNS / st / "PO_LR" / k / "outputs.npz")["logits"]
            Ldet = np.load(RUNS / st / "PO_LR_ALL" / k / "outputs.npz")["logits"]
        if mem is None:
            mem = Memory(f.shape[1], Lc.shape[1])
        lpb, lpc = logsm(Lcls), logsm(Lc)
        eb, ec = lse(Ldet), lse(Lc)
        zdet = zs["eb"](eb) + zs["ec"](ec)
        lp0, out, tknn, proto_s, pur, pacc, nunk = run_domain(mem, f, lpb, lpc, zdet, y)
        kn = y >= 0
        has = ~np.isnan(tknn)
        okb, okc = lpb.argmax(1) == y, lpc.argmax(1) == y
        bw = kn & ~okb & ~okc & has
        ok0 = lp0.argmax(1) == y
        r = {"domain": k, "frac_graph": float(has.mean()), "acc_LOGP": float(ok0[kn].mean()),
             "n_both_wrong": int(bw.sum()), "rescue_LOGP": float(ok0[bw].mean()) if bw.any() else float("nan")}
        lc0 = kn & ok0 & has
        for cl in CLFS:
            px = np.nan_to_num(out[cl], nan=1.0)
            alone = np.where(has, px.argmax(1), lp0.argmax(1)) == y
            r[f"acc_{cl}_alone"] = float(alone[kn].mean())
            for b in BETAS:
                sc = np.where(has[:, None], lp0 + b * np.log(px + EPS), lp0)
                okx = sc.argmax(1) == y
                r[f"acc_{cl}_b{b}"] = float(okx[kn].mean())
                r[f"rescue_{cl}_b{b}"] = float(okx[bw].mean()) if bw.any() else float("nan")
                r[f"harm_{cl}_b{b}"] = float((~okx[lc0]).mean()) if lc0.any() else float("nan")
        g = kn & has
        r["purity_known"] = float(np.nanmean(pur[g])) if g.any() else float("nan")
        r["purity_both_wrong"] = float(np.nanmean(pur[bw])) if bw.any() else float("nan")
        r["nb_pseudo_acc_known"] = float(np.nanmean(pacc[g])) if g.any() else float("nan")
        r["nb_pseudo_acc_both_wrong"] = float(np.nanmean(pacc[bw])) if bw.any() else float("nan")
        r["nb_unknown_frac_knownq"] = float(np.nanmean(nunk[g])) if g.any() else float("nan")
        r["nb_unknown_frac_unknownq"] = float(np.nanmean(nunk[~kn & has])) if (~kn & has).any() else float("nan")
        mt = mem.ytrue[:mem.n]
        r["mem_unknown_frac"] = float((mt < 0).mean())
        r["mem_pseudo_acc_known"] = float((mem.yhat[:mem.n][mt >= 0] == mt[mt >= 0]).mean()) if (mt >= 0).any() else float("nan")
        same = lpb.argmax(1) == lpc.argmax(1)
        r["dis_unknown_agree"] = float(same[~kn].mean()) if (~kn).any() else float("nan")
        r["dis_known_disagree"] = float((~same[kn]).mean())
        fill = lambda v: np.where(has, v, np.nanmedian(v) if has.any() else 0.0)  # noqa: E731
        tk, ps, dis = fill(tknn), fill(proto_s), -js(lpb, lpc)
        det = {
            "ZRUN_E": zdet, "TKNN": tk, "PROTO": ps, "DIS": dis,
            "ZRUN_E_TKNN": zs["eb2"](eb) + zs["ec2"](ec) + zs["t2"](tk),
            "ZRUN_E_DIS": zs["eb3"](eb) + zs["ec3"](ec) + zs["d3"](dis),
            "ZRUN_E_PROTO": zs["eb4"](eb) + zs["ec4"](ec) + zs["p4"](ps),
            "ZRUN_E_TKNN_DIS": zs["eb5"](eb) + zs["ec5"](ec) + zs["t5"](tk) + zs["d5"](dis),
        }
        for n_, v in det.items():
            r[f"auc_{n_}"] = float(roc_auc_score(kn, v))
        rows.append(r)
    return rows


def mean(res, b, sts, key):
    return 100 * float(np.mean([np.nanmean([r[key] for r in res[f"{b}/{s}"]]) for s in sts]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    S = a.streams
    res = {f"{b}/{st}": stream(st, b) for b in ("VRDD", "DOCO") for st in S}
    dets = ["ZRUN_E", "TKNN", "PROTO", "DIS", "ZRUN_E_TKNN", "ZRUN_E_DIS", "ZRUN_E_PROTO", "ZRUN_E_TKNN_DIS"]
    print(f"E5 target memory (M={M}, K={K}, tau={TAU}); cand {CAND}; mean of 15 domains per stream; DEV = mean of streams")
    print("ORACLE uses true neighbour labels: diagnostic ceiling of the feature geometry, NOT a method.")
    for b in ("VRDD", "DOCO"):
        print(f"\n=== {b} + {CAND}")
        for st in S + ["DEV"]:
            sts = S if st == "DEV" else [st]
            m = lambda key: mean(res, b, sts, key)  # noqa: E731
            print(f"--- {st}: LOGP ACC {m('acc_LOGP'):.2f}; both-wrong rescued by LOGP {m('rescue_LOGP'):.1f}%")
            print("  classifier   alone | " + " | ".join(f"ACC b{x} rescue harm" for x in BETAS))
            for cl in CLFS:
                print(f"  {cl:8s} {m(f'acc_{cl}_alone'):8.2f} | " + " | ".join(
                    f"{m(f'acc_{cl}_b{x}'):6.2f} {m(f'rescue_{cl}_b{x}'):5.1f}% {m(f'harm_{cl}_b{x}'):4.1f}%" for x in BETAS))
            print("  AUROC " + ", ".join(f"{d} {m('auc_' + d):.2f}" for d in dets))
            print(f"  audit: nb purity (true class) known {m('purity_known'):.1f}% / both-wrong {m('purity_both_wrong'):.1f}%;"
                  f" nb pseudo-label acc known {m('nb_pseudo_acc_known'):.1f}% / both-wrong {m('nb_pseudo_acc_both_wrong'):.1f}%")
            print(f"         nb unknown frac: known queries {m('nb_unknown_frac_knownq'):.1f}%, unknown queries {m('nb_unknown_frac_unknownq'):.1f}%;"
                  f" memory unknown frac {m('mem_unknown_frac'):.1f}%, memory pseudo acc {m('mem_pseudo_acc_known'):.1f}%")
            print(f"         DIS: unknowns where branches agree {m('dis_unknown_agree'):.1f}%, knowns where they disagree {m('dis_known_disagree'):.1f}%")
            if st == "DEV":
                for ka in ["acc_LOGP"] + [f"acc_{cl}_b{x}" for cl in ("GRAPH", "MAJ", "PROTO") for x in BETAS]:
                    hs = {d: 100 * np.mean([np.mean([h(r[ka], r[f"auc_{d}"]) for r in res[f"{b}/{s}"]]) for s in S]) for d in ("ZRUN_E", "ZRUN_E_TKNN", "ZRUN_E_DIS", "ZRUN_E_PROTO", "ZRUN_E_TKNN_DIS")}
                    print(f"  H DEV {ka[4:]:12s} " + ", ".join(f"{d} {v:.2f}" for d, v in hs.items()))
        for st in S:
            d = [100 * (r["acc_GRAPH_b1.0"] - r["acc_LOGP"]) for r in res[f"{b}/{st}"]]
            print(f"  per-domain dACC GRAPH b1 - LOGP {st}: min {min(d):+.2f} max {max(d):+.2f} negative {sum(x < 0 for x in d)}/15 :: "
                  + " ".join(f"{x:+.1f}" for x in d))
    (OUT / "DB1_E5_RESULTS.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

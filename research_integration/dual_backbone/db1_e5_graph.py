"""DB1-DEV stage E5 (CPU, information + dev selection; PROTOCOL_DB1_DEV.md Amendment D3). Labels only for evaluation.

Online target-memory graph over frozen DINOv2-L/14 CLS features (cached by E4), strictly causal:
  memory = FIFO of the last M samples of *earlier* batches (across domains, continual) that the D1 detector (ZRUN of
  base energy + candidate energy) flagged as known (z > 0), storing feature and the LOGP-fused probability.
Classification (GRAPH): batch features -> top-k cosine neighbours in memory -> p_graph = softmax-weighted mean of their
  fused probabilities; final log-score = LOGP(base, cand) + beta * log p_graph.
Detection:
  TKNN = k-th cosine similarity to the *target* known-memory (E4 used a clean source bank; corrupted test features are
         far from it, hypothesis: a target bank follows the shift);
  DIS  = -JS divergence between base and candidate probabilities (two different models agree on knowns more often);
  combinations by causal running z-score with the D1 rule ZRUN_E.
Run for base VRDD (PO_LR / PO_LR_ALL) and DOCO (P1) so attribution is visible.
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


def js(lpa, lpb):
    pa, pb = np.exp(lpa), np.exp(lpb)
    pm = (pa + pb) / 2
    lm = np.log(pm + 1e-300)
    return 0.5 * ((pa * (lpa - lm)).sum(1) + (pb * (lpb - lm)).sum(1))


class Memory:
    def __init__(self, dim, ncls):
        self.F = np.zeros((M, dim), np.float32)
        self.P = np.zeros((M, ncls), np.float32)
        self.n = 0
        self.ptr = 0

    def add(self, f, p):
        for i in range(len(f)):
            self.F[self.ptr], self.P[self.ptr] = f[i], p[i]
            self.ptr = (self.ptr + 1) % M
            self.n = min(self.n + 1, M)

    def query(self, f):
        """Returns (p_graph or None, kth similarity or None) using only entries stored before this batch."""
        if self.n < K:
            return None, None
        S = f @ self.F[:self.n].T
        idx = np.argpartition(S, -K, axis=1)[:, -K:]
        s = np.take_along_axis(S, idx, 1)
        w = np.exp((s - s.max(1, keepdims=True)) / TAU)
        w /= w.sum(1, keepdims=True)
        pg = np.einsum("bk,bkc->bc", w, self.P[:self.n][idx])
        return pg, s.min(1)


def run_domain(mem, f, lpb, lpc, zdet):
    """One domain, batch by batch. f normalised features, lpb/lpc log-probs, zdet causal D1 score (z>0 = known)."""
    n = len(f)
    lp0 = (lpb + lpc) / 2
    pg_all = np.full((n, lp0.shape[1]), np.nan, np.float32)
    tknn = np.full(n, np.nan)
    for i in range(0, n, B):
        sl = slice(i, i + B)
        pg, kth = mem.query(f[sl])
        if pg is not None:
            pg_all[sl], tknn[sl] = pg, kth
        keep = zdet[sl] > 0
        p0 = np.exp(lp0[sl] - lp0[sl].max(1, keepdims=True))
        p0 /= p0.sum(1, keepdims=True)
        mem.add(f[sl][keep], p0[keep])
    return lp0, pg_all, tknn


def stream(st, base):
    zs = {n: RunningZ() for n in ("eb", "ec", "eb2", "ec2", "t2", "eb3", "ec3", "d3", "eb4", "ec4", "t4", "d4")}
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
        lp0, pg, tknn = run_domain(mem, f, lpb, lpc, zdet)
        kn = y >= 0
        has = ~np.isnan(tknn)
        tk = np.where(has, tknn, np.nanmedian(tknn) if has.any() else 0.0)
        dis = -js(lpb, lpc)
        r = {"domain": k, "frac_graph": float(has.mean())}
        r["acc_LOGP"] = float((lp0.argmax(1)[kn] == y[kn]).mean())
        for b in BETAS:
            sc = np.where(has[:, None], lp0 + b * np.log(np.nan_to_num(pg, nan=1.0) + 1e-12), lp0)
            r[f"acc_GRAPH_b{b}"] = float((sc.argmax(1)[kn] == y[kn]).mean())
        det = {
            "ZRUN_E": zdet,
            "TKNN": tk,
            "DIS": dis,
            "ZRUN_E_TKNN": zs["eb2"](eb) + zs["ec2"](ec) + zs["t2"](tk),
            "ZRUN_E_DIS": zs["eb3"](eb) + zs["ec3"](ec) + zs["d3"](dis),
            "ZRUN_E_TKNN_DIS": zs["eb4"](eb) + zs["ec4"](ec) + zs["t4"](tk) + zs["d4"](dis),
        }
        for n_, v in det.items():
            r[f"auc_{n_}"] = float(roc_auc_score(kn, v))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    res = {f"{b}/{st}": stream(st, b) for b in ("VRDD", "DOCO") for st in a.streams}
    accs = ["acc_LOGP"] + [f"acc_GRAPH_b{b}" for b in BETAS]
    dets = ["ZRUN_E", "TKNN", "DIS", "ZRUN_E_TKNN", "ZRUN_E_DIS", "ZRUN_E_TKNN_DIS"]
    print(f"E5 target-memory graph (M={M}, K={K}, tau={TAU}); cand {CAND}; mean of 15 domains; H = h(ACC, AUROC)")
    summary = {}
    for b in ("VRDD", "DOCO"):
        print(f"--- {b}")
        print("  ACC        " + "".join(f"{x[4:]:>14s}" for x in accs))
        print("  AUROC      " + "".join(f"{x:>16s}" for x in dets))
        for st in a.streams + ["DEV"]:
            sts = a.streams if st == "DEV" else [st]
            mm = {key: 100 * np.mean([np.mean([r[key] for r in res[f"{b}/{s}"]]) for s in sts]) for key in accs + [f"auc_{d}" for d in dets]}
            print(f"  {st[:10]:10s} " + "".join(f"{mm[x]:14.2f}" for x in accs))
            print(f"  {'':10s} " + "".join(f"{mm['auc_' + d]:16.2f}" for d in dets))
            if st == "DEV":
                summary[b] = mm
        # H on dev: per domain h(acc, auc), averaged
        for ka in ("acc_LOGP", f"acc_GRAPH_b{BETAS[1]}"):
            hs = {d: 100 * np.mean([np.mean([h(r[ka], r[f"auc_{d}"]) for r in res[f"{b}/{s}"]]) for s in a.streams]) for d in dets}
            print(f"  H DEV ({ka[4:]}): " + ", ".join(f"{d} {v:.2f}" for d, v in hs.items()))
    (OUT / "DB1_E5_RESULTS.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""DB1-DEV stage E6 (CPU; PROTOCOL_DB1_DEV.md Amendment D4): corruption-normalised slow branch + top-k semantic re-ranking.

Slow branch = frozen DINOv2-L/14 CLS features (E4 cache). Source = the D2 bank (10 clean ImageNet-train images / class, labelled
source data, allowed). Target labels only for evaluation.
  CN  (corruption normalisation): causal per-dimension target moments m_t, v_t (EMA over batches, updated with the current
      batch's D1-known samples, z > 0, before it is predicted; batch-online like BN adaptation), source moments m_s, v_s from
      the bank. RAW: f; CEN: f - m_t + m_s; WHT: (f - m_t) / sqrt(v_t) * sqrt(v_s) + m_s; then L2-normalised.
  NCM : cosine to source class prototypes mu_c (mean of the 10 normalised bank features of class c, normalised).
  TSR (top-k semantic re-ranking): candidate set C_k = top-k of the LOGP fusion (fast branch + DINO head);
      score_c = LOGP_c + beta * log softmax_{c in C_k}(cos(f', mu_c) / TAU), argmax over C_k.
  OOD: CC = max_{c in C_k} cos(f', mu_c) (class-conditional source evidence); SKNN = K-th cosine to the bank on f'.
Reported for base VRDD (PO_LR / PO_LR_ALL) and DOCO (P1): ACC (all / PO_LR-rejected knowns / both-wrong), rescue and harm vs
LOGP, oracle-in-top-k, AUROC and H with the D1 detector ZRUN_E and its CC / SKNN combinations.
  CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_e6_tsr --streams places365 ssb_hard
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.db1_e1_fusion import B, CORR, OUT, P1, RUNS, RunningZ, h, logsm, lse

CAND = "dinov2_l14_lc"
FEAT = OUT / "E4_dinov2_l14"
TOPK = 5
TAU = 0.05
BETAS = (0.5, 1.0, 2.0)
MOM = 0.9
KNN_K = 10
NORMS = ("RAW", "CEN", "WHT")


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


class Moments:
    def __init__(self):
        self.m = None
        self.v = None

    def update(self, x):
        if len(x) < 2:
            return
        mu, var = x.mean(0), x.var(0)
        if self.m is None:
            self.m, self.v = mu, var
        else:
            self.m = MOM * self.m + (1 - MOM) * mu
            self.v = MOM * self.v + (1 - MOM) * var


def normalise(kind, f, mom, ms, vs):
    if kind == "RAW" or mom.m is None:
        return l2(f)
    if kind == "CEN":
        return l2(f - mom.m + ms)
    return l2((f - mom.m) / np.sqrt(mom.v + 1e-6) * np.sqrt(vs + 1e-6) + ms)


def stream(st, base, protos, bank, ms, vs):
    zs = {n: RunningZ() for n in ["eb", "ec"] + [f"{a}{nm}" for nm in NORMS for a in ("eb_c", "ec_c", "cc", "eb_k", "ec_k", "kn")]}
    moms = {nm: Moments() for nm in NORMS}
    rows = []
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        fz = np.load(FEAT / st / f"{k}.npz")
        y = fz["labels"]
        F = fz["feats"].astype(np.float32)
        Lc = np.load(OUT / CAND / st / f"{k}.npz")["logits"]
        z1 = np.load(P1 / st / "domains" / k / "samples.npz")
        assert np.array_equal(z1["labels"], y)
        used_ref = np.load(RUNS / st / "PO_LR" / k / "outputs.npz")["used"].astype(bool)
        if base == "DOCO":
            Lcls = Ldet = z1["logits"]
        else:
            Lcls = np.load(RUNS / st / "PO_LR" / k / "outputs.npz")["logits"]
            Ldet = np.load(RUNS / st / "PO_LR_ALL" / k / "outputs.npz")["logits"]
        kn = y >= 0
        lpb, lpc = logsm(Lcls), logsm(Lc)
        lf = (lpb + lpc) / 2
        eb, ec = lse(Ldet), lse(Lc)
        zdet = zs["eb"](eb) + zs["ec"](ec)
        topk = np.argsort(-lf, 1)[:, :TOPK]
        ok0 = lf.argmax(1) == y
        okb, okc = lpb.argmax(1) == y, lpc.argmax(1) == y
        bw = kn & ~okb & ~okc
        rej = kn & ~used_ref
        r = {"domain": k, "acc_LOGP": float(ok0[kn].mean()), "rej_LOGP": float(ok0[rej].mean()) if rej.any() else np.nan,
             "bw_LOGP": float(ok0[bw].mean()) if bw.any() else np.nan,
             "oracle_topk": float((topk == y[:, None]).any(1)[kn].mean()),
             "oracle_topk_rej": float((topk == y[:, None]).any(1)[rej].mean()) if rej.any() else np.nan,
             "oracle_topk_bw": float((topk == y[:, None]).any(1)[bw].mean()) if bw.any() else np.nan,
             "acc_DINOhead": float(okc[kn].mean())}
        for nm in NORMS:
            Fn = np.empty_like(F)
            for j in range(0, len(F), B):
                sl = slice(j, j + B)
                moms[nm].update(F[sl][zdet[sl] > 0])          # current batch's D1-known samples (no labels)
                Fn[sl] = normalise(nm, F[sl], moms[nm], ms, vs)
            S = Fn @ protos.T                                   # cos to source prototypes, (n, 1000)
            ncm = S.argmax(1) == y
            r[f"acc_NCM_{nm}"] = float(ncm[kn].mean())
            Sk = np.take_along_axis(S, topk, 1)
            lsk = Sk / TAU
            lsk = lsk - lsk.max(1, keepdims=True)
            lsk = lsk - np.log(np.exp(lsk).sum(1, keepdims=True))
            lfk = np.take_along_axis(lf, topk, 1)
            for b in BETAS:
                pred = topk[np.arange(len(y)), (lfk + b * lsk).argmax(1)]
                okx = pred == y
                key = f"{nm}_b{b}"
                r[f"acc_TSR_{key}"] = float(okx[kn].mean())
                r[f"rej_TSR_{key}"] = float(okx[rej].mean()) if rej.any() else np.nan
                r[f"bw_TSR_{key}"] = float(okx[bw].mean()) if bw.any() else np.nan
                r[f"rescue_TSR_{key}"] = float((~ok0 & okx)[kn].mean())
                r[f"harm_TSR_{key}"] = float((ok0 & ~okx)[kn].mean())
            cc = Sk.max(1)
            sk = np.partition(Fn @ bank.T, -KNN_K, axis=1)[:, -KNN_K]
            det = {"CC": cc, "SKNN": sk,
                   "ZRUN_E_CC": zs[f"eb_c{nm}"](eb) + zs[f"ec_c{nm}"](ec) + zs[f"cc{nm}"](cc),
                   "ZRUN_E_SKNN": zs[f"eb_k{nm}"](eb) + zs[f"ec_k{nm}"](ec) + zs[f"kn{nm}"](sk)}
            for dn, v in det.items():
                r[f"auc_{dn}_{nm}"] = float(roc_auc_score(kn, v))
        r["auc_ZRUN_E"] = float(roc_auc_score(kn, zdet))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    S = a.streams
    zb = np.load(FEAT / "bank.npz")
    bank_raw = zb["feats"].astype(np.float32)
    bank = l2(bank_raw)
    ms, vs = bank_raw.mean(0), bank_raw.var(0)
    ncls = len(zb["classes"])
    per = len(bank) // ncls
    protos = l2(bank.reshape(ncls, per, -1).mean(1))           # bank is class-major (D2: first files per sorted class)
    res = {f"{b}/{st}": stream(st, b, protos, bank, ms, vs) for b in ("VRDD", "DOCO") for st in S}

    def M(b, sts, key):
        return 100 * float(np.mean([np.nanmean([r[key] for r in res[f"{b}/{s}"]]) for s in sts]))

    print(f"E6 CN + TSR (top-{TOPK}, tau={TAU}, EMA {MOM}, bank {per}/class); cand {CAND}; mean of 15 domains; DEV = mean of streams")
    for b in ("VRDD", "DOCO"):
        print(f"\n=== {b} + {CAND}")
        for st in S + ["DEV"]:
            sts = S if st == "DEV" else [st]
            m = lambda key: M(b, sts, key)  # noqa: E731
            print(f"--- {st}: LOGP ACC {m('acc_LOGP'):.2f} (rejected {m('rej_LOGP'):.1f}, both-wrong {m('bw_LOGP'):.1f}); DINO head {m('acc_DINOhead'):.2f};"
                  f" truth in top-{TOPK}: all {m('oracle_topk'):.1f}, rejected {m('oracle_topk_rej'):.1f}, both-wrong {m('oracle_topk_bw'):.1f}")
            print("  NCM-source 1000-way ACC: " + ", ".join(f"{nm} {m('acc_NCM_' + nm):.2f}" for nm in NORMS))
            for nm in NORMS:
                print(f"  TSR {nm}: " + " | ".join(
                    f"b{x}: ACC {m(f'acc_TSR_{nm}_b{x}'):.2f} rej {m(f'rej_TSR_{nm}_b{x}'):.1f} bw {m(f'bw_TSR_{nm}_b{x}'):.1f}"
                    f" resc {m(f'rescue_TSR_{nm}_b{x}'):.2f} harm {m(f'harm_TSR_{nm}_b{x}'):.2f}" for x in BETAS))
                print(f"       AUROC ZRUN_E {m('auc_ZRUN_E'):.2f}, CC {m('auc_CC_' + nm):.2f}, SKNN {m('auc_SKNN_' + nm):.2f},"
                      f" ZRUN_E_CC {m('auc_ZRUN_E_CC_' + nm):.2f}, ZRUN_E_SKNN {m('auc_ZRUN_E_SKNN_' + nm):.2f}")
            if st == "DEV":
                def H(acc_key, auc_key):
                    return 100 * float(np.mean([np.mean([h(r[acc_key], r[auc_key]) for r in res[f"{b}/{s}"]]) for s in S]))
                print(f"  H DEV LOGP+ZRUN_E (D1) {H('acc_LOGP', 'auc_ZRUN_E'):.2f}")
                for nm in NORMS:
                    print(f"  H DEV {nm}: " + ", ".join(
                        f"TSR b{x}+ZRUN_E {H(f'acc_TSR_{nm}_b{x}', 'auc_ZRUN_E'):.2f} / +ZRUN_E_CC {H(f'acc_TSR_{nm}_b{x}', f'auc_ZRUN_E_CC_{nm}'):.2f}"
                        for x in BETAS) + f"; LOGP+ZRUN_E_SKNN {H('acc_LOGP', f'auc_ZRUN_E_SKNN_{nm}'):.2f}")
        for st in S:
            for nm in ("CEN", "WHT"):
                d = [100 * (r[f"acc_TSR_{nm}_b1.0"] - r["acc_LOGP"]) for r in res[f"{b}/{st}"]]
                print(f"  per-domain dACC TSR {nm} b1 - LOGP {st}: min {min(d):+.2f} negative {sum(x < 0 for x in d)}/15 :: " + " ".join(f"{x:+.1f}" for x in d))
    (OUT / "DB1_E6_RESULTS.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

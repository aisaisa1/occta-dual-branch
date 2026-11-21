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


def stream(st, base, protos, bank, ms, vs, protosA, protosB):
    zs = {n: RunningZ() for n in ["eb", "ec"] + [f"{a}{nm}" for nm in NORMS for a in ("eb_c", "ec_c", "cc", "eb_k", "ec_k", "kn")]}
    moms = {nm: Moments() for nm in NORMS}
    mom_prior = Moments()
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
        g = zdet > 0
        r["ema_upd_unknown"] = float((~kn[g]).mean()) if g.any() else np.nan
        r["ema_upd_per_batch"] = float(g.sum() / (len(y) / B))
        Fp = np.empty_like(F)                                    # DIAGNOSTIC ONLY (not selectable): WHT with moments of earlier batches
        for j in range(0, len(F), B):
            sl = slice(j, j + B)
            Fp[sl] = normalise("WHT", F[sl], mom_prior, ms, vs)
            mom_prior.update(F[sl][zdet[sl] > 0])
        Sp = np.take_along_axis(Fp @ protos.T, topk, 1)
        r["in5_NCM_WHTprior_all"] = float((topk[np.arange(len(y)), Sp.argmax(1)] == y)[kn & (topk == y[:, None]).any(1)].mean())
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
            intop = (topk == y[:, None]).any(1)
            pk = topk[np.arange(len(y)), Sk.argmax(1)] == y            # pure prototype choice inside the top-5 (beta -> inf)
            lk = topk[np.arange(len(y)), lfk.argmax(1)] == y           # LOGP choice inside the top-5 (= LOGP top-1)
            for nm_, msk in (("all", kn & intop), ("rej", rej & intop), ("bw", bw & intop)):
                r[f"in5_NCM_{nm}_{nm_}"] = float(pk[msk].mean()) if msk.any() else np.nan
                r[f"in5_LOGP_{nm}_{nm_}"] = float(lk[msk].mean()) if msk.any() else np.nan
            for half, sl_ in (("A", protosA), ("B", protosB)):
                Sh = np.take_along_axis(Fn @ sl_.T, topk, 1)
                r[f"in5_NCM_{nm}_half{half}"] = float((topk[np.arange(len(y)), Sh.argmax(1)] == y)[kn & intop].mean())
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
    bk = bank.reshape(ncls, per, -1)
    protos = l2(bk.mean(1))                                    # bank is class-major (D2: first files per sorted class)
    protosA, protosB = l2(bk[:, : per // 2].mean(1)), l2(bk[:, per // 2:].mean(1))   # 5 + 5 images: prototype-noise check
    self_acc = float((l2(bank) @ protos.T).argmax(1).__eq__(np.repeat(np.arange(ncls), per)).mean())
    print(f"sanity: bank self-NCM ACC {100 * self_acc:.2f}% (index alignment of prototypes and labels)")
    res = {f"{b}/{st}": stream(st, b, protos, bank, ms, vs, protosA, protosB) for b in ("VRDD", "DOCO") for st in S}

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
            print("  inside top-5 when truth is there (all / rejected / both-wrong): LOGP choice "
                  + f"{m('in5_LOGP_RAW_all'):.1f} / {m('in5_LOGP_RAW_rej'):.1f} / {m('in5_LOGP_RAW_bw'):.1f}; prototype choice "
                  + "; ".join(f"{nm} {m(f'in5_NCM_{nm}_all'):.1f} / {m(f'in5_NCM_{nm}_rej'):.1f} / {m(f'in5_NCM_{nm}_bw'):.1f}" for nm in NORMS))
            print("  prototype noise (5+5 images/class, all knowns with truth in top-5): "
                  + "; ".join(f"{nm} half A {m(f'in5_NCM_{nm}_halfA'):.1f} half B {m(f'in5_NCM_{nm}_halfB'):.1f} full {m(f'in5_NCM_{nm}_all'):.1f}" for nm in NORMS))
            print(f"  EMA updates: {m('ema_upd_per_batch') / 100:.1f} samples/batch, unknown share {m('ema_upd_unknown'):.1f}%;"
                  f" DIAGNOSTIC strictly-prior WHT in-top-5 prototype ACC {m('in5_NCM_WHTprior_all'):.1f} (vs batch-online {m('in5_NCM_WHT_all'):.1f})")
            for nm in NORMS:
                print(f"  TSR {nm}: " + " | ".join(
                    f"b{x}: ACC {m(f'acc_TSR_{nm}_b{x}'):.2f} rej {m(f'rej_TSR_{nm}_b{x}'):.1f} bw {m(f'bw_TSR_{nm}_b{x}'):.1f}"
                    f" resc {m(f'rescue_TSR_{nm}_b{x}'):.2f} harm {m(f'harm_TSR_{nm}_b{x}'):.2f}"
                    f" (fixes {m(f'rescue_TSR_{nm}_b{x}') / max(100 - m('acc_LOGP'), 1e-9) * 100:.1f}% of LOGP errors,"
                    f" breaks {m(f'harm_TSR_{nm}_b{x}') / max(m('acc_LOGP'), 1e-9) * 100:.1f}% of LOGP-correct)" for x in BETAS))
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
    def dev_scores(b, nm, x, det):
        ak, uk = f"acc_TSR_{nm}_b{x}", ("auc_ZRUN_E" if det == "ZRUN_E" else f"auc_ZRUN_E_CC_{nm}")
        acc = M(b, S, ak)
        H = 100 * float(np.mean([np.mean([h(r[ak], r[uk]) for r in res[f"{b}/{s}"]]) for s in S]))
        return acc, H

    def base(b):
        return M(b, S, "acc_LOGP"), 100 * float(np.mean([np.mean([h(r["acc_LOGP"], r["auc_ZRUN_E"]) for r in res[f"{b}/{s}"]]) for s in S]))

    print("\n===== PREREGISTERED (Amendment D4): selection on dev H over norm x beta x {ZRUN_E, ZRUN_E_CC}")
    cfgs = [(nm, x, det) for nm in NORMS for x in BETAS for det in ("ZRUN_E", "ZRUN_E_CC")]
    best = max(cfgs, key=lambda cfg: dev_scores("VRDD", *cfg)[1])
    nm, x, det = best
    a1, h1 = dev_scores("VRDD", *best)
    a0, h0 = base("VRDD")
    per_st = {st: M("VRDD", [st], f"acc_TSR_{nm}_b{x}") - M("VRDD", [st], "acc_LOGP") for st in S}
    worst = min(100 * (r[f"acc_TSR_{nm}_b{x}"] - r["acc_LOGP"]) for st in S for r in res[f"VRDD/{st}"])
    go = (a1 - a0 >= 1.0) and (h1 - h0 >= 1.0) and all(v > 0 for v in per_st.values()) and worst >= -1.0
    print(f"  best config {nm} beta {x} + {det}: ACC {a1:.2f} (D1 {a0:.2f}, {a1 - a0:+.2f}), H {h1:.2f} (D1 {h0:.2f}, {h1 - h0:+.2f});"
          f" per-stream dACC " + ", ".join(f"{k_} {v:+.2f}" for k_, v in per_st.items()) + f"; worst domain {worst:+.2f}")
    print(f"  D4 decision: {'GO' if go else 'NO-GO'}")
    ad, hd = dev_scores("DOCO", *best)
    a0d, h0d = base("DOCO")
    print(f"  attribution (identical config): VRDD+CN-TSR ACC {a1:.2f} H {h1:.2f} | DOCO+CN-TSR ACC {ad:.2f} H {hd:.2f} |"
          f" gain over own D1: VRDD {a1 - a0:+.2f} / {h1 - h0:+.2f}, DOCO {ad - a0d:+.2f} / {hd - h0d:+.2f};"
          f" VRDD - DOCO with CN-TSR {a1 - ad:+.2f} / {h1 - hd:+.2f}")
    print("Notes: moments are batch-online (current batch's D1-known samples enter before its prediction, as BN adaptation);"
          " the strictly-prior variant is diagnostic only. Everything outside the PREREGISTERED block is exploratory.")
    (OUT / "DB1_E6_RESULTS.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

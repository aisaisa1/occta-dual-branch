"""d30 (CPU): can the ALL-branch norm change be replicated by feature CALIBRATION of the FILTERED branch, without a detection
prompt update? 3060 outputs, pair PO_LR (F) | PO_LR_ALL (A), seeds 1-3, six streams (Places365 dev; others held-out,
descriptive). Definitions as d28/d29 (exact CLS via pinv(W), energy, AUROC known-positive).
Label-free calibrators applied to F features (causal: only the current and past batches of the stream):
  K1 MOM_B   per-batch, all samples: f' = (f - mu_b)/sd_b * sd_src + mu_src  (DOCO train_info; the ALL objective in closed form)
  K2 MOM_EMA same with causal EMA (momentum 0.9) of batch mean/std over the stream
  K3 MAG_B   magnitude only from K1: r' = ||K1(f)||, direction u_F kept
  K4 NORM_B  norm-only control: per batch, r' = (r - mean_b r)/sd_b r * sd_src_r + mean_src_r (source norm stats from the
             20,000-image source bank), direction u_F kept (monotone within a batch)
Ceiling (NOT label-free, needs the ALL branch to fit; tests whether the change is a simple function of F features):
  K5 PRED    ridge regression log(r_A/r_F) ~ u_F, fitted on Places365 seed 1 domains 0-7 only, applied everywhere; r' = r_F*exp(pred)
Interpretation fixed before running:
  calibration suffices  if K1/K2/K3 recover >= 75% of the ALL energy-AUROC gain on the far-OOD streams;
  learned but simple    if K1-K4 recover < 50% but K5 recovers >= 75%;
  needs the adapted detection prompt  if all recover < 50%.
ACC is reported for every calibrator (K1/K2 change directions, K3-K5 do not).
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[3]
g = np.load(R / "research_integration/cgdc_mob/results/G1_SOURCE_FROZEN.npz")
W = g["W"].astype(np.float64); B = g["b"].astype(np.float64); PINV = np.linalg.pinv(W)
st = torch.load(R / "research_integration/port_5080/source_stats_3060.pt", map_location="cpu", weights_only=False)
SD_SRC = st["std"].double().numpy(); MU_SRC = st["mean"].double().numpy()
bank = np.load(R / "research_integration/port_5080/native_source_prototype.npy").astype(np.float64)
RN = np.linalg.norm(bank, axis=1); R_MU, R_SD = RN.mean(), RN.std()
STREAMS = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
SEEDS = {1: "main", 2: "seed2", 3: "seed3"}
NAMES = ["F", "A", "K1_MOM_B", "K2_MOM_EMA", "K3_MAG_B", "K4_NORM_B", "K5_PRED"]


def lse(z):
    m = z.max(1, keepdims=True); return (np.log(np.exp(z - m).sum(1, keepdims=True)) + m)[:, 0]


def feats(z):
    return (z - B) @ PINV.T


def domains(st_):
    return sorted(p.name for p in Path(f"E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/{st_}/domains").iterdir())


def load(seed, st_, d):
    y = np.load(f"E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/{st_}/domains/{d}/samples.npz")["labels"]
    base = Path(f"E:/DOCO_SM/runs/{SEEDS[seed]}/{st_}")
    oF = np.load(base / "PO_LR" / d / "outputs.npz"); oA = np.load(base / "PO_LR_ALL" / d / "outputs.npz")
    assert np.array_equal(oF["labels"], y) and np.array_equal(oA["labels"], y)
    return y, feats(oF["logits"].astype(np.float64)), feats(oA["logits"].astype(np.float64))


def fit_k5():
    X, T = [], []
    for d in domains("places365")[:8]:
        _, fF, fA = load(1, "places365", d)
        rF = np.linalg.norm(fF, axis=1); X.append(fF / rF[:, None]); T.append(np.log(np.linalg.norm(fA, axis=1) / rF))
    X = np.concatenate(X); T = np.concatenate(T)
    Xa = np.c_[X, np.ones(len(X))]; lam = 1.0
    w = np.linalg.solve(Xa.T @ Xa + lam * np.eye(Xa.shape[1]), Xa.T @ T)
    pred = Xa @ w; r2 = 1 - ((T - pred) ** 2).sum() / ((T - T.mean()) ** 2).sum()
    return w, float(r2)


def run(seed, st_, wk5):
    rows = {n: {"acc": [], "auc": []} for n in NAMES}; r2 = []
    ema_mu = ema_sd = None
    for d in domains(st_):
        y, fF, fA = load(seed, st_, d); kn = y >= 0
        rF = np.linalg.norm(fF, axis=1); uF = fF / rF[:, None]
        out = {n: np.empty_like(fF) for n in NAMES}
        out["F"] = fF; out["A"] = fA
        for b in range(len(y) // 64):
            s = slice(b * 64, (b + 1) * 64); f = fF[s]
            mu, sd = f.mean(0), f.std(0) + 1e-6
            ema_mu = mu if ema_mu is None else 0.9 * ema_mu + 0.1 * mu
            ema_sd = sd if ema_sd is None else 0.9 * ema_sd + 0.1 * sd
            k1 = (f - mu) / sd * SD_SRC + MU_SRC
            out["K1_MOM_B"][s] = k1
            out["K2_MOM_EMA"][s] = (f - ema_mu) / ema_sd * SD_SRC + MU_SRC
            out["K3_MAG_B"][s] = np.linalg.norm(k1, axis=1)[:, None] * uF[s]
            r = rF[s]; rr = (r - r.mean()) / (r.std() + 1e-6) * R_SD + R_MU
            out["K4_NORM_B"][s] = np.maximum(rr, 1e-3)[:, None] * uF[s]
        pred = np.c_[uF, np.ones(len(uF))] @ wk5
        out["K5_PRED"] = (rF * np.exp(pred))[:, None] * uF
        T = np.log(np.linalg.norm(fA, axis=1) / rF); r2.append(1 - ((T - pred) ** 2).sum() / ((T - T.mean()) ** 2).sum())
        for n in NAMES:
            z = out[n] @ W.T + B
            rows[n]["acc"].append(100 * float((z[kn].argmax(1) == y[kn]).mean()))
            rows[n]["auc"].append(100 * roc_auc_score(kn.astype(int), lse(z)))
    m = {n: {k: float(np.mean(v)) for k, v in rows[n].items()} for n in NAMES}
    gain = m["A"]["auc"] - m["F"]["auc"]
    for n in NAMES[2:]:
        m[n]["recovered_share"] = (m[n]["auc"] - m["F"]["auc"]) / gain if abs(gain) > 1e-9 else float("nan")
    m["_gain_ALL"] = gain; m["_k5_r2"] = float(np.mean(r2))
    return m


def main():
    wk5, r2fit = fit_k5()
    res = {st_: {s: run(s, st_, wk5) for s in SEEDS} for st_ in STREAMS}
    out = {"k5_fit_r2_places_s1_d0_7": r2fit, "results": res}
    (R / "research_integration/strong_method/logs/d30_calibration.json").write_text(json.dumps(out, indent=1))
    print(f"K5 fit R2 (Places s1 d0-7): {r2fit:.3f}")
    print("stream     seed  gainALL | recovered share of ALL AUROC gain (dACC vs F): K1 MOM_B | K2 MOM_EMA | K3 MAG_B | K4 NORM_B | K5 PRED(R2)")
    for st_ in STREAMS:
        for s in SEEDS:
            m = res[st_][s]
            cells = [f"{m[n]['recovered_share']:+.2f} ({m[n]['acc'] - m['F']['acc']:+.2f})" for n in NAMES[2:]]
            print(f"{st_[:10]:10} {s:4} {m['_gain_ALL']:+7.2f} | " + " | ".join(cells) + f" R2={m['_k5_r2']:.2f}")


if __name__ == "__main__":
    main()

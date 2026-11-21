"""Stage F1 probes (CPU; AUDIT_FEATURE_FUSION.md Amendment F1-A). Source labels for training; target labels only for evaluation.

Probes: P1 lin ViT, P2 lin DINO, P5 MLP ViT, P6 MLP DINO, P3 lin concat, P4 MLP concat. References: A = LOGP(original ViT
head, original DINO head); B_lin = LOGP(P1, P2); B_mlp = LOGP(P5, P6). Standardisation with probe-train statistics only.
Fixed: AdamW lr 1e-3, cosine, 20 epochs, batch 1024, seed 0; weight decay in {1e-4, 1e-3, 1e-2} selected by source-val ACC;
dev evaluated once per probe with the selected weight decay. MLP = Linear(d,1024)-GELU-Dropout(0.2)-Linear(1024,1000).
Decision (F1-A item 7): GO if max(P3, P4) >= max(A, B_lin, B_mlp, P1, P2, P5, P6) + 1.0 dev ACC, positive on both streams,
no dev domain below -1.0, and both-wrong rescued (both original heads wrong, probe right) > harmed (A right, probe wrong).
  python -B -m research_integration.dual_backbone.f1_probe --streams places365 ssb_hard
  (--smoke: 2 epochs, tiny data check only; never a result)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0"))
F1 = OUT / "F1"
CAND = "dinov2_l14_lc"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
WDS = (1e-4, 1e-3, 1e-2)
PROBES = {"P1": ("vit", "lin"), "P2": ("dino", "lin"), "P5": ("vit", "mlp"), "P6": ("dino", "mlp"),
          "P3": ("cat", "lin"), "P4": ("cat", "mlp")}


def logsm(x):
    x = x.astype(np.float64)
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def feats(z, kind):
    if kind == "vit":
        return z["vit"].astype(np.float32)
    if kind == "dino":
        return z["dino"].astype(np.float32)
    return np.concatenate([z["vit"].astype(np.float32), z["dino"].astype(np.float32)], 1)


def make(kind, d, ncls):
    if kind == "lin":
        return nn.Linear(d, ncls)
    return nn.Sequential(nn.Linear(d, 1024), nn.GELU(), nn.Dropout(0.2), nn.Linear(1024, ncls))


def train(X, y, kind, wd, ncls, epochs):
    torch.manual_seed(0)
    m = make(kind, X.shape[1], ncls)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
    steps = epochs * int(np.ceil(len(X) / 1024))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(len(X), generator=g).split(1024):
            loss = nn.functional.cross_entropy(m(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    return m.eval()


def predict(m, X):
    with torch.no_grad():
        return torch.cat([m(torch.from_numpy(X[i:i + 8192])) for i in range(0, len(X), 8192)]).numpy()


def rank_true(lp, y):
    t = lp[np.arange(len(y)), y]
    return (lp > t[:, None]).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    epochs = 2 if a.smoke else 20
    tr, va = np.load(F1 / "source_train.npz"), np.load(F1 / "source_val.npz")
    ncls = int(max(tr["labels"].max(), va["labels"].max()) + 1)
    stats, models, sel = {}, {}, {}
    for kind in ("vit", "dino", "cat"):
        Xtr = feats(tr, kind)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        stats[kind] = (mu, sd)
    for name, (fk, mk) in PROBES.items():
        mu, sd = stats[fk]
        Xtr, Xva = (feats(tr, fk) - mu) / sd, (feats(va, fk) - mu) / sd
        best = None
        for wd in WDS:
            m = train(Xtr, tr["labels"], mk, wd, ncls, epochs)
            acc = float((predict(m, Xva).argmax(1) == va["labels"]).mean())
            print(f"  {name} wd {wd:g}: source-val ACC {100 * acc:.2f}", flush=True)
            if best is None or acc > best[0]:
                best = (acc, wd, m)
        sel[name] = {"wd": best[1], "source_val_acc": best[0]}
        models[name] = best[2]
    rows = {}
    for st in a.streams:
        rows[st] = []
        for i, c in enumerate(CORR):
            k = f"{i:02d}_{c}"
            z = np.load(F1 / st / f"{k}.npz")
            y = z["labels"]
            kn = y >= 0
            yk = y[kn]
            lv = logsm(z["vit_logits"].astype(np.float32))[kn]
            ld = logsm(np.load(OUT / CAND / st / f"{k}.npz")["logits"].astype(np.float32))[kn]
            lp = {"A": (lv + ld) / 2}
            for name, (fk, _) in PROBES.items():
                mu, sd = stats[fk]
                lp[name] = logsm(predict(models[name], ((feats(z, fk) - mu) / sd)[kn]))
            lp["B_lin"] = (lp["P1"] + lp["P2"]) / 2
            lp["B_mlp"] = (lp["P5"] + lp["P6"]) / 2
            okA = lp["A"].argmax(1) == yk
            bw = (lv.argmax(1) != yk) & (ld.argmax(1) != yk)
            rA = rank_true(lp["A"], yk)
            r = {"domain": k, "n_known": int(kn.sum()), "n_bw": int(bw.sum())}
            for name, l in lp.items():
                ok = l.argmax(1) == yk
                rk = rank_true(l, yk)
                r[f"acc_{name}"] = float(ok.mean())
                r[f"top5_{name}"] = float((rk < 5).mean())
                r[f"rescued_bw_{name}"] = int((bw & ok).sum())
                r[f"harmed_{name}"] = int((okA & ~ok).sum())
                r[f"rank_change_{name}"] = float((rk - rA).mean())
            rows[st].append(r)
    names = ["A", "B_lin", "B_mlp", "P1", "P2", "P5", "P6", "P3", "P4"]

    def mean(key, sts):
        return 100 * float(np.mean([np.mean([r[key] for r in rows[s]]) for s in sts]))

    lines = [f"F1 probes{' (SMOKE: not a result)' if a.smoke else ''}; selected weight decay by source-val ACC: "
             + ", ".join(f"{n} wd {v['wd']:g} val {100 * v['source_val_acc']:.2f}" for n, v in sel.items())]
    for st in a.streams + ["DEV"]:
        sts = a.streams if st == "DEV" else [st]
        lines.append(f"--- {st}: ACC | top-5 | mean rank change vs A | both-wrong rescued / harmed (sums)")
        for n in names:
            resc = sum(r[f"rescued_bw_{n}"] for s in sts for r in rows[s])
            harm = sum(r[f"harmed_{n}"] for s in sts for r in rows[s])
            lines.append(f"  {n:6s} {mean('acc_' + n, sts):6.2f} | {mean('top5_' + n, sts):6.2f} | "
                         f"{np.mean([np.mean([r['rank_change_' + n] for r in rows[s]]) for s in sts]):+7.3f} | {resc} / {harm}")
    ref = max(["A", "B_lin", "B_mlp", "P1", "P2", "P5", "P6"], key=lambda n: mean("acc_" + n, a.streams))
    cand = max(["P3", "P4"], key=lambda n: mean("acc_" + n, a.streams))
    d = mean("acc_" + cand, a.streams) - mean("acc_" + ref, a.streams)
    per_st = {s: mean("acc_" + cand, [s]) - mean("acc_" + ref, [s]) for s in a.streams}
    worst = min(100 * (r["acc_" + cand] - r["acc_" + ref]) for s in a.streams for r in rows[s])
    resc = sum(r[f"rescued_bw_{cand}"] for s in a.streams for r in rows[s])
    harm = sum(r[f"harmed_{cand}"] for s in a.streams for r in rows[s])
    go = d >= 1.0 and all(v > 0 for v in per_st.values()) and worst >= -1.0 and resc > harm
    lines.append(f"===== DECISION (F1-A item 7): best cross-backbone {cand} vs best reference {ref}: dACC {d:+.2f}; per stream "
                 + ", ".join(f"{s} {v:+.2f}" for s, v in per_st.items()) + f"; worst domain {worst:+.2f}; both-wrong rescued {resc}"
                 f" vs harmed {harm} -> {'GO' if go else 'NO-GO'}{' (SMOKE)' if a.smoke else ''}")
    lines.append("Interpretation only: P4-P3 {:+.2f} (interaction), P3-B_lin {:+.2f} (joint fitting), P5-P1 {:+.2f} / P6-P2 {:+.2f}"
                 " (capacity), P4-max(P5,P6) {:+.2f} (cross-backbone at equal capacity)".format(
                     mean("acc_P4", a.streams) - mean("acc_P3", a.streams), mean("acc_P3", a.streams) - mean("acc_B_lin", a.streams),
                     mean("acc_P5", a.streams) - mean("acc_P1", a.streams), mean("acc_P6", a.streams) - mean("acc_P2", a.streams),
                     mean("acc_P4", a.streams) - max(mean("acc_P5", a.streams), mean("acc_P6", a.streams))))
    txt = "\n".join(lines)
    print(txt)
    if not a.smoke:
        (OUT / "DB1_F1_RESULTS.json").write_text(json.dumps({"selection": sel, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

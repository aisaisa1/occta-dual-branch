"""SE step 2 (CPU): train one linear head per intermediate layer (1..11) on source per-layer CLS features, backbone frozen
(two-stage training as in Li et al. 2025). Layer selection rule, fixed before any target evaluation (PROTOCOL_SM7.md):
greedy forward selection of internal heads that maximises the SOURCE-VALIDATION top-1 of the mean-softmax ensemble together
with the final (pre-trained) head; stop when no head improves it. No target data, no labels from the stream.
Output: E:/DOCO_SM/se/heads.pt {layer: (W[1000,768], b[1000])}, se/heads_report.json

  python -B -m research_integration.strong_method.se_train_heads
"""
import json
from pathlib import Path

import numpy as np
import torch

SE = Path("E:/DOCO_SM/se")
SEED = 20261118
EPOCHS, BS, LR, WD = 40, 1024, 1e-3, 1e-4


def train_head(X, y, Xv, yv):
    g = torch.Generator().manual_seed(SEED)
    lin = torch.nn.Linear(X.shape[1], 1000)
    opt = torch.optim.AdamW(lin.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), BS):
            idx = perm[i:i + BS]
            loss = torch.nn.functional.cross_entropy(lin(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        acc = float((lin(Xv).argmax(1) == yv).float().mean())
    return lin, acc


def main():
    torch.manual_seed(SEED)
    tr, va = np.load(SE / "feats_train.npz"), np.load(SE / "feats_val.npz")
    Xtr, ytr = torch.tensor(tr["X"], dtype=torch.float32), torch.tensor(tr["y"], dtype=torch.long)
    Xva, yva = torch.tensor(va["X"], dtype=torch.float32), torch.tensor(va["y"], dtype=torch.long)
    g1 = np.load(Path(__file__).resolve().parents[1] / "cgdc_mob/results/G1_SOURCE_FROZEN.npz")
    Wf, bf = torch.tensor(g1["W"], dtype=torch.float32), torch.tensor(g1["b"], dtype=torch.float32)
    probs = {12: torch.softmax(Xva[:, 11] @ Wf.T + bf, 1)}
    heads, rep = {}, {"final_head_val_top1": float((probs[12].argmax(1) == yva).float().mean())}
    for l in range(1, 12):
        lin, acc = train_head(Xtr[:, l - 1], ytr, Xva[:, l - 1], yva)
        heads[l] = (lin.weight.detach().clone(), lin.bias.detach().clone())
        with torch.no_grad():
            probs[l] = torch.softmax(lin(Xva[:, l - 1]), 1)
        rep[f"layer{l}_val_top1"] = acc
        print(f"layer {l:2d} source-val top1 {100 * acc:.2f}", flush=True)
    sel, best = [12], rep["final_head_val_top1"]
    while True:
        cand = [(float((sum(probs[m] for m in sel + [l]) / (len(sel) + 1)).argmax(1).eq(yva).float().mean()), l)
                for l in range(1, 12) if l not in sel]
        if not cand:
            break
        acc, l = max(cand)
        if acc <= best:
            break
        sel.append(l); best = acc
    rep.update({"selected_layers": sorted(sel), "selected_ensemble_val_top1": best})
    torch.save({l: heads[l] for l in sel if l != 12}, SE / "heads.pt")
    torch.save(heads, SE / "heads_all.pt")
    (SE / "heads_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

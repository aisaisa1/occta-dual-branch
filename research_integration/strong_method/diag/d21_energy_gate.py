"""D21 (CPU, diagnostic): could the detection path's energy select a cleaner adaptation set for the classification path?

For every batch of the PO_LR seed-1 run, the native routing admitted n_b samples (`used`). At the SAME n_b per batch,
compare which samples each gate would admit:
  native   : PO_LR's own native routing (what VRDD uses now)
  E_det    : top-n_b by energy of the detection path PO_LR_ALL (same batch, pre-update logits = causal)
  E_self   : top-n_b by energy of PO_LR itself
  oracle   : all known samples first (upper bound)
Metrics: purity = known fraction of admitted; ID recall = admitted known / all known; and PO_LR accuracy on the known
samples each gate admits. Labels only for evaluation. This is a correlational screen: the trajectory would change if
the gate were used, so a GPU arm with a frozen protocol is needed before any claim.
  python -B diag/d21_energy_gate.py [streams...]
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("E:/DOCO_SM/runs/main")
OUT = Path(__file__).resolve().parents[1] / "logs" / "d21_energy_gate.json"


def lse(l):
    l = l.astype(np.float32); m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))


def gate_topn(score, n_per_batch, B=64):
    adm = np.zeros(score.shape[0], bool)
    for b, n in enumerate(n_per_batch):
        s = slice(b * B, (b + 1) * B)
        if n > 0:
            idx = np.argsort(-score[s], kind="stable")[:n]
            adm[b * B + idx] = True
    return adm


res = {}
for st in (sys.argv[1:] or ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]):
    rows = []
    for d in sorted(p.name for p in (R / st / "PO_LR").iterdir() if p.is_dir()):
        zp = np.load(R / st / "PO_LR" / d / "outputs.npz"); za = np.load(R / st / "PO_LR_ALL" / d / "outputs.npz")
        y = zp["labels"]; k = y >= 0; pred = zp["pred"].astype(np.int64)
        used = zp["used"]; n_b = used.reshape(-1, 64).sum(1)
        gates = {"native": used, "E_det": gate_topn(lse(za["logits"]), n_b), "E_self": gate_topn(lse(zp["logits"]), n_b),
                 "oracle": gate_topn(k.astype(np.float32) + 1e-6 * np.arange(len(k))[::-1], n_b)}
        r = {"domain": d, "admit_rate": float(used.mean())}
        for g, a in gates.items():
            r[g] = {"purity": float(k[a].mean()) if a.any() else float("nan"), "id_recall": float((a & k).sum() / k.sum()),
                    "acc_admitted_known": float((pred[a & k] == y[a & k]).mean()) if (a & k).any() else float("nan")}
        rows.append(r)
    mean = {g: {m: float(np.mean([r[g][m] for r in rows])) for m in ("purity", "id_recall", "acc_admitted_known")}
            for g in ("native", "E_det", "E_self", "oracle")}
    wins = int(sum(r["E_det"]["purity"] > r["native"]["purity"] for r in rows))
    res[st] = {"mean": mean, "E_det_purity_wins": wins, "admit_rate": float(np.mean([r["admit_rate"] for r in rows])), "rows": rows}
    print(f"{st:12s} admit {res[st]['admit_rate']:.2f} | purity native {mean['native']['purity']:.3f}  E_det {mean['E_det']['purity']:.3f}  "
          f"E_self {mean['E_self']['purity']:.3f}  oracle {mean['oracle']['purity']:.3f} | ID recall native {mean['native']['id_recall']:.3f} "
          f"E_det {mean['E_det']['id_recall']:.3f} | E_det>native {wins}/15")
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")

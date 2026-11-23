"""d25 instance-recurrence check for the T3A-style head (CPU, 3060 outputs, diagnostic; follows d24).

IN-C repeats the same known images (ImageNet val) in every domain. Continual T3A memory may therefore help by
recognising the SAME image seen (with a pseudo/true label) in an earlier domain, which is a benchmark artefact.
LOO variants keep the continual memory but, when predicting image u, remove u's own earlier contributions from every
prototype (leave-own-image-out). Image id = file basename of samples.npz 'paths'. Memory strictly from prior batches.
  PL_ALL / PL_ALL_LOO   pseudo-labels, all samples enter memory
  OR_KN  / OR_KN_LOO    true labels, knowns only (ceiling)
  python -B research_integration/strong_method/diag/d25_proto_recurrence.py [run_dir]
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]
g = np.load(R / "cgdc_mob/results/G1_SOURCE_FROZEN.npz"); W = g["W"].astype(np.float64); b = g["b"].astype(np.float64)
Pinv = np.linalg.pinv(W); Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
P1 = Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains")
RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "E:/DOCO_SM/runs/main/places365/PO_LR")
D = sorted(p.name for p in P1.iterdir())


class Mem:
    def __init__(s):
        s.S = Wn.copy(); s.own = defaultdict(list)   # image id -> [(class, feature)]
    def add(s, F, lab, ids):
        np.add.at(s.S, lab, F)
        for f, c, u in zip(F, lab, ids):
            s.own[u].append((int(c), f))
    def predict(s, F, ids, loo):
        nrm = np.linalg.norm(s.S, axis=1)
        sc = (F @ s.S.T) / nrm
        if loo:
            for j, u in enumerate(ids):
                acc = {}
                for c, f in s.own.get(u, ()):
                    acc[c] = acc.get(c, 0) + f
                for c, f in acc.items():
                    v = s.S[c] - f
                    sc[j, c] = F[j] @ v / max(np.linalg.norm(v), 1e-12)
        return sc.argmax(1)


names = ["BASE", "PL_ALL", "PL_ALL_LOO", "OR_KN", "OR_KN_LOO"]
hit = {n: [] for n in names}
mpl, mor = Mem(), Mem()
for d in D:
    z = np.load(P1 / d / "samples.npz"); y = z["labels"]; bi = z["batch_idx"]
    ids = np.array([p.replace("\\", "/").rsplit("/", 1)[-1] for p in z["paths"]])
    L = np.load(RUN / d / "outputs.npz")["logits"].astype(np.float64); assert len(L) == len(y)
    F = (L - b) @ Pinv.T; F /= np.linalg.norm(F, axis=1, keepdims=True); pl = L.argmax(1)
    pred = {n: np.empty(len(y), int) for n in names}
    for bb in np.unique(bi):
        i = np.flatnonzero(bi == bb); k = i[y[i] >= 0]
        pred["BASE"][i] = pl[i]
        pred["PL_ALL"][i] = mpl.predict(F[i], ids[i], False); pred["PL_ALL_LOO"][i] = mpl.predict(F[i], ids[i], True)
        pred["OR_KN"][i] = mor.predict(F[i], ids[i], False); pred["OR_KN_LOO"][i] = mor.predict(F[i], ids[i], True)
        mpl.add(F[i], pl[i], ids[i]); mor.add(F[k], y[k], ids[k])
    kn = y >= 0
    for n in names:
        hit[n].append(100 * (pred[n][kn] == y[kn]).mean())
    print(d, " ".join(f"{n}={hit[n][-1]:.2f}" for n in names), flush=True)
base = np.mean(hit["BASE"])
res = {n: {"acc": float(np.mean(v)), "d_vs_base": float(np.mean(v) - base), "per_domain": [float(x) for x in v]} for n, v in hit.items()}
res["_run"] = str(RUN)
(R / "strong_method/logs/d25_proto_recurrence.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
for n in names:
    print(f"{n:12s} ACC {res[n]['acc']:.2f}  d {res[n]['d_vs_base']:+.2f}")

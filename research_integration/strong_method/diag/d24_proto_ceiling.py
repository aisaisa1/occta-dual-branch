"""d24 prototype-head ceilings on the VRDD classification path (CPU, existing 3060 outputs; diagnostic, labels used
only to build ceilings, never as a method). Base = PO_LR (K=1) Places365 main seed 1.

Feature: exact final CLS via pinv(W) (as D10), L2-normalised. Memory is STRICTLY from previous batches (no label
leakage into the batch being predicted), continual across domains unless RESET. Prototype c = normalise(Wn_c + sum mem_c)
(T3A init with the head weight). Prediction variants:
  BASE   argmax z
  PL_ALL T3A, pseudo-labels, every sample enters memory (unknowns included)
  PL_KN  T3A, pseudo-labels, only true knowns enter memory          (ceiling of perfect detection-gated memory)
  OR_KN  T3A, TRUE labels, only knowns enter memory                 (ceiling of the prototype family: perfect labels)
  OR_KN_RESET  as OR_KN with memory reset per domain
  PL_ALL_RESET / PL_KN_RESET  pseudo-label variants with per-domain reset (IN-C repeats the same 5000 images in
               every domain, so continual memory can exploit instance recurrence across domains)
  FUSE_b log softmax(z) + b * log softmax(cos/0.05) with PL_ALL / OR_KN prototypes (b in 0.5, 1, 2)
"""
import json, sys
import numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[2]
g = np.load(R / "cgdc_mob/results/G1_SOURCE_FROZEN.npz"); W = g["W"].astype(np.float64); b = g["b"].astype(np.float64)
Pinv = np.linalg.pinv(W); Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
P1 = Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains")
RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "E:/DOCO_SM/runs/main/places365/PO_LR")
D = sorted(p.name for p in P1.iterdir())


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


class Mem:
    def __init__(s):
        s.S = Wn.copy()
    def protos(s):
        return s.S / np.linalg.norm(s.S, axis=1, keepdims=True)
    def add(s, F, lab):
        np.add.at(s.S, lab, F)


names = ["BASE", "PL_ALL", "PL_KN", "OR_KN", "OR_KN_RESET", "PL_ALL_RESET", "PL_KN_RESET"] + [f"FUSE_PL_{x}" for x in (0.5, 1, 2)] + [f"FUSE_OR_{x}" for x in (0.5, 1, 2)]
hit = {n: [] for n in names}
mems = {k: Mem() for k in ("PL_ALL", "PL_KN", "OR_KN")}
for d in D:
    z = np.load(P1 / d / "samples.npz"); y = z["labels"]; bi = z["batch_idx"]
    L = np.load(RUN / d / "outputs.npz")["logits"].astype(np.float64)
    assert len(L) == len(y)
    F = (L - b) @ Pinv.T; F /= np.linalg.norm(F, axis=1, keepdims=True)
    pl = L.argmax(1); ls = lsm(L)
    reset = Mem(); rpa = Mem(); rpk = Mem()
    pred = {n: np.empty(len(y), int) for n in names}
    for bb in np.unique(bi):
        i = np.flatnonzero(bi == bb); k = i[y[i] >= 0]
        pred["BASE"][i] = pl[i]
        for n, m in (("PL_ALL", mems["PL_ALL"]), ("PL_KN", mems["PL_KN"]), ("OR_KN", mems["OR_KN"]), ("OR_KN_RESET", reset), ("PL_ALL_RESET", rpa), ("PL_KN_RESET", rpk)):
            pred[n][i] = (F[i] @ m.protos().T).argmax(1)
        for tag, m in (("PL", mems["PL_ALL"]), ("OR", mems["OR_KN"])):
            lp = lsm((F[i] @ m.protos().T) / 0.05)
            for x in (0.5, 1, 2):
                pred[f"FUSE_{tag}_{x}"][i] = (ls[i] + x * lp).argmax(1)
        mems["PL_ALL"].add(F[i], pl[i]); mems["PL_KN"].add(F[k], pl[k])
        mems["OR_KN"].add(F[k], y[k]); reset.add(F[k], y[k]); rpa.add(F[i], pl[i]); rpk.add(F[k], pl[k])
    kn = y >= 0
    for n in names:
        hit[n].append(100 * (pred[n][kn] == y[kn]).mean())
    print(d, " ".join(f"{n}={hit[n][-1]:.2f}" for n in names[:7]), flush=True)
base = np.mean(hit["BASE"])
res = {n: {"acc": float(np.mean(v)), "d_vs_base": float(np.mean(v) - base), "per_domain": [float(x) for x in v]} for n, v in hit.items()}
res["_run"] = str(RUN)
out = R / "strong_method/logs/d24_proto_ceiling.json"
out.write_text(json.dumps(res, indent=1), encoding="utf-8")
for n in names:
    print(f"{n:14s} ACC {res[n]['acc']:.2f}  d {res[n]['d_vs_base']:+.2f}")

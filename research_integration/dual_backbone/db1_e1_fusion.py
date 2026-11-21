"""DB1-DEV stage E1 (CPU): fusion rules without training, per PROTOCOL_DB1_DEV.md. Labels only for evaluation.

Inputs (same as stage0_analyze.py): $DB0_OUT/<cand>/<stream>/<NN_domain>.npz logits; 5080 P1 cache (DOCO seed 1);
$VRDD_WORK_ROOT/DOCO_SM/runs/main/<stream>/{PO_LR,PO_LR_ALL}/<domain>/outputs.npz (VRDD seed 1). All arrays are in
stream order (P1 sample list), so batch b = samples [64b, 64b+64) and running statistics are causal.
  python -B -m research_integration.dual_backbone.db1_e1_fusion --streams places365 ssb_hard
Output: $DB0_OUT/DB1_E1_RESULTS.json and a table on stdout.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

OUT = Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0"))
P1 = Path(os.environ.get("VRDD_P1_ROOT", "/media/aisya/Data/DOCO_5080/P1CACHE/P1"))
RUNS = Path(os.environ.get("VRDD_WORK_ROOT", "/media/aisya/Data/DOCO_5080/work")) / "DOCO_SM/runs/main"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
CANDS = ["dinov2_l14_lc", "vitl14_clip", "vitl16_augreg"]
B = 64
MOM = 0.99
CLS_RULES = ["BASE", "P50", "LOGP", "CONF", "MINENT"]
DET_RULES = ["BASE", "CAND", "RANK", "ZRUN", "ZRUN_W", "ENS_MSP", "ENS_NEGENT"]
ONLINE_DET = ["BASE", "CAND", "ZRUN", "ZRUN_W", "ENS_MSP", "ENS_NEGENT"]


def logsm(l):
    l = l.astype(np.float64)
    l = l - l.max(1, keepdims=True)
    return l - np.log(np.exp(l).sum(1, keepdims=True))


def lse(l):
    l = l.astype(np.float64)
    m = l.max(1)
    return m + np.log(np.exp(l - m[:, None]).sum(1))


def ent(lp):
    return -(np.exp(lp) * lp).sum(1)


class RunningZ:
    """Causal z-score: batch b is standardised with statistics of batches < b (EMA), then the stats are updated."""

    def __init__(self):
        self.m = None
        self.v = None

    def __call__(self, s):
        out = np.empty_like(s)
        for i in range(0, len(s), B):
            x = s[i:i + B]
            if self.m is None:  # first batch of the whole stream: its own statistics (no earlier data exists)
                self.m, self.v = float(x.mean()), float(x.var()) + 1e-8
            out[i:i + B] = (x - self.m) / np.sqrt(self.v)
            self.m = MOM * self.m + (1 - MOM) * float(x.mean())
            self.v = MOM * self.v + (1 - MOM) * float(x.var())
        return out


def fuse_cls(rule, lpa, lpb):
    if rule == "BASE":
        return lpa
    if rule == "P50":
        return np.log((np.exp(lpa) + np.exp(lpb)) / 2 + 1e-300)
    if rule == "LOGP":
        return (lpa + lpb) / 2
    if rule == "CONF":
        wa, wb = np.exp(-ent(lpa)), np.exp(-ent(lpb))
        w = (wa / (wa + wb))[:, None]
        return np.log(w * np.exp(lpa) + (1 - w) * np.exp(lpb) + 1e-300)
    if rule == "MINENT":
        return np.where((ent(lpa) <= ent(lpb))[:, None], lpa, lpb)
    raise KeyError(rule)


def h(a, u):
    return 2 * a * u / (a + u) if a + u > 0 else 0.0


def analyze(stream, base_name, cand):
    """base_name: VRDD (cls PO_LR, det PO_LR_ALL) or DOCO (P1 logits for both)."""
    za, zb = RunningZ(), RunningZ()
    zaw, zbw = RunningZ(), RunningZ()
    rows = []
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        f = OUT / cand / stream / f"{k}.npz"
        if not f.is_file():
            return None
        zc = np.load(f)
        Lc, y = zc["logits"], zc["labels"]
        z1 = np.load(P1 / stream / "domains" / k / "samples.npz")
        if not np.array_equal(z1["labels"], y):
            raise RuntimeError(f"label order mismatch P1 vs {cand} {stream} {k}")
        if base_name == "DOCO":
            Lcls = Ldet = z1["logits"]
        else:
            o1 = np.load(RUNS / stream / "PO_LR" / k / "outputs.npz")
            o2 = np.load(RUNS / stream / "PO_LR_ALL" / k / "outputs.npz")
            if not (np.array_equal(o1["labels"], y) and np.array_equal(o2["labels"], y)):
                raise RuntimeError(f"label order mismatch VRDD {stream} {k}")
            Lcls, Ldet = o1["logits"], o2["logits"]
        kn = y >= 0
        lpa, lpb = logsm(Lcls), logsm(Lc)
        ea, eb = lse(Ldet), lse(Lc)
        r = {"domain": k}
        fused_lp = {}
        for rule in CLS_RULES:
            lp = fuse_cls(rule, lpa, lpb)
            fused_lp[rule] = lp
            r[f"acc_{rule}"] = float((lp.argmax(1)[kn] == y[kn]).mean())
        lp50 = fused_lp["P50"]
        det = {
            "BASE": ea, "CAND": eb,
            "RANK": rankdata(ea) + rankdata(eb),
            "ZRUN": za(ea) + zb(eb),
            "ZRUN_W": (2 / 3) * zaw(ea) + (1 / 3) * zbw(eb),
            "ENS_MSP": np.exp(lp50).max(1),
            "ENS_NEGENT": -ent(lp50),
        }
        for rule, s in det.items():
            r[f"auc_{rule}"] = float(roc_auc_score(kn, s))
        rows.append(r)
    mean = {key: 100 * float(np.mean([r[key] for r in rows])) for key in rows[0] if key != "domain"}
    hgrid = {}
    for cr in CLS_RULES:
        for dr in DET_RULES:
            hgrid[f"{cr}+{dr}"] = 100 * float(np.mean([h(r[f"acc_{cr}"], r[f"auc_{dr}"]) for r in rows]))
    return {"stream": stream, "base": base_name, "cand": cand, "mean": mean, "H": hgrid, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    ap.add_argument("--cands", nargs="+", default=CANDS)
    a = ap.parse_args()
    res = []
    for cand in a.cands:
        for base in ("VRDD", "DOCO"):
            for st in a.streams:
                r = analyze(st, base, cand)
                if r is not None:
                    res.append(r)
    for cand in a.cands:
        sub = [r for r in res if r["cand"] == cand]
        if not sub:
            continue
        print(f"\n######## candidate {cand}")
        for base in ("VRDD", "DOCO"):
            bs = [r for r in sub if r["base"] == base]
            if not bs:
                continue
            print(f"--- {base} + {cand}  (per stream: " + ", ".join(r["stream"] for r in bs) + "; dev mean last)")
            print("  ACC  " + "  ".join(f"{cr:>7s}" for cr in CLS_RULES))
            for r in bs:
                print(f"  {r['stream'][:9]:9s}" + "".join(f"{r['mean'][f'acc_{cr}']:9.2f}" for cr in CLS_RULES))
            print(f"  {'DEV':9s}" + "".join(f"{np.mean([r['mean'][f'acc_{cr}'] for r in bs]):9.2f}" for cr in CLS_RULES))
            print("  AUROC" + "  ".join(f"{dr:>9s}" for dr in DET_RULES))
            for r in bs:
                print(f"  {r['stream'][:9]:9s}" + "".join(f"{r['mean'][f'auc_{dr}']:11.2f}" for dr in DET_RULES))
            print(f"  {'DEV':9s}" + "".join(f"{np.mean([r['mean'][f'auc_{dr}'] for r in bs]):11.2f}" for dr in DET_RULES))
            hdev = {key: float(np.mean([r["H"][key] for r in bs])) for key in bs[0]["H"]}
            online = {key: v for key, v in hdev.items() if key.split("+")[1] in ONLINE_DET}
            best = sorted(online.items(), key=lambda kv: -kv[1])[:5]
            print("  dev H best online combos: " + "; ".join(f"{key} {v:.2f}" for key, v in best))
            print(f"  dev H reference: BASE+BASE {hdev['BASE+BASE']:.2f}, P50+RANK (DB0, offline) {hdev['P50+RANK']:.2f}")
    (OUT / "DB1_E1_RESULTS.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

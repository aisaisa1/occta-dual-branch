"""A2 Stage D selection (PILOT_PACE_ABL.md A2, amendment A2-1; port_5080/PART4_5080_PROMPT.md Tahap 2), CPU, read-only.

Places365, seed 1, 15 continual domains. For each cell of {reset, persistent} x s in {1, 2, 4, 6.5, 8, 10} (amendment A2-2): per-domain ACC (known),
AUROC of the energy lse(logits) (known vs unknown), H = harmonic mean; cell value = mean over the 15 domains. F alone (no K2,
no DINO). s*_O = argmax_s mean H for each O separately; ties -> the smaller s. RS10 = P1 cache, PS65 = stored PO_LR seed 1.
The interaction (PS65 - RS65) - (PS10 - RS10) etc. is descriptive only.
  python -B -m research_integration.strong_method.lrf_select --p1-root $VRDD_P1_ROOT --runs-root $VRDD_WORK_ROOT/DOCO_SM/runs --out LRF_SELECT.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import hm, logsm, lse

STREAM = "places365"
SCALES = (1.0, 2.0, 4.0, 6.5, 8.0, 10.0)  # amendment A2-2 (= PACE_FINAL_SPEC E3)
SUF = ("10", "20", "40", "65", "80", "100")
CELLS = {"reset": tuple(f"RS{k}" for k in SUF), "persistent": tuple(f"PS{k}" for k in SUF)}
SOURCE = {"RS10": ("p1", None), "PS65": ("run", "PO_LR")}  # existing cells: P1 cache / stored PO_LR


def domain_files(p1, runs, arm):
    kind, alias = SOURCE.get(arm, ("run", arm))
    if kind == "p1":
        return [d / "samples.npz" for d in sorted((p1 / STREAM / "domains").iterdir())]
    root = runs / "main" / STREAM / alias
    out = []
    for d in sorted(root.glob("*_*")):
        c = d / "COMPLETE.json"
        if not (c.is_file() and json.loads(c.read_text()).get("complete")):
            raise SystemExit(f"incomplete run {d}")
        out.append(d / "outputs.npz")
    return out


def metrics(f):
    z = np.load(f)
    L, y = z["logits"], z["labels"]  # as tables_part2: logsm/lse cast to float64
    kn = y >= 0
    acc = 100 * float((logsm(L).argmax(1)[kn] == y[kn]).mean())
    auc = 100 * float(roc_auc_score(kn, lse(L)))
    return {"acc": acc, "auroc": auc, "h": 100 * hm(acc / 100, auc / 100)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1-root", required=True); ap.add_argument("--runs-root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    p1, runs = Path(a.p1_root), Path(a.runs_root)
    grid, per_domain = {}, {}
    for o, arms in CELLS.items():
        for arm, s in zip(arms, SCALES):
            files = domain_files(p1, runs, arm)
            if len(files) != 15:
                raise SystemExit(f"{arm}: {len(files)} domains, expected 15")
            rows = [metrics(f) for f in files]
            per_domain[arm] = rows
            grid[arm] = {"optimizer": o, "s": s, **{m: float(np.mean([r[m] for r in rows])) for m in ("acc", "auroc", "h")},
                         "source": {"RS10": "P1 cache", "PS65": "PO_LR main"}.get(arm, f"{arm} main")}
    sel = {}
    for o, arms in CELLS.items():
        best = arms[0]
        for arm in arms[1:]:  # strict > : ties keep the smaller s
            if grid[arm]["h"] > grid[best]["h"]:
                best = arm
        sel[o] = best
    inter = {f"(PS{t} - RS{t}) - (PS10 - RS10)|{m}": (grid[f"PS{t}"][m] - grid[f"RS{t}"][m]) - (grid["PS10"][m] - grid["RS10"][m])
             for t in SUF[1:] for m in ("acc", "auroc", "h")}
    out = {"spec": "PILOT_PACE_ABL.md A2 (+A2-1), PART4_5080_PROMPT.md Tahap 2", "stream": STREAM, "seed": 1, "domains": 15,
           "rule": "s*_O = argmax_s mean H(F) over 15 domains per O; ties -> smaller s", "grid": grid,
           "arm_reset": sel["reset"], "s_reset": grid[sel["reset"]]["s"], "arm_persistent": sel["persistent"],
           "s_persistent": grid[sel["persistent"]]["s"], "interaction_descriptive": inter, "per_domain": per_domain}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("| O | " + " | ".join(f"s={x:g}" for x in SCALES) + " |\n|---|" + "---|" * len(SCALES))
    for o, arms in CELLS.items():
        print(f"| {o} | " + " | ".join(f"{grid[x]['acc']:.2f}/{grid[x]['auroc']:.2f}/{grid[x]['h']:.2f}" for x in arms) + " |")
    print(json.dumps({k: out[k] for k in ("arm_reset", "s_reset", "arm_persistent", "s_persistent")}))
    print(json.dumps({k: round(v, 3) for k, v in inter.items() if k.endswith("|h")}))


if __name__ == "__main__":
    main()

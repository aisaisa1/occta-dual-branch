"""SM12 screen verdict (PROTOCOL_SM12_MLLATE.md, frozen). CPU only, 5080 runs, Places365 seed 1.
Selection: MLL arm with the higher mean F ACC. PASS iff (a) dACC >= +0.50 vs PO_LR and >= 9/15 domains higher,
(b) no domain ACC < PO_LR - 5 pp, (c) PACE H (F + K2 + DINOv2) >= PACE H with PO_LR - 0.10.
PACE uses the tables_part2 code path (paths, K2, RunningZ, LOGP / ZRUN fusion); gate: the PO_LR PACE rows computed here
equal tables_part2.stream_seed('imagenet_c', 'places365', 1) row 'F+K2+DINOv2' (and 'F', 'F+K2') to 1e-9.
  python -B -m research_integration.strong_method.sm12_analyze --out research_integration/strong_method/SM12_REPORT.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.port_5080 import tables_part2 as T
from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag.final_tables_k2 import K2

ARMS = ("PO_LR_MLL3", "PO_LR_MLL2")
ST, SEED = "places365", 1


def rows_for(arm):
    """Per-domain F / F+K2 / PACE metrics for one F arm (continual K2 and RunningZ state, as tables_part2)."""
    b = T.BENCH["imagenet_c"]; keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    k2, z = K2(), (RunningZ(), RunningZ())
    out = []
    for k in keys:
        zf = T.load_run(b, ST, SEED, arm, k); fd = b["dino"] / ST / f"{k}.npz"
        if zf is None or not fd.is_file():
            return None, f"{arm} {k}: run={zf is not None} DINO={fd.is_file()}"
        y = zf["labels"]; zd = np.load(fd)
        assert np.array_equal(zd["labels"], y), (arm, k)
        L1, Ld = zf["logits"], zd["logits"]
        K1 = k2(L1); lpd, ed = logsm(Ld), lse(Ld); kn = y >= 0
        r = {"domain": k}
        for name, c, s in (("F", logsm(L1), lse(L1)), ("F+K2", logsm(K1), lse(K1)),
                           ("F+K2+DINOv2", (logsm(K1) + lpd) / 2, None)):
            if s is None:
                s = z[0](lse(K1)) + z[1](ed)
            acc = 100 * float((c.argmax(1)[kn] == y[kn]).mean()); u = 100 * float(roc_auc_score(kn, s))
            r[f"{name}|acc"], r[f"{name}|auroc"], r[f"{name}|h"] = acc, u, hm(acc / 100, u / 100) * 100
        out.append(r)
    return out, None


def batch_log(arm):
    """Per-layer loss terms (mean over refine batches) and end-of-domain prompt norm, domains 0 / 7 / 14."""
    d = T.BENCH["imagenet_c"]["runs"] / "main" / ST / arm
    res = {}
    for i in (0, 7, 14):
        (dd,) = [p for p in d.iterdir() if p.name.startswith(f"{i:02d}_")]
        rs = list(csv.DictReader((dd / "batches.csv").open(encoding="utf-8")))
        terms = [list(map(float, r["loss_terms"].split(";"))) for r in rs if r.get("loss_terms")]
        norms = [float(r["saved_prompt_norm"]) for r in rs if r.get("saved_prompt_norm")]
        res[dd.name] = {"loss_terms_mean": np.mean(terms, 0).tolist() if terms else None,
                        "prompt_norm_end": norms[-1] if norms else None, "refine_batches_logged": len(terms)}
    return res


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); a = ap.parse_args()
    out = {"protocol": "PROTOCOL_SM12_MLLATE.md", "stream": ST, "seed": SEED, "machine": T.MACHINE}
    ref, miss = rows_for("PO_LR")
    if ref is None:
        out["BLOCKED"] = f"reference missing: {miss}"; print(json.dumps(out, indent=1)); raise SystemExit(1)
    tp = T.stream_seed("imagenet_c", ST, SEED)
    if tp is None:
        out["BLOCKED"] = f"tables_part2 gate inputs missing: {T.MISSING}"; print(json.dumps(out, indent=1)); raise SystemExit(1)
    gate = max(abs(r[f"{n}|{m}"] - t[f"{n}|{m}"]) for r, t in zip(ref, tp) for n in ("F", "F+K2", "F+K2+DINOv2")
               for m in ("acc", "auroc", "h"))
    out["gate_vs_tables_part2_max_abs_diff"] = gate
    if gate > 1e-9:
        out["BLOCKED"] = "PO_LR PACE rows do not reproduce tables_part2"; print(json.dumps(out, indent=1)); raise SystemExit(1)
    racc = np.array([r["F|acc"] for r in ref])
    out["PO_LR"] = {c: {m: mean(ref, f"{c}|{m}") for m in ("acc", "auroc", "h")} for c in ("F", "F+K2", "F+K2+DINOv2")}
    out["PO_LR"]["F_acc_per_domain"] = racc.tolist()
    out["arms"] = {}
    for arm in ARMS:
        rows, miss = rows_for(arm)
        if rows is None:
            out["arms"][arm] = {"complete": False, "missing": miss}; continue
        v = np.array([r["F|acc"] for r in rows]); dl = v - racc
        met = [json.loads(p.read_text()) for p in sorted((T.BENCH["imagenet_c"]["runs"] / "main" / ST / arm).glob("*/metrics.json"))]
        s = {"complete": True, "F_acc_per_domain": v.tolist(), "dacc_per_domain": dl.tolist(), "dacc_mean": float(dl.mean()),
             "domains_up": int((dl > 0).sum()), "min_dacc": float(dl.min()), "collapse": bool((dl < -5).any()),
             "runtime_s_mean": float(np.mean([m["runtime_s"] for m in met])), "peak_gib": max(m["peak_reserved_gib"] for m in met),
             "batch_log": batch_log(arm)}
        for c in ("F", "F+K2", "F+K2+DINOv2"):
            s[c] = {m: mean(rows, f"{c}|{m}") for m in ("acc", "auroc", "h")}
            s[c]["dH_vs_PO_LR"] = s[c]["h"] - out["PO_LR"][c]["h"]
        ph = np.array([r["F+K2+DINOv2|h"] for r in rows]) - np.array([r["F+K2+DINOv2|h"] for r in ref])
        s["PACE_dH_per_domain"] = ph.tolist(); s["PACE_domains_up"] = int((ph > 0).sum())
        out["arms"][arm] = s
    done = {k: v for k, v in out["arms"].items() if v.get("complete")}
    if len(done) == len(ARMS):
        sel = max(done, key=lambda k: float(np.mean(done[k]["F_acc_per_domain"]))); s = done[sel]
        ok_a = s["dacc_mean"] >= 0.50 and s["domains_up"] >= 9
        ok_b = not s["collapse"]
        ok_c = s["F+K2+DINOv2"]["dH_vs_PO_LR"] >= -0.10
        out.update({"selected": sel, "a": ok_a, "b": ok_b, "c": ok_c, "PASS": bool(ok_a and ok_b and ok_c)})
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

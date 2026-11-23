"""SM11 screen verdict (PROTOCOL_SM11.md, frozen). CPU only, 5080 runs, Places365 seed 1.
Selection: LN arm with higher mean ACC. PASS iff dACC >= +0.50 vs PO_LR, >= 9/15 domains higher, no domain < PO_LR - 5 pp.
  python -B -m research_integration.strong_method.sm11_analyze --p1-root "$VRDD_P1_ROOT" --runs-root "$VRDD_WORK_ROOT/DOCO_SM/runs" --out SM11_REPORT.json
"""
import argparse, json
from pathlib import Path
import numpy as np

ARMS = ("PO_LR_LN3", "PO_LR_LN4")


def acc(p):
    z = np.load(p); y = z["labels"]; k = y >= 0
    return 100 * float((z["logits"].astype(np.float32).argmax(1)[k] == y[k]).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--p1-root", required=True); ap.add_argument("--runs-root", required=True)
    ap.add_argument("--tag", default="main"); ap.add_argument("--stream", default="places365"); ap.add_argument("--out")
    a = ap.parse_args()
    R = Path(a.runs_root) / a.tag / a.stream
    doms = sorted(d.name for d in (R / "PO_LR").iterdir() if (d / "COMPLETE.json").is_file())
    assert len(doms) == 15, doms
    ref = np.array([acc(R / "PO_LR" / d / "outputs.npz") for d in doms])
    from research_integration.port_5080.paired import paired
    out = {"protocol": "PROTOCOL_SM11.md", "domains": doms, "PO_LR_acc": ref.tolist(), "PO_LR_mean": float(ref.mean()), "arms": {}}
    for arm in ARMS:
        ok = all((R / arm / d / "COMPLETE.json").is_file() for d in doms)
        if not ok:
            out["arms"][arm] = {"complete": False}; continue
        v = np.array([acc(R / arm / d / "outputs.npz") for d in doms]); dl = v - ref
        met = [json.loads((R / arm / d / "metrics.json").read_text()) for d in doms]
        out["arms"][arm] = {"complete": True, "acc": v.tolist(), "mean": float(v.mean()), "dacc_mean": float(dl.mean()),
                            "dacc_per_domain": dl.tolist(), "domains_up": int((dl > 0).sum()), "min_dacc": float(dl.min()),
                            "collapse": bool((dl < -5).any()), "ln_drift_end": [m.get("ln_drift_end") for m in met],
                            "runtime_s_mean": float(np.mean([m["runtime_s"] for m in met])),
                            "peak_gib": max(m["peak_reserved_gib"] for m in met),
                            "VRDD_paired": paired(a.p1_root, a.runs_root, a.stream, 1, a.tag, arm, "PO_LR_ALL")}
    done = {k: v for k, v in out["arms"].items() if v.get("complete")}
    if len(done) == len(ARMS):
        sel = max(done, key=lambda k: done[k]["mean"]); s = done[sel]
        out["selected"] = sel
        out["PASS"] = bool(s["dacc_mean"] >= 0.50 and s["domains_up"] >= 9 and not s["collapse"])
    out["VRDD_ref_paired"] = paired(a.p1_root, a.runs_root, a.stream, 1, a.tag, "PO_LR", "PO_LR_ALL")
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

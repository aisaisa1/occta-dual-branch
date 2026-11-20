"""Paired stratified bootstrap and fixed decision for UB-E2 (see PROTOCOL.md)."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
DOMAINS = ("defocus_blur", "glass_blur")
ARMS = ("NONE", "ORACLE_CE", "ORACLE_ID", "FROZEN")
CHECKPOINTS = (1, 5, 10, 20)
PRIMARY = 20
PAIRS = (("ORACLE_CE", "NONE"), ("ORACLE_ID", "NONE"), ("ORACLE_CE", "ORACLE_ID"),
         ("NONE", "FROZEN"), ("ORACLE_CE", "FROZEN"), ("ORACLE_ID", "FROZEN"))
METRICS = ("h", "acc", "auroc", "fa_u", "fr_s")
B, SEED = 10_000, 20261113


def per_sample(logits, labels):
    logits = logits.astype(np.float64)
    logits = logits - logits.max(1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    neg_entropy = (np.exp(logp) * logp).sum(1)
    correct = logits.argmax(1) == labels
    return neg_entropy, correct


def metrics(neg_entropy, correct, mask, k_idx, u_idx):
    acc = correct[k_idx].mean()
    y = np.r_[np.ones(len(k_idx)), np.zeros(len(u_idx))]
    auroc = roc_auc_score(y, np.r_[neg_entropy[k_idx], neg_entropy[u_idx]])
    h = 2 * acc * auroc / (acc + auroc) if acc + auroc else 0.0
    return {"h": h, "acc": acc, "auroc": auroc, "fa_u": mask[u_idx].mean(), "fr_s": (~mask[k_idx]).mean()}


def main():
    rng = np.random.default_rng(SEED)
    point, boots = {}, {}
    validation = {}
    for d in DOMAINS:
        state = json.loads((HERE / "trials" / d / "run_state.json").read_text(encoding="utf-8"))
        assert state["status"] == "EXECUTED" and state["none_window_bitwise_p1"], d
        validation[d] = {k: state[k] for k in ("prefix_batches_bitwise", "none_window_bitwise_p1",
                                               "max_step_norm_rel_dev_vs_none", "probe_known",
                                               "probe_unknown", "elapsed_s")}
        z = np.load(HERE / "trials" / d / "probe_outputs.npz")
        labels = z["labels"]
        known, unknown = np.flatnonzero(labels >= 0), np.flatnonzero(labels < 0)
        draws = [(rng.choice(known, len(known)), rng.choice(unknown, len(unknown))) for _ in range(B)]
        for arm in ARMS:
            for c in CHECKPOINTS:
                ne, corr = per_sample(z[f"{arm}_{c}_logits"], labels)
                mask = z[f"{arm}_{c}_mask"]
                point[(d, arm, c)] = metrics(ne, corr, mask, known, unknown)
                boots[(d, arm, c)] = {m: np.array([metrics(ne, corr, mask, k, u)[m] for k, u in draws])
                                      for m in METRICS} if c == PRIMARY else None
        ne, corr = per_sample(z["pre_logits"], labels)
        point[(d, "PRE", 0)] = metrics(ne, corr, z["pre_mask"], known, unknown)

    rows = []
    for a, b in PAIRS:
        for m in METRICS:
            diffs = {d: boots[(d, a, PRIMARY)][m] - boots[(d, b, PRIMARY)][m] for d in DOMAINS}
            est = {d: point[(d, a, PRIMARY)][m] - point[(d, b, PRIMARY)][m] for d in DOMAINS}
            for scope in DOMAINS + ("macro",):
                if scope == "macro":
                    e, dist = np.mean([est[d] for d in DOMAINS]), np.mean([diffs[d] for d in DOMAINS], axis=0)
                else:
                    e, dist = est[scope], diffs[scope]
                lo, hi = np.percentile(dist, [2.5, 97.5])
                rows.append({"comparison": f"{a}-{b}", "metric": m, "scope": scope,
                             "after_steps": PRIMARY, "estimate": e, "ci95_lo": lo, "ci95_hi": hi,
                             "boot_p_le_0": float((dist <= 0).mean())})
    with (HERE / "UB_PAIRED_BOOTSTRAP.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (HERE / "UB_ALL_RUNS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "arm", "after_steps", *METRICS])
        w.writeheader()
        for (d, arm, c), v in sorted(point.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
            w.writerow({"domain": d, "arm": arm, "after_steps": c, **{m: float(v[m]) for m in METRICS}})
    crit = next(r for r in rows if r["comparison"] == "ORACLE_CE-NONE" and r["metric"] == "h" and r["scope"] == "macro")
    go = crit["estimate"] >= 0.030 and crit["ci95_lo"] > 0
    decision = {"criterion": "macro H(ORACLE_CE)-H(NONE) >= 0.030 and CI95 lower > 0 at 20 steps",
                "estimate": crit["estimate"], "ci95": [crit["ci95_lo"], crit["ci95_hi"]],
                "decision": "PROCEED_TO_STEP_2" if go else "CLOSE_UPDATE_PATH_FOR_BLUR",
                "validation": validation, "bootstrap": {"B": B, "seed": SEED, "stratified": True}}
    (HERE / "UB_DECISION.json").write_text(json.dumps(decision, indent=2, default=float), encoding="utf-8")
    print(json.dumps(decision, indent=2, default=float))


if __name__ == "__main__":
    main()

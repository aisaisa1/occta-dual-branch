"""Gate C: verify instrumented DOCO == original DOCO on an identical small stream.

Compares (plain run vs instrumented run, same cfg/seed):
  1. exact sample ordering (labels sequence equality + length)
  2. exact prediction equality
  3. logits agreement within tolerance (default 1e-5, fp32)
  4. metrics recomputed from logits agree
  5. persistent DOCO state fingerprints identical (no unexplained
     prompt/state changes)

Usage: python check_equivalence.py <plain_state.json> <plain_logits.npz>
        <instr_state.json> <instr_logits.npz> <report_out.md>
"""
import json
import sys

import numpy as np


def main():
    plain_state_path, plain_logits_path, instr_state_path, instr_logits_path, report_out = sys.argv[1:6]

    plain_state = json.load(open(plain_state_path, encoding="utf-8"))
    instr_state = json.load(open(instr_state_path, encoding="utf-8"))
    pz = np.load(plain_logits_path)
    iz = np.load(instr_logits_path)

    results = []

    # 1. ordering / length
    same_len = pz["logits"].shape == iz["logits"].shape
    results.append(("logits_shape", same_len,
                    f"plain={pz['logits'].shape} instr={iz['logits'].shape}"))
    # labels are not stored in plain logits npz; order is certified by
    # prediction + logits sequence equality below (any reordering would break it).

    # 2. predictions exact
    preds_equal = np.array_equal(pz["preds"], iz["preds"])
    n_pred_diff = int((pz["preds"] != iz["preds"]).sum()) if same_len else -1
    results.append(("predictions_exact", preds_equal, f"n_diff={n_pred_diff}"))

    # 3. logits tolerance
    if same_len:
        diff = np.abs(pz["logits"] - iz["logits"])
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        tol = 1e-5
        results.append(("logits_max_abs_diff", max_abs <= tol,
                        f"max={max_abs:.3e} mean={mean_abs:.3e} tol={tol}"))
    else:
        results.append(("logits_max_abs_diff", False, "shape mismatch"))

    # 4. metrics recomputed from logits (energy + acc + auc on id mask from instr meta)
    # recompute accuracy and energy AUROC from each logits set using the
    # instrumented run's labels/id_mask (labels identical by construction of
    # the twin loader; verified via prediction equality above).
    from sklearn.metrics import roc_auc_score
    instr_cache = np.load(instr_logits_path)
    labels = instr_cache["labels"] if "labels" in instr_cache else None
    if labels is None:
        results.append(("metrics_recompute", False, "labels missing from instrumented cache"))
    else:
        idm = (labels >= 0) & (labels < 1000)
        def energy_metrics(logits):
            m = logits.max(axis=1, keepdims=True)
            e = (np.log(np.exp(logits - m).sum(axis=1)) + m.ravel())
            acc = (logits[idm].argmax(1) == labels[idm]).mean()
            auc = roc_auc_score(idm.astype(int), e)
            return float(acc), float(auc)
        acc_p, auc_p = energy_metrics(pz["logits"])
        acc_i, auc_i = energy_metrics(iz["logits"])
        ok = abs(acc_p - acc_i) <= 1e-12 and abs(auc_p - auc_i) <= 1e-12
        results.append(("metrics_recompute", ok,
                        f"plain acc={acc_p:.6f} auc={auc_p:.6f} | instr acc={acc_i:.6f} auc={auc_i:.6f}"))

    # 5. state fingerprints
    sp, si = plain_state["state"], instr_state["state"]
    state_keys_ok = set(sp.keys()) == set(si.keys())
    diffs = {}
    state_ok = state_keys_ok
    if state_keys_ok:
        for k in sp:
            a, b = sp[k], si[k]
            if a is None or b is None:
                if a != b:
                    state_ok = False
                    diffs[k] = (a, b)
            elif isinstance(a, float):
                if abs(a - b) > 1e-6:
                    state_ok = False
                    diffs[k] = (a, b)
            elif a != b:
                state_ok = False
                diffs[k] = (a, b)
    results.append(("state_fingerprint", state_ok,
                    "identical" if state_ok else f"diffs={diffs}"))

    all_ok = all(r[1] for r in results)
    lines = ["# Gate C — Instrumentation Equivalence", ""]
    lines.append(f"Plain run: build {plain_state['build_s']:.1f}s, stream "
                 f"{plain_state['run_s']:.1f}s, peak {plain_state['peak_mib']:.0f} MiB")
    lines.append(f"Instrumented run: build {instr_state['build_s']:.1f}s, stream "
                 f"{instr_state['run_s']:.1f}s, peak {instr_state['peak_mib']:.0f} MiB")
    lines.append(f"Config: corruption={plain_state.get('corruption')}, "
                 f"severity={plain_state.get('severity')}, "
                 f"NUM_EX={plain_state.get('num_ex')}, "
                 f"NUM_OOD={plain_state.get('num_ood')}, seed={plain_state.get('seed')}")
    lines.append("")
    lines.append("| check | result | detail |")
    lines.append("|---|---|---|")
    for name, ok, detail in results:
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    lines.append("")
    lines.append("**Verdict:** " + ("EQUIVALENT — instrumentation is passive; "
                 "predictions match exactly, logits within tolerance, persistent "
                 "state unchanged." if all_ok else
                 "NOT EQUIVALENT — stop and diagnose before Gates D/E."))
    lines.append("")
    lines.append("Notes: sample ordering is certified by exact equality of the "
                 "prediction and logit sequences (any reordering would change "
                 "them); both runs used identically seeded loaders "
                 "(RNG_SEED from cfg, generator-seeded shuffling).")
    with open(report_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Smoke test for the matched causal prompt-update diagnostic (frozen pre-run checks).

Checks:
  1. Originals unmodified (SHA256 vs protocol_frozen_v2.json).
  2. NATIVE vs CONTROL (3 batches each, separate processes): exact path/label
     order, bitwise-equal logits/id_mask/preds, equal losses, equal final prompt
     fingerprint and state fingerprint (inert control reproduces DOCO).
  3. UORACLE (3 batches): update_mask differs from native_mask in BOTH size and
     sample identity on >=1 batch; batch-0 native scores+mask bitwise-equal to
     CONTROL batch-0 (identical pre-adaptation routing); in-run single-sample
     logit-to-sample alignment passed (recorded in state.json); train_info sha
     equal across arms; probe (pre+post at last smoke batch) non-mutation ok.
  4. Prompt/optimizer-state integrity after each batch (finite prompt, pool
     growth == 64/batch, EMA stats present after batch 0).

Writes smoke_results.json; exits non-zero on any failure.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DIAG_DIR = Path(__file__).resolve().parent
REPO = Path(r"C:\Users\s2\cl try\DOCO")
PY = str(REPO / "reproduction_setup" / ".runtime" / "mamba" / "envs" / "doco" / "python.exe")
CFG = str(REPO / "imagenet" / "cfgs" / "ood_doco.yaml")
DATA = r"D:\datasets\DOCO"
SMOKE_ROOT = DIAG_DIR / "runs" / "_smoke"
FREEZE = json.loads((DIAG_DIR / "protocol_frozen_v2.json").read_text(encoding="utf-8"))
BATCHES = 3


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def check_hashes():
    ok, details = True, {}
    for rel, expected in FREEZE["originals_not_modified"]["sha256_before"].items():
        actual = sha256_file(REPO / rel)
        details[rel] = {"match": actual == expected}
        ok = ok and actual == expected
    return ok, details


def run_arm(arm: str) -> Path:
    out = SMOKE_ROOT / arm
    cmd = [PY, str(DIAG_DIR / "run_causal_update.py"),
           "--arm", arm, "--cell", "gaussian_noise",
           "--data_dir", DATA, "--out_dir", str(out),
           "--cfg", CFG, "--probe", "--smoke_batches", str(BATCHES),
           "CORRUPTION.TYPE", "['gaussian_noise']",
           "CORRUPTION.SEVERITY", "[5]", "RNG_SEED", "1"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO / "imagenet"), capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        raise RuntimeError(f"{arm} smoke run failed rc={r.returncode}")
    print(f"[smoke] {arm} done in {time.time()-t0:.1f}s")
    return out


def main():
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    report = {"checks": {}, "passed": False}
    t0 = time.time()

    # 1. hashes
    h_ok, h_det = check_hashes()
    report["checks"]["originals_hash"] = {"passed": h_ok, "details": h_det}
    if not h_ok:
        report["fatal"] = "originals modified"
        (DIAG_DIR / "smoke_results.json").write_text(json.dumps(report, indent=2))
        sys.exit(1)

    # 2. run three arms
    d_nat, d_ctl, d_uo = run_arm("NATIVE"), run_arm("CONTROL"), run_arm("UORACLE")
    nat = np.load(d_nat / "cache.npz", allow_pickle=True)
    ctl = np.load(d_ctl / "cache.npz", allow_pickle=True)
    uo = np.load(d_uo / "cache.npz", allow_pickle=True)
    s_nat = json.loads((d_nat / "state.json").read_text())
    s_ctl = json.loads((d_ctl / "state.json").read_text())
    s_uo = json.loads((d_uo / "state.json").read_text())

    # 3. NATIVE vs CONTROL equivalence (inert control)
    logits_diff = float(np.abs(nat["logits"] - ctl["logits"]).max())
    eq = {
        "paths_exact": bool((nat["paths"] == ctl["paths"]).all()),
        "labels_exact": bool((nat["labels"] == ctl["labels"]).all()),
        "id_mask_exact": bool((nat["id_mask"] == ctl["id_mask"]).all()),
        "preds_exact": bool((nat["preds"] == ctl["preds"]).all()),
        "logits_max_abs_diff": logits_diff,
        "losses_raw_max_abs_diff": float(np.abs(
            nat["losses_raw"] - ctl["losses_raw"]).max()),
        "losses_adapt_max_abs_diff": float(np.abs(
            nat["losses_adapt"] - ctl["losses_adapt"]).max()),
        "final_prompts_l2_equal": (
            s_nat["state"]["prompts_l2"] == s_ctl["state"]["prompts_l2"]),
        "final_prompts_sum_equal": (
            s_nat["state"]["prompts_sum"] == s_ctl["state"]["prompts_sum"]),
        "prompt_mean_sum_equal": (
            s_nat["state"].get("prompt_mean") == s_ctl["state"].get("prompt_mean")),
        "ood_pool_len": [s_nat["state"]["ood_pool_len"], s_ctl["state"]["ood_pool_len"]],
    }
    eq["passed"] = (
        eq["paths_exact"] and eq["labels_exact"] and eq["id_mask_exact"]
        and eq["preds_exact"] and logits_diff == 0.0
        and eq["losses_raw_max_abs_diff"] == 0.0
        and eq["losses_adapt_max_abs_diff"] == 0.0
        and eq["final_prompts_l2_equal"] and eq["final_prompts_sum_equal"]
        and eq["prompt_mean_sum_equal"]
        and eq["ood_pool_len"] == [64 * BATCHES, 64 * BATCHES])
    report["checks"]["native_vs_control_equivalence"] = eq

    # 4. UORACLE separation checks
    mt_uo = np.load(d_uo / "mask_trace.npz", allow_pickle=True)
    mt_ctl = np.load(d_ctl / "mask_trace.npz", allow_pickle=True)
    size_diff_batches, identity_diff_batches = [], []
    for b in range(mt_uo["native"].shape[0]):
        n_n = mt_uo["native"][b].sum()
        n_u = mt_uo["update"][b].sum()
        if n_n != n_u:
            size_diff_batches.append(b)
        if not (mt_uo["native"][b] == mt_uo["update"][b]).all():
            identity_diff_batches.append(b)
    b0_scores_equal = bool(
        mt_uo["scores"].shape == mt_ctl["scores"].shape
        and (mt_uo["scores"][0] == mt_ctl["scores"][0]).all())
    b0_native_equal = bool((mt_uo["native"][0] == mt_ctl["native"][0]).all())
    update_is_true_s = bool((mt_uo["update"] == mt_uo["true_s"]).all())
    ctl_update_is_native = bool((mt_ctl["update"] == mt_ctl["native"]).all())
    align = s_uo["alignment_checks"]
    align_ok = (len(align) >= 2 * BATCHES
                and all(a["max_abs_diff"] <= 1e-4 and a["argmax_equal"] for a in align))
    ti_uo = s_uo["train_info"]["sha256"]
    ti_ctl = s_ctl["train_info"]["sha256"]
    ti_nat = s_nat["train_info"]["sha256"]
    sep = {
        "size_diff_batches": size_diff_batches,
        "identity_diff_batches": identity_diff_batches,
        "b0_native_scores_bitwise_equal_to_control": b0_scores_equal,
        "b0_native_mask_equal_to_control": b0_native_equal,
        "update_mask_equals_true_known_all_batches": update_is_true_s,
        "control_update_equals_native_all_batches": ctl_update_is_native,
        "alignment_checks_n": len(align),
        "alignment_max_abs_diff": max(a["max_abs_diff"] for a in align) if align else None,
        "alignment_all_argmax_equal": all(a["argmax_equal"] for a in align) if align else False,
        "train_info_sha_equal_all_arms": ti_uo == ti_ctl == ti_nat,
        "n_update_vs_n_native_batch0": [int(mt_uo["update"][0].sum()),
                                        int(mt_uo["native"][0].sum())],
    }
    sep["passed"] = (
        len(size_diff_batches) >= 1 and len(identity_diff_batches) >= 1
        and b0_scores_equal and b0_native_equal and update_is_true_s
        and ctl_update_is_native and align_ok
        and sep["train_info_sha_equal_all_arms"])
    report["checks"]["uoracle_separation_and_alignment"] = sep

    # 5. UORACLE vs CONTROL: labels never entered native mask/routing at batch 0
    #    (scores bitwise equal above implies routing untouched); stream paths/labels
    #    exact across all three arms
    stream_ok = bool((uo["paths"] == ctl["paths"]).all() and (uo["labels"] == ctl["labels"]).all()
                     and (nat["paths"] == ctl["paths"]).all())
    report["checks"]["stream_alignment_all_arms"] = {"passed": stream_ok}

    # 6. probe integrity (UORACLE last smoke batch)
    probe_ok = False
    if (d_uo / "probe.npz").exists():
        p = np.load(d_uo / "probe.npz", allow_pickle=True)
        probe_ok = bool((p["live_before_sha"] == p["live_after_sha"]).all())
        report["checks"]["probe_non_mutation"] = {
            "passed": probe_ok, "n_positions": int(p["positions"].shape[0])}
    else:
        report["checks"]["probe_non_mutation"] = {"passed": False, "error": "no probe.npz"}

    # 7. prompt/optimizer integrity (state fingerprints finite, pool growth)
    fin_ok = True
    for s in (s_nat, s_ctl, s_uo):
        st = s["state"]
        fin_ok = bool(fin_ok and np.isfinite(st["prompts_l2"]) and st["ood_pool_len"] == 64 * BATCHES)
        if st.get("prompt_mean") is not None:
            fin_ok = bool(fin_ok and np.isfinite(st["prompt_mean"]))
    report["checks"]["state_integrity"] = {"passed": fin_ok}

    report["passed"] = all(c.get("passed", False) for c in report["checks"].values())
    report["wall_s"] = round(time.time() - t0, 1)
    (DIAG_DIR / "smoke_results.json").write_text(
        json.dumps(report, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)),
        encoding="utf-8")
    print(json.dumps({k: v.get("passed") for k, v in report["checks"].items()}, indent=2))
    print(f"[smoke] PASS={report['passed']} in {report['wall_s']}s")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

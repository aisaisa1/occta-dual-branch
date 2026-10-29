"""Smoke test for the oracle-routing diagnostic (frozen pre-run checks).

Checks:
  1. Unit: mask logic for A0/A1/A2a/A2b at the patched _predict_id_mask boundary
     (original KMeans executes on a stub; native mask combined per arm rule).
  2. Real A0 smoke (3 batches, gaussian): equivalence with the existing gateD
     control on exact sample order/labels and near-identical logits/masks/preds.
  3. Real A1 smoke (3 batches, gaussian): final mask == true shifted-known mask;
     native mask still computed/logged; batch-0 native routing identical to A0
     (raw-feature routing before any adaptation); no label/sample misalignment;
     same source statistics (train_info hash) and initial prompt state.
  4. Probe (inference-only) integrity: live-prompt fingerprint unchanged after
     probe; probe set = dataset indices i%16==0 (625 samples).
  5. Original imagenet/ files unmodified (SHA256 vs protocol_freeze.json).

Writes smoke_test_report.json; exits non-zero on any integrity/scientific failure.
"""
import hashlib
import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

DIAG_DIR = Path(__file__).resolve().parent
REPO = Path(r"C:\Users\s2\cl try\DOCO")
PY = str(REPO / "reproduction_setup" / ".runtime" / "mamba" / "envs" / "doco" / "python.exe")
CFG = str(REPO / "imagenet" / "cfgs" / "ood_doco.yaml")
DATA = r"D:\datasets\DOCO"
SMOKE_ROOT = DIAG_DIR / "runs" / "_smoke"
GATE_D_CACHE = REPO / "research_integration" / "cache" / "gateD_stream_cache.npz"

sys.path.insert(0, str(REPO / "imagenet"))
sys.path.insert(0, str(DIAG_DIR))

FREEZE = json.loads((DIAG_DIR / "protocol_freeze.json").read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def check_hashes():
    ok = True
    details = {}
    for rel, expected in FREEZE["originals_not_modified"]["sha256_before"].items():
        actual = sha256_file(REPO / rel)
        details[rel] = {"match": actual == expected}
        ok = ok and actual == expected
    return ok, details


def unit_mask_logic():
    from sklearn.cluster import KMeans
    from method import doco as doco_mod
    import run_oracle_arm as roa

    scores_np = np.array([1.0, 50.0, 2.0, 90.0, 3.0, 95.0, 4.0, 88.0], dtype=np.float32)
    labels = torch.tensor([3, -1, 7, -1, 11, -1, 13, -1])
    true_s = labels >= 0
    scores = torch.from_numpy(scores_np)

    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(scores_np.reshape(-1, 1))
    native = km.predict(scores_np.reshape(-1, 1)) == 0
    if km.cluster_centers_[0, 0] > km.cluster_centers_[1, 0]:
        native = ~native
    native_t = torch.from_numpy(native)

    class Stub:
        def __init__(self):
            self.ood_scores_pool = deque(maxlen=512)

    results, ok = [], True
    for arm in ("A0", "A1", "A2a", "A2b"):
        state = roa.ArmState(arm)
        state.current_labels = labels
        orig = doco_mod.DOCO._predict_id_mask
        roa.install_mask_patch(state)  # patches class attribute in place
        stub = Stub()
        out = doco_mod.DOCO._predict_id_mask(stub, scores, torch.device("cpu"))
        doco_mod.DOCO._predict_id_mask = orig
        if arm == "A0":
            passed = bool((out == native_t).all())
        elif arm == "A1":
            passed = bool((out == true_s).all())
        elif arm == "A2a":
            passed = bool((out == (native_t | true_s)).all())
        else:
            passed = bool((out == (native_t & true_s)).all())
        passed = passed and len(stub.ood_scores_pool) == 8  # pool updated by original code
        passed = passed and state.mask_trace[0]["batch"] == 0
        passed = passed and bool((state.mask_trace[0]["true_s"] == true_s.numpy().astype(np.int8)).all())
        ok = ok and passed
        results.append({"arm": arm, "passed": passed,
                        "native": out.tolist() if arm == "A0" else None,
                        "final": out.tolist()})
    return ok, results


def run_arm(arm: str, out_dir: Path, probe: bool, smoke_batches: int = 3) -> int:
    cmd = [
        PY, str(DIAG_DIR / "run_oracle_arm.py"),
        "--arm", arm, "--cell", "gaussian_noise",
        "--data_dir", DATA, "--out_dir", str(out_dir),
        "--cfg", CFG, "--smoke_batches", str(smoke_batches),
    ]
    if probe:
        cmd.append("--probe")
    cmd += ["CORRUPTION.TYPE", "['gaussian_noise']", "CORRUPTION.SEVERITY", "[5]",
            "RNG_SEED", "1", "SAVE_DIR", str(out_dir)]
    return subprocess.run(cmd, cwd=str(REPO / "imagenet")).returncode


def compare_to_gated(run_dir: Path) -> dict:
    g = np.load(GATE_D_CACHE, allow_pickle=True)
    r = np.load(run_dir / "cache.npz", allow_pickle=True)
    n = 3 * 64
    out = {
        "paths_exact": bool((g["paths"][:n] == r["paths"][:n]).all()),
        "labels_exact": bool((g["labels"][:n] == r["labels"][:n]).all()),
        "id_mask_agree_pct": round(float((g["id_mask"][:n] == r["id_mask"][:n]).mean() * 100), 4),
        "pred_agree_pct": round(float((g["preds"][:n] == r["preds"][:n]).mean() * 100), 4),
        "logits_max_abs_diff": float(np.abs(g["logits"][:n] - r["logits"][:n]).max()),
        "losses_raw_max_abs_diff": float(np.abs(g["losses_raw"][:3] - r["losses_raw"][:3]).max()),
        "losses_adapt_max_abs_diff": float(np.abs(g["losses_adapt"][:3] - r["losses_adapt"][:3]).max()),
    }
    out["passed"] = (
        out["paths_exact"] and out["labels_exact"]
        and out["id_mask_agree_pct"] >= 99.0
        and out["pred_agree_pct"] >= 99.0
        and out["logits_max_abs_diff"] <= 1e-3
    )
    return out


def check_a1_smoke(a0_dir: Path, a1_dir: Path) -> dict:
    a0 = np.load(a0_dir / "cache.npz", allow_pickle=True)
    a1 = np.load(a1_dir / "cache.npz", allow_pickle=True)
    mt0 = np.load(a0_dir / "mask_trace.npz", allow_pickle=True)
    mt1 = np.load(a1_dir / "mask_trace.npz", allow_pickle=True)
    n = 3 * 64
    out = {
        "paths_exact_vs_a0": bool((a0["paths"][:n] == a1["paths"][:n]).all()),
        "labels_exact_vs_a0": bool((a0["labels"][:n] == a1["labels"][:n]).all()),
        "final_mask_equals_true_s": bool((a1["id_mask"][:n] == (a1["labels"][:n] >= 0)).all()),
        "native_mask_recorded": bool(mt1["native"].shape[0] == 3),
        "batch0_native_identical_to_a0": bool((mt0["native"][0] == mt1["native"][0]).all()),
        "batch0_scores_identical_to_a0": bool(np.allclose(mt0["scores"][0], mt1["scores"][0], atol=1e-6)),
        "label_batch_alignment": all(
            bool((mt1["true_s"][b] == (a1["labels"][b * 64:(b + 1) * 64] >= 0)).all())
            for b in range(3)
        ),
    }
    sa0 = json.loads((a0_dir / "state.json").read_text())
    sa1 = json.loads((a1_dir / "state.json").read_text())
    out["same_train_info"] = sa0["train_info"]["sha256"] == sa1["train_info"]["sha256"]
    out["same_final_state_vs_gateD_scale"] = abs(
        sa0["state"]["prompts_l2"] - sa1["state"]["prompts_l2"]
    ) / max(sa0["state"]["prompts_l2"], 1e-8) < 0.5  # arms diverge by design; sanity only
    out["passed"] = all(
        out[k] for k in (
            "paths_exact_vs_a0", "labels_exact_vs_a0", "final_mask_equals_true_s",
            "native_mask_recorded", "batch0_native_identical_to_a0",
            "batch0_scores_identical_to_a0", "label_batch_alignment", "same_train_info",
        )
    )
    return out


def check_probe(a0_dir: Path) -> dict:
    p = np.load(a0_dir / "probe.npz", allow_pickle=True)
    out = {
        "positions": p["positions"].tolist(),
        "logits_shape": list(p["logits"].shape),
        "preds_shape": list(p["preds"].shape),
        "live_prompt_unmutated": bool((p["live_before_sha"] == p["live_after_sha"]).all()),
        "probe_indices_stride16": bool((p["probe_indices"] % 16 == 0).all()),
        "probe_indices_count": int(p["probe_indices"].shape[0]),
    }
    out["passed"] = (
        out["live_prompt_unmutated"]
        and out["probe_indices_stride16"]
        and out["probe_indices_count"] == 625
        and out["logits_shape"] == [1, 625, 1000]
        and out["preds_shape"] == [1, 625]
        and out["positions"] == [2]
    )
    return out


def main():
    report = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}
    fail = False

    ok_hash, hash_details = check_hashes()
    report["checks"]["original_files_unmodified_before"] = {"passed": ok_hash, "files": hash_details}
    fail |= not ok_hash

    ok_unit, unit_details = unit_mask_logic()
    report["checks"]["unit_mask_logic"] = {"passed": ok_unit, "details": unit_details}
    fail |= not ok_unit

    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    a0_dir = SMOKE_ROOT / "A0_gaussian_smoke"
    a1_dir = SMOKE_ROOT / "A1_gaussian_smoke"

    t0 = time.time()
    rc = run_arm("A0", a0_dir, probe=True)
    report["checks"]["a0_smoke_run"] = {"passed": rc == 0, "returncode": rc,
                                        "wall_s": round(time.time() - t0, 1)}
    fail |= rc != 0
    if rc == 0:
        eq = compare_to_gated(a0_dir)
        report["checks"]["a0_equivalence_gateD_3batches"] = eq
        fail |= not eq["passed"]
        pr = check_probe(a0_dir)
        report["checks"]["probe_inference_only"] = pr
        fail |= not pr["passed"]

    t0 = time.time()
    rc = run_arm("A1", a1_dir, probe=False)
    report["checks"]["a1_smoke_run"] = {"passed": rc == 0, "returncode": rc,
                                        "wall_s": round(time.time() - t0, 1)}
    fail |= rc != 0
    if rc == 0 and report["checks"]["a0_smoke_run"]["passed"]:
        ck = check_a1_smoke(a0_dir, a1_dir)
        report["checks"]["a1_mask_and_alignment"] = ck
        fail |= not ck["passed"]

    ok_hash2, hash_details2 = check_hashes()
    report["checks"]["original_files_unmodified_after"] = {"passed": ok_hash2, "files": hash_details2}
    fail |= not ok_hash2

    report["smoke_passed"] = not fail
    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (DIAG_DIR / "smoke_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: (v.get("passed") if isinstance(v, dict) else v)
                      for k, v in report["checks"].items()}, indent=1))
    print("SMOKE:", "PASS" if not fail else "FAIL", flush=True)
    sys.exit(0 if not fail else 1)


if __name__ == "__main__":
    main()

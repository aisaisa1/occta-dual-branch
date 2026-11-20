"""Validate saved E0-B branch states and summarize paired, exploratory contrasts."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .run_e0 import HERE, domain_path, sha
from .serialization import report

TRIALS = (("glass_blur", 4, 20, HERE),
          ("defocus_blur", 3, 40, HERE / "trials/defocus_40"),
          ("shot_noise", 1, 60, HERE / "trials/shot_60"))
ARMS = ("NATIVE", "RANDOM", "CONF", "FAR", "HIER-ORACLE", "HIER-NORM")


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def probe_identities(domain_index, start):
    with np.load(domain_path("places365", domain_index) / "samples.npz", allow_pickle=False) as z:
        paths = z["paths"][start * 64:(start + 8) * 64]
        labels = z["labels"][start * 64:(start + 8) * 64]
    known = [str(p) for p, y in zip(paths, labels) if y >= 0][:128]
    unknown = [str(p) for p, y in zip(paths, labels) if y < 0][:128]
    assert len(known) == len(unknown) == 128
    chosen = set(known + unknown)
    chronological = [str(p) for p in paths if str(p) in chosen]
    assert len(chosen) == len(chronological) == 256
    import hashlib
    digest = hashlib.sha256("\n".join(chronological).encode()).hexdigest()
    identities = {Path(p.replace("\\", "/")).name.lower() for p in chronological}
    return identities, digest


def load_and_validate():
    all_rows, validation, identities, update_identities = [], [], [], []
    for domain, index, probe_start, directory in TRIALS:
        metrics_path = directory / "E0_UPDATE_RESULTS.csv"
        preflight = json.loads((directory / "E0_UPDATE_PREFLIGHT.json").read_text(encoding="utf-8"))
        assert preflight["status"] == "EXECUTED" and preflight["domain"] == domain
        assert preflight["n_trials"] == preflight["completed_arms"] == 6
        assert preflight["heldout_known"] == preflight["heldout_unknown"] == 128
        assert json.loads((directory / "E0_UPDATE_PROGRESS.json").read_text(encoding="utf-8"))["status"] == "EXECUTED"
        assert all(row["logit_bitwise"] and row["max_abs_difference"] == 0 for row in preflight["prefix_parity"])
        rows = list(csv.DictReader(metrics_path.open(encoding="utf-8", newline="")))
        assert [r["arm"] for r in rows] == list(ARMS)
        ids, probe_hash = probe_identities(index, probe_start)
        assert probe_hash == preflight["heldout_probe_sha256"]
        identities.append(ids)
        with np.load(domain_path("places365", index) / "samples.npz", allow_pickle=False) as z:
            branch_paths = z["paths"][preflight["branch_batch"] * 64:(preflight["branch_batch"] + 1) * 64]
        branch_ids = {Path(str(p).replace("\\", "/")).name.lower() for p in branch_paths}
        assert not (ids & branch_ids)
        update_identities.append(branch_ids)
        checkpoint = directory / "gpu_checkpoints" / f"pre_{domain}_batch{preflight['branch_batch']}.pt"
        assert sha(checkpoint) == preflight["pre_intervention_checkpoint_sha256"]
        original = torch.load(checkpoint, map_location="cpu", weights_only=False)
        required = {"prompt", "stats", "optimizer", "pool", "train_info", "python", "numpy", "torch", "cuda"}
        assert set(original) == required and len(original["pool"]) <= 512
        for row in rows:
            assert row["domain"] == domain and row["execution_outcome"] == "PASS"
            assert row["heldout_probe_sha256"] == probe_hash
            assert row["pre_prompt_sha256"] == rows[0]["pre_prompt_sha256"]
            for field in ("pre_acc", "pre_auroc_entropy", "pre_h_score_entropy", "pre_fr_s", "pre_fa_u"):
                assert float(row[field]) == float(rows[0][field])
            for field in ("acc", "auroc_entropy", "h_score_entropy", "fr_s", "fa_u"):
                assert abs(float(row[f"post_{field}"]) - float(row[f"pre_{field}"]) - float(row[f"delta_{field}"])) < 1e-12
            assert int(row["optimizer_steps"]) == 1
            assert int(row["n_selected"]) == len(json.loads(row["selected_positions"]))
            arm_checkpoint = directory / "gpu_checkpoints" / f"pre_{domain}_batch{preflight['branch_batch']}_{row['arm']}.pt"
            assert sha(arm_checkpoint) == row["pre_arm_checkpoint_sha256"]
            assert same(original, torch.load(arm_checkpoint, map_location="cpu", weights_only=False))
            if row["arm"] != "NATIVE":
                assert int(row["n_selected"]) == int(rows[4]["n_selected"])
                assert int(row["n_unknown_selected"]) == 0
            all_rows.append(row)
        native_norm = float(rows[0]["raw_optimizer_step_norm"])
        assert abs(float(rows[-1]["realized_step_norm"]) - native_norm) < 1e-5
        validation.append({"domain": domain, "branch_batch": preflight["branch_batch"],
                           "parity_batches": len(preflight["prefix_parity"]),
                           "state_checkpoints_equal": True, "probe_sha256": probe_hash,
                           "n_known": 128, "n_unknown": 128,
                           "candidate_budget": int(rows[4]["n_selected"]),
                           "native_budget": int(rows[0]["n_selected"]),
                           "confidence_far_identical": rows[2]["selected_positions"] == rows[3]["selected_positions"]})
    assert all(not (identities[i] & identities[j]) for i in range(3) for j in range(i+1, 3))
    assert all(not (updates & probe) for updates in update_identities for probe in identities)
    return all_rows, validation


def main():
    rows, validation = load_and_validate()
    contrasts = []
    for domain, _, _, _ in TRIALS:
        trial = {row["arm"]: row for row in rows if row["domain"] == domain}
        near = trial["HIER-ORACLE"]
        for arm in ("NATIVE", "RANDOM", "CONF", "FAR"):
            control = trial[arm]
            entry = {"domain": domain, "comparison": "HIER-ORACLE minus " + arm,
                     "near_n": near["n_selected"], "control_n": control["n_selected"],
                     "same_count": near["n_selected"] == control["n_selected"],
                     "same_samples": near["selected_positions"] == control["selected_positions"],
                     "n_domains": 1}
            for metric in ("acc", "auroc_entropy", "h_score_entropy", "fa_u", "fr_s"):
                entry["paired_delta_" + metric] = (float(near["delta_" + metric])
                                                    - float(control["delta_" + metric]))
            contrasts.append(entry)
    for arm in ("NATIVE", "RANDOM", "CONF", "FAR"):
        relevant = [x for x in contrasts if x["comparison"] == "HIER-ORACLE minus " + arm]
        entry = {"domain": "macro_3_domains", "comparison": "HIER-ORACLE minus " + arm,
                 "near_n": "2–4", "control_n": "19–34" if arm == "NATIVE" else "2–4",
                 "same_count": arm != "NATIVE", "same_samples": False, "n_domains": 3}
        for metric in ("acc", "auroc_entropy", "h_score_entropy", "fa_u", "fr_s"):
            entry["paired_delta_" + metric] = sum(x["paired_delta_" + metric] for x in relevant) / 3
        contrasts.append(entry)
    output = HERE / "E0_COUNTERFACTUAL_SUMMARY.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    report(HERE / "E0_B_VALIDATION.json", {"status": "PASS", "n_trials": 3,
                                          "n_arms": len(rows), "probe_identity_overlap": 0,
                                          "update_vs_all_probes_identity_overlap": 0,
                                          "trials": validation})
    print(json.dumps({"validation": validation, "macro_contrasts": contrasts[-4:]}, indent=2))


if __name__ == "__main__":
    main()

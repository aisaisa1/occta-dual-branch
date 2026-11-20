"""Independently validate E1 state/metric contracts and write paired contrasts."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from research_integration.hguc_e0.run_e0 import HERE as E0, sha
from research_integration.hguc_e0.serialization import report
from research_integration.hguc_e1.run_e1 import ARMS, CONDITIONS, HERE, same

METRICS = ("acc", "auroc_entropy", "h_score_entropy", "fa_u", "fr_s")


def main():
    trials, contrasts = [], []
    for domain, (_, batch, start, prior) in CONDITIONS.items():
        directory = HERE / "trials" / domain
        preflight = json.loads((directory / "preflight.json").read_text(encoding="utf-8"))
        assert preflight["status"] == "EXECUTED" and preflight["a0_cached_logits_bitwise"]
        assert preflight["branch_batch"] == batch and preflight["arms_completed"] == len(ARMS)
        rows = list(csv.DictReader((directory / "results.csv").open(encoding="utf-8", newline="")))
        assert [r["arm"] for r in rows] == list(ARMS)
        past = json.loads((prior / "E0_UPDATE_PREFLIGHT.json").read_text(encoding="utf-8"))
        assert preflight["checkpoint_sha256"] == past["pre_intervention_checkpoint_sha256"]
        assert preflight["e0_probe_sha256"] == past["heldout_probe_sha256"]
        old_snapshot = torch.load(past["pre_intervention_checkpoint"], map_location="cpu", weights_only=False)
        for row in rows:
            checkpoint = directory / f"pre_{row['arm']}.pt"
            assert sha(checkpoint) == row["pre_checkpoint_sha256"]
            assert same(old_snapshot, torch.load(checkpoint, map_location="cpu", weights_only=False))
            assert row["outcome"] == "PASS" and int(row["optimizer_steps"]) == 1
            assert int(row["native_admitted"]) == int(rows[0]["native_admitted"])
            assert row["pre_prompt_sha256"] == rows[0]["pre_prompt_sha256"]
            assert row["probe_sha256"] == preflight["e0_probe_sha256"]
            for metric in METRICS:
                assert float(row[f"pre_{metric}"]) == float(rows[0][f"pre_{metric}"])
                assert abs(float(row[f"post_{metric}"]) - float(row[f"pre_{metric}"])
                           - float(row[f"delta_{metric}"])) < 1e-12
            for risk in ("hier", "flat"):
                for field in ("violations", "mean_shortfall", "mean_margin"):
                    assert float(row[f"pre_{risk}_{field}"]) == float(rows[0][f"pre_{risk}_{field}"])
                    assert np.isfinite(float(row[f"post_{risk}_{field}"]))
            assert np.isfinite(float(row["live_step_norm"])) and float(row["live_step_norm"]) > 0
        old_native = next(r for r in csv.DictReader((prior / "E0_UPDATE_RESULTS.csv").open(encoding="utf-8"))
                          if r["arm"] == "NATIVE")
        for metric in METRICS:
            assert float(old_native[f"pre_{metric}"]) == float(rows[0][f"pre_{metric}"])
            assert float(old_native[f"post_{metric}"]) == float(rows[0][f"post_{metric}"])
        assert abs(float(rows[-1]["live_step_norm"]) - float(rows[2]["live_step_norm"])) < 1e-5
        assert all(float(r["total_grad_cosine_native"]) < .999 for r in rows[1:4])
        assert all(r["post_prompt_sha256"] != rows[0]["post_prompt_sha256"] for r in rows[1:4])
        by_arm = {r["arm"]: r for r in rows}
        for other in ("A0", "A1", "A2", "A4"):
            arm, control = by_arm["A3"], by_arm[other]
            result = {"domain": domain, "comparison": f"A3_minus_{other}", "branch_batch": batch,
                      "native_admitted": int(arm["native_admitted"]), "n_domains": 1,
                      "a3_step_norm": float(arm["live_step_norm"]),
                      "control_step_norm": float(control["live_step_norm"])}
            for metric in METRICS:
                result[f"paired_delta_{metric}"] = (float(arm[f"delta_{metric}"])
                                                    - float(control[f"delta_{metric}"]))
            contrasts.append(result)
        trials.append({"domain": domain, "native_admitted": int(rows[0]["native_admitted"]),
                       "source_exemplars": len(preflight["source_classes"]),
                       "a0_p1_cache_bitwise": True, "a0_e0_metrics_exact": True,
                       "pre_arm_states_equal": True, "native_masks_equal": True,
                       "peak_cuda_mib": max(float(r["cuda_peak_mib"]) for r in rows),
                       "elapsed_s": float(preflight["elapsed_s"])})
    for other in ("A0", "A1", "A2", "A4"):
        sub = [x for x in contrasts if x["comparison"] == f"A3_minus_{other}"]
        macro = {"domain": "macro_3_domains", "comparison": f"A3_minus_{other}",
                 "branch_batch": "varies", "native_admitted": "19–34", "n_domains": 3,
                 "a3_step_norm": sum(x["a3_step_norm"] for x in sub) / 3,
                 "control_step_norm": sum(x["control_step_norm"] for x in sub) / 3}
        for metric in METRICS:
            macro[f"paired_delta_{metric}"] = sum(x[f"paired_delta_{metric}"] for x in sub) / 3
        contrasts.append(macro)
    with (HERE / "E1_PAIRED_OUTCOMES.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    report(HERE / "E1_VALIDATION.json", {"status": "PASS", "n_domains": 3, "n_arm_results": 15,
                                          "shared_seed": 1, "independent_seeds": 1,
                                          "trials": trials})
    print(json.dumps({"trials": trials, "macro_contrasts": contrasts[-4:]}, indent=2))


if __name__ == "__main__":
    main()

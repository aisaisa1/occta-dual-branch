"""S2 — Two-domain continual state-carry probe (gaussian_noise -> shot_noise).

One model lifecycle, native reset semantics (reset only at i_x==0).
Reduced subsets: 512 ID + 512 OOD per domain, seed 1, bs 64 (16 batches/domain).

Captures boundary snapshots at:
  B0: after model build / before domain 0
  B1: end of gaussian_noise (after last batch)
  B2: before first shot_noise batch (after loader build; model NOT rebuilt)
  B3: after first shot_noise batch
  B4: end of shot_noise

Paired control: cold-start shot_noise-only run with identical subset/seed.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import continual_config as CC  # noqa: E402
import continual_common as U  # noqa: E402

OUT = CC.OUT_ROOT
LOGS = OUT / "progress" / "logs" / "s2"
CONT_DIR = OUT / "progress" / "s2_continual"
COLD_DIR = OUT / "progress" / "s2_coldstart"
PROBE_CORRUPTIONS = ["gaussian_noise", "shot_noise"]
NUM = 512


def opts_for(corruptions, benchmark="imagenet_c", ood="places365", severity=5, n=NUM):
    return CC.base_opts(benchmark, ood, severity, corruptions, n, n)


def run_two_domain_continual():
    LOGS.mkdir(parents=True, exist_ok=True)
    CONT_DIR.mkdir(parents=True, exist_ok=True)
    cfg, cli_args = U.load_cfg(opts_for(PROBE_CORRUPTIONS), CONT_DIR)
    model, build_s = U.build_native_model(cfg, cli_args)
    capture = U.install_capture(model)
    counters = U.install_adaptation_counters(model)
    device = torch.device("cuda")
    model_obj_id = id(model)
    wrapped_obj_id = id(model.model)

    snapshots = []
    domain_results = {}
    boundary_log = []

    # B0: before any domain
    snapshots.append(U.boundary_snapshot(model, extra={"tag": "B0_after_build"}))

    for i_x, corr in enumerate(PROBE_CORRUPTIONS):
        reset_ev = U.reset_model_if_needed(model, i_x)
        boundary_log.append({"corruption_index": i_x, "corruption": corr, **reset_ev})
        print(f"[s2] domain {i_x} {corr}: {reset_ev['event']}", flush=True)

        if i_x > 0:
            # B2: immediately before first batch of domain 1
            # (after loader construction; model untouched)
            severity = int(cfg.CORRUPTION.SEVERITY[0])
            loader, combined = U.build_path_loader(
                cfg, severity, corr, num_workers=0
            )
            snap_pre = U.boundary_snapshot(model, extra={
                "tag": f"B2_pre_{corr}",
                "model_same_object": id(model) == model_obj_id,
                "wrapped_same_object": id(model.model) == wrapped_obj_id,
                "bootstrap_count_so_far": counters["bootstrap"],
                "refine_count_so_far": counters["refine"],
            })
            snapshots.append(snap_pre)
            # Verify equality with B1 (end of previous domain)
            b1 = snapshots[-2]
            pool_equal = snap_pre["ood_pool_sha256"] == b1["ood_pool_sha256"]
            adapted_equal = (
                snap_pre["adapted_prompt_stats_present"]
                == b1["adapted_prompt_stats_present"]
                and (
                    not snap_pre["adapted_prompt_stats_present"]
                    or snap_pre["adapted_prompt_stats"]["prompt"]["sha256_1e5"]
                    == b1["adapted_prompt_stats"]["prompt"]["sha256_1e5"]
                )
            )
            boundary_log.append({
                "tag": "boundary_equality_before_first_update",
                "pool_equal_to_end_prev": pool_equal,
                "adapted_prompt_equal_to_end_prev": adapted_equal,
                "model_same_object": id(model) == model_obj_id,
            })
            print(
                f"[s2] pre-{corr} boundary: pool_equal={pool_equal} "
                f"prompt_equal={adapted_equal} pool_len={snap_pre['ood_pool_len']}",
                flush=True,
            )
            # B3: capture AFTER the first batch of this domain, inside the SAME
            # single trajectory (no extra forward, no re-run of batch 0).
            orig_forward = model.forward
            state_b3 = {"done": False}

            def first_batch_forward(x, _orig=orig_forward, _st=state_b3):
                out = _orig(x)
                if not _st["done"]:
                    _st["done"] = True
                    snapshots.append(U.boundary_snapshot(model, extra={
                        "tag": f"B3_post_first_batch_{corr}",
                        "bootstrap_count": counters["bootstrap"],
                        "refine_count": counters["refine"],
                        "route_src_first_batch":
                            capture["route_src"][-1] if capture["route_src"] else None,
                    }))
                    print(
                        f"[s2] post-first-batch {corr}: bootstrap_total="
                        f"{counters['bootstrap']} refine_total={counters['refine']} "
                        f"route={capture['route_src'][-1] if capture['route_src'] else None}",
                        flush=True,
                    )
                return out

            model.forward = first_batch_forward
        else:
            severity = int(cfg.CORRUPTION.SEVERITY[0])
            loader, combined = U.build_path_loader(
                cfg, severity, corr, num_workers=0
            )

        # Full domain run (single trajectory; first-batch B3 fires inside)
        capture["raw_cls"].clear()
        capture["comp_cls"].clear()
        capture["max_cos"].clear()
        capture["route_src"].clear()
        boot_before = counters["bootstrap"]
        refine_before = counters["refine"]

        result = U.run_domain(
            model, loader, combined, device,
            domain_tag=corr, capture=capture,
        )
        if i_x > 0:
            model.forward = orig_forward  # remove first-batch wrapper
        domain_results[corr] = result
        snap_end = U.boundary_snapshot(model, extra={
            "tag": f"B{1 if i_x == 0 else 4}_end_{corr}",
            "bootstrap_count": counters["bootstrap"],
            "refine_count": counters["refine"],
            "bootstrap_delta": counters["bootstrap"] - boot_before,
            "refine_delta": counters["refine"] - refine_before,
            "route_src_batches": result["route_src_per_batch"],
        })
        snapshots.append(snap_end)
        U.save_domain_npz(CONT_DIR / f"continual_{corr}_cache.npz", result)
        print(
            f"[s2] {corr} done: batches={result['batches']} n={result['n_samples']} "
            f"boot_delta={counters['bootstrap']-boot_before} "
            f"refine_delta={counters['refine']-refine_before} "
            f"run_s={result['run_s']:.1f}",
            flush=True,
        )

    # Final state
    U.write_json(CONT_DIR / "continual_state.json", {
        "state": U.state_fingerprint(model),
        "build_s": build_s,
        "counters": counters,
        "model_obj_id_same": id(model) == model_obj_id,
        "wrapped_obj_id_same": id(model.model) == wrapped_obj_id,
        "domain_results": {
            c: {
                "batches": domain_results[c]["batches"],
                "n_samples": domain_results[c]["n_samples"],
                "run_s": domain_results[c]["run_s"],
                "peak_mib": domain_results[c]["peak_mib"],
            } for c in domain_results
        },
    })
    np.save(CONT_DIR / "continual_final_prompts.npy",
            model.model.prompts.detach().float().cpu().numpy())
    U.write_json(CONT_DIR / "boundary_snapshots.json", snapshots)
    U.write_json(CONT_DIR / "boundary_log.json", boundary_log)
    print("[s2] continual probe complete", flush=True)
    return counters, snapshots, boundary_log


def run_coldstart_control():
    """Fresh model, shot_noise only, identical subset/seed/order."""
    COLD_DIR.mkdir(parents=True, exist_ok=True)
    cfg, cli_args = U.load_cfg(opts_for(["shot_noise"]), COLD_DIR)
    model, build_s = U.build_native_model(cfg, cli_args)
    capture = U.install_capture(model)
    counters = U.install_adaptation_counters(model)
    severity = int(cfg.CORRUPTION.SEVERITY[0])
    loader, combined = U.build_path_loader(cfg, severity, "shot_noise", num_workers=0)
    result = U.run_domain(
        model, loader, combined, torch.device("cuda"),
        domain_tag="shot_noise_cold", capture=capture,
    )
    U.save_domain_npz(COLD_DIR / "coldstart_shot_noise_cache.npz", result)
    U.write_json(COLD_DIR / "coldstart_state.json", {
        "state": U.state_fingerprint(model),
        "build_s": build_s,
        "counters": counters,
        "batches": result["batches"],
        "n_samples": result["n_samples"],
        "run_s": result["run_s"],
    })
    print(
        f"[s2] cold-start shot_noise done: batches={result['batches']} "
        f"bootstrap={counters['bootstrap']} refine={counters['refine']}",
        flush=True,
    )
    return counters, result


def compare_and_report(continual_counters, snapshots, boundary_log):
    cont = np.load(CONT_DIR / "continual_shot_noise_cache.npz")
    cold = np.load(COLD_DIR / "coldstart_shot_noise_cache.npz")
    cont_g = np.load(CONT_DIR / "continual_gaussian_noise_cache.npz")
    cont_state = json.loads((CONT_DIR / "continual_state.json").read_text(encoding="utf-8"))
    cold_state = json.loads((COLD_DIR / "coldstart_state.json").read_text(encoding="utf-8"))

    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    # --- state carry checks ---
    add("no_model_rebuild", cont_state["model_obj_id_same"] and cont_state["wrapped_obj_id_same"],
        f"model_same={cont_state['model_obj_id_same']} wrapped_same={cont_state['wrapped_obj_id_same']}")

    b2 = next(s for s in snapshots if s.get("tag", "").startswith("B2_pre"))
    b1 = next(s for s in snapshots if s.get("tag", "").startswith("B1_end") or
              (s.get("tag", "").startswith("B") and "end_gaussian" in s.get("tag", "")))
    # fall back: second-to-last before B2 is end of gaussian
    if "B1_end" not in b1.get("tag", "") and "end_gaussian" not in b1.get("tag", ""):
        # find snapshot with tag end_gaussian_noise
        b1 = next(s for s in snapshots if "end_gaussian_noise" in s.get("tag", ""))

    add("adapted_prompt_present_at_boundary",
        b2["adapted_prompt_stats_present"] and b2["adapted_prompt_stats"] is not None,
        f"present={b2['adapted_prompt_stats_present']}")

    add("kmeans_pool_carried_full",
        b2["ood_pool_len"] == 512 and b2["ood_pool_sha256"] == b1["ood_pool_sha256"],
        f"pool_len={b2['ood_pool_len']} hash_match={b2['ood_pool_sha256']==b1['ood_pool_sha256']}")

    add("no_second_bootstrap",
        continual_counters["bootstrap"] == 1,
        f"bootstrap_total={continual_counters['bootstrap']} (expect 1) "
        f"refine_total={continual_counters['refine']}")

    # gaussian domain: 1 bootstrap + 15 refine; shot domain: 0 bootstrap + 16 refine
    # (16 batches each)
    boot_gauss_delta = next(
        s for s in snapshots if "end_gaussian_noise" in s.get("tag", "")
    ).get("bootstrap_delta", None)
    refine_shot = next(
        s for s in snapshots if "end_shot_noise" in s.get("tag", "")
    ).get("refine_delta", None)
    add("gaussian_bootstrap_once_shot_zero",
        boot_gauss_delta == 1 and next(
            s for s in snapshots if "end_shot_noise" in s.get("tag", "")
        ).get("bootstrap_delta") == 0,
        f"gaussian_boot_delta={boot_gauss_delta} shot_boot_delta="
        f"{next(s for s in snapshots if 'end_shot_noise' in s.get('tag','')).get('bootstrap_delta')}")

    add("shot_refine_all_batches",
        refine_shot == 16,
        f"shot_refine_delta={refine_shot} (expect 16 = all batches refined)")

    # routing features prompted after adapted prompt
    route_src = cont_g["route_src_per_batch"] if "route_src_per_batch" in cont_g.files else None
    if route_src is not None:
        add("routing_features_prompted_after_bootstrap",
            all(r == "prompted" for r in route_src[1:]) and route_src[0] == "raw",
            f"batch0={route_src[0]} rest_unique={sorted(set(route_src[1:]))}")
    else:
        add("routing_features_prompted_after_bootstrap", False, "route_src missing")

    # cold-start bootstrap
    add("coldstart_bootstrap_once",
        cold_state["counters"]["bootstrap"] == 1,
        f"cold bootstrap={cold_state['counters']['bootstrap']} "
        f"refine={cold_state['counters']['refine']}")

    # sample order equality between continual shot and cold shot (same loader seed)
    order_eq = np.array_equal(cont["paths"], cold["paths"])
    add("continual_vs_cold_paths_equal",
        order_eq, f"n_diff={int((cont['paths']!=cold['paths']).sum()) if len(cont['paths'])==len(cold['paths']) else -1}")

    # --- descriptive comparison (routing disagreement) ---
    idm_diff = int((cont["id_mask"] != cold["id_mask"]).sum())
    idm_rate = idm_diff / len(cont["id_mask"])
    pred_diff = int((cont["preds"] != cold["preds"]).sum())
    pred_rate = pred_diff / len(cont["preds"])
    if "max_cos" in cont.files and "max_cos" in cold.files:
        mc = np.abs(cont["max_cos"].astype(np.float64) - cold["max_cos"].astype(np.float64))
        mc_max, mc_mean = float(mc.max()), float(mc.mean())
    else:
        mc_max = mc_mean = None

    # per-domain routing metrics
    m_cont = U.routing_metrics(cont["labels"], cont["id_mask"],
                               cont.get("max_cos"), cont["logits"])
    m_cold = U.routing_metrics(cold["labels"], cold["id_mask"],
                               cold.get("max_cos"), cold["logits"])
    m_gauss = U.routing_metrics(cont_g["labels"], cont_g["id_mask"],
                                cont_g.get("max_cos"), cont_g["logits"])

    # CSV: sample-level shot comparison
    csv_path = OUT / "progress" / "s2_coldstart_vs_continual.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("idx,path,label,cont_id_mask,cold_id_mask,id_mask_diff,"
                "cont_pred,cold_pred,pred_diff,cont_max_cos,cold_max_cos\n")
        for i in range(len(cont["paths"])):
            f.write(
                f"{i},{cont['paths'][i]},{int(cont['labels'][i])},"
                f"{int(cont['id_mask'][i])},{int(cold['id_mask'][i])},"
                f"{int(cont['id_mask'][i]!=cold['id_mask'][i])},"
                f"{int(cont['preds'][i])},{int(cold['preds'][i])},"
                f"{int(cont['preds'][i]!=cold['preds'][i])},"
                f"{float(cont['max_cos'][i]) if 'max_cos' in cont.files else ''},"
                f"{float(cold['max_cos'][i]) if 'max_cos' in cold.files else ''}\n"
            )

    # boundary fingerprints json (already written; copy summary here too)
    U.write_json(OUT / "progress" / "s2_boundary_fingerprints.json", {
        "snapshots": snapshots,
        "boundary_log": boundary_log,
        "continual_counters": continual_counters,
        "coldstart_counters": cold_state["counters"],
        "continual_end_state": cont_state["state"],
        "coldstart_end_state": cold_state["state"],
    })

    all_carry_ok = all(c["pass"] for c in checks)
    verdict = "PASS" if all_carry_ok else "FAIL"

    report = {
        "s2_verdict": verdict,
        "checks": checks,
        "descriptive": {
            "note": (
                "Continual shot_noise vs cold-start shot_noise is a DESCRIPITIVE "
                "comparison confounded by state lifecycle (carried prompt + pool "
                "vs fresh bootstrap). It does not establish causality."
            ),
            "shot_routing_mask_disagreement": {
                "n_diff": idm_diff, "rate": idm_rate,
            },
            "shot_pred_disagreement": {"n_diff": pred_diff, "rate": pred_rate},
            "shot_max_cos_abs_diff": {"max": mc_max, "mean": mc_mean},
            "continual_shot_routing_metrics": m_cont,
            "coldstart_shot_routing_metrics": m_cold,
            "continual_gaussian_routing_metrics": m_gauss,
        },
    }
    U.write_json(OUT / "progress" / "s2_comparison.json", report)

    lines = [
        "# S2 — Two-Domain Continual State-Carry Probe",
        "",
        f"**Verdict: {verdict}**",
        "",
        "ImageNet-C places365 sev5, domains: gaussian_noise -> shot_noise, "
        "512+512 per domain, seed 1, one model lifecycle, native reset semantics.",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for c in checks:
        lines.append(f"| {c['check']} | {'PASS' if c['pass'] else 'FAIL'} | {c['detail']} |")
    lines += [
        "",
        "## Descriptive comparison (continual vs cold-start shot_noise)",
        "",
        f"- routing mask disagreement: {idm_diff}/{len(cont['id_mask'])} "
        f"({idm_rate:.4%})",
        f"- prediction disagreement: {pred_diff}/{len(cont['preds'])} "
        f"({pred_rate:.4%})",
        f"- max_cos abs diff: max={mc_max} mean={mc_mean}",
        "",
        "Continual shot_noise routing metrics:",
        "```json",
        json.dumps(m_cont, indent=2),
        "```",
        "Cold-start shot_noise routing metrics:",
        "```json",
        json.dumps(m_cold, indent=2),
        "```",
        "",
        "These comparisons are **descriptive and confounded by state lifecycle**; "
        "they quantify how much routing differs when the native carried state "
        "replaces a cold bootstrap, without attributing causality to a single "
        "component.",
    ]
    (OUT / "progress" / "s2_state_carry_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"\nS2 VERDICT: {verdict}", flush=True)
    return 0 if verdict == "PASS" else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["continual", "cold", "compare", "all"], required=True)
    a = p.parse_args()
    if a.stage == "continual":
        run_two_domain_continual()
        sys.exit(0)
    if a.stage == "cold":
        run_coldstart_control()
        sys.exit(0)
    if a.stage == "compare":
        # reload counters from saved state for report
        cont_state = json.loads((CONT_DIR / "continual_state.json").read_text(encoding="utf-8"))
        snaps = json.loads((CONT_DIR / "boundary_snapshots.json").read_text(encoding="utf-8"))
        blog = json.loads((CONT_DIR / "boundary_log.json").read_text(encoding="utf-8"))
        sys.exit(compare_and_report(cont_state["counters"], snaps, blog))
    # all
    run_two_domain_continual()
    run_coldstart_control()
    cont_state = json.loads((CONT_DIR / "continual_state.json").read_text(encoding="utf-8"))
    snaps = json.loads((CONT_DIR / "boundary_snapshots.json").read_text(encoding="utf-8"))
    blog = json.loads((CONT_DIR / "boundary_log.json").read_text(encoding="utf-8"))
    sys.exit(compare_and_report(cont_state["counters"], snaps, blog))


if __name__ == "__main__":
    main()

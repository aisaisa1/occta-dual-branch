"""S1 — Full-scale instrumentation / data-ordering equivalence gate.

Cell: ImageNet-C gaussian_noise / places365 / sev5 / 5000+5000 / seed 1 / bs 64.

Runs (separate processes orchestrated by caller, or --stage within this file):
  A) plain  : original load_eval_with_ood (num_workers=4) + get_metrics path,
              passive model.forward recording of logits/preds/id_mask.
  B) instr  : path-aware loader (same construction) + full passive capture.
  C) compare against existing cold-start cache when fields are equivalent.

PASS criteria (all required):
  - plain vs instr: identical shape, preds exact, logits atol<=1e-5,
    state fingerprints equal, metrics recomputed equal.
  - instr vs old cache: paths sequence exact, labels exact, preds exact,
    id_mask exact, max_cos close, logits atol<=1e-5, state equal.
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
sys.path.insert(0, str(_HERE.parents[0] / "code"))

import continual_config as CC  # noqa: E402
import continual_common as U  # noqa: E402

OUT = CC.OUT_ROOT
LOGS = OUT / "progress" / "logs" / "s1"
PLAIN_DIR = OUT / "progress" / "s1_plain"
INSTR_DIR = OUT / "progress" / "s1_instr"


def s1_opts():
    return CC.base_opts(
        "imagenet_c", "places365", 5, ["gaussian_noise"], 5000, 5000
    )


def stage_plain():
    """Unmodified native path: load_eval_with_ood + get_metrics + passive record."""
    from octta_data import load_eval_with_ood
    from octta_metrics import get_metrics

    LOGS.mkdir(parents=True, exist_ok=True)
    save_dir = PLAIN_DIR
    cfg, cli_args = U.load_cfg(s1_opts(), save_dir)
    model, build_s = U.build_native_model(cfg, cli_args)

    recorded = {"logits": [], "preds": [], "id_mask": [], "labels": []}
    orig_forward = model.forward

    def recording_forward(x):
        out = orig_forward(x)
        if isinstance(out, tuple):
            logits, id_mask = out[0], out[4]
            recorded["id_mask"].append(id_mask.detach().cpu().numpy().astype(np.int8))
        else:
            logits = out
        recorded["logits"].append(logits.detach().float().cpu().numpy())
        recorded["preds"].append(logits.argmax(1).detach().cpu().numpy())
        return out

    model.forward = recording_forward

    severity = int(cfg.CORRUPTION.SEVERITY[0])
    corruption = str(cfg.CORRUPTION.TYPE[0])

    # Original loader construction (num_workers=4). Passive label recorder.
    test_loader = load_eval_with_ood(cfg, severity, corruption)

    class _RecLoader:
        def __init__(self, base, rec_labels):
            self.base = base
            self.rec = rec_labels

        def __iter__(self):
            for batch in self.base:
                self.rec.append(batch[1].numpy())
                yield batch

        def __len__(self):
            return len(self.base)

    device = torch.device("cuda")
    t0 = time.time()
    metrics = get_metrics(
        model, _RecLoader(test_loader, recorded["labels"]),
        device=device, desc_text="s1_plain", cfg=cfg,
    )
    run_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    print(f"[s1-plain] done run_s={run_s:.1f}s peak={peak:.0f}MiB batches_ok", flush=True)

    logits = np.concatenate(recorded["logits"])
    preds = np.concatenate(recorded["preds"])
    labels = np.concatenate(recorded["labels"]) if recorded["labels"] else None
    idm = np.concatenate(recorded["id_mask"]) if recorded["id_mask"] else None

    np.savez_compressed(
        PLAIN_DIR / "s1_plain_logits.npz",
        logits=logits, preds=preds,
        labels=labels if labels is not None else np.array([]),
        id_mask=idm if idm is not None else np.array([]),
    )
    U.write_json(PLAIN_DIR / "s1_plain_metrics.json", metrics)
    U.write_json(PLAIN_DIR / "s1_plain_state.json", {
        "state": U.state_fingerprint(model),
        "build_s": build_s, "run_s": run_s, "peak_mib": peak,
        "metrics": metrics,
        "corruption": corruption, "severity": severity,
        "num_ex": int(cfg.CORRUPTION.NUM_EX),
        "num_ood": int(cfg.CORRUPTION.NUM_OOD_SAMPLES),
        "seed": int(cfg.RNG_SEED),
        "loader": "octta_data.load_eval_with_ood (num_workers=4, unmodified)",
        "n_logits": int(logits.shape[0]),
        "n_batches": int(len(recorded["logits"])),
    })
    print("[s1-plain] artifacts written", flush=True)


def stage_instr(num_workers=0):
    """Instrumented path with full capture (Gate-C passive hooks)."""
    cfg, cli_args = U.load_cfg(s1_opts(), INSTR_DIR)
    model, build_s = U.build_native_model(cfg, cli_args)
    capture = U.install_capture(model)
    counters = U.install_adaptation_counters(model)

    severity = int(cfg.CORRUPTION.SEVERITY[0])
    corruption = str(cfg.CORRUPTION.TYPE[0])
    loader, combined = U.build_path_loader(cfg, severity, corruption, num_workers=num_workers)

    result = U.run_domain(
        model, loader, combined, torch.device("cuda"),
        domain_tag="s1_instr", capture=capture,
    )
    print(
        f"[s1-instr] done run_s={result['run_s']:.1f}s batches={result['batches']} "
        f"peak={result['peak_mib']:.0f}MiB bootstrap={counters['bootstrap']} "
        f"refine={counters['refine']}",
        flush=True,
    )
    U.save_domain_npz(INSTR_DIR / "s1_instr_cache.npz", result, extra_arrays={
        "raw_cls": np.concatenate(capture["raw_cls"]) if capture["raw_cls"] else np.array([]),
    })
    U.write_json(INSTR_DIR / "s1_instr_state.json", {
        "state": U.state_fingerprint(model),
        "build_s": build_s,
        "run_s": result["run_s"],
        "peak_mib": result["peak_mib"],
        "corruption": corruption,
        "severity": severity,
        "num_ex": int(cfg.CORRUPTION.NUM_EX),
        "num_ood": int(cfg.CORRUPTION.NUM_OOD_SAMPLES),
        "seed": int(cfg.RNG_SEED),
        "batches": result["batches"],
        "n_samples": result["n_samples"],
        "bootstrap_count": counters["bootstrap"],
        "refine_count": counters["refine"],
        "loader": f"path loader num_workers={num_workers}",
        "route_src_batches": result["route_src_per_batch"],
    })
    # prompts for fingerprinting
    np.save(INSTR_DIR / "s1_instr_prompts.npy",
            model.model.prompts.detach().float().cpu().numpy())
    print("[s1-instr] artifacts written", flush=True)


def _close(a, b, atol):
    if a is None or b is None:
        return a is None and b is None
    return bool(np.allclose(np.asarray(a, dtype=np.float64),
                            np.asarray(b, dtype=np.float64), atol=atol, rtol=0))


def stage_compare():
    plain_state = json.loads((PLAIN_DIR / "s1_plain_state.json").read_text(encoding="utf-8"))
    instr_state = json.loads((INSTR_DIR / "s1_instr_state.json").read_text(encoding="utf-8"))
    pz = np.load(PLAIN_DIR / "s1_plain_logits.npz")
    iz = np.load(INSTR_DIR / "s1_instr_cache.npz")
    old = np.load(CC.OLD_AUDIT_CACHE / "imagenet_c_gaussian_noise_places365_sev5_cache.npz")
    old_state = json.loads(
        (Path(r"D:\DOCO_ROUTING_AUDIT\runs") /
         "imagenet_c_gaussian_noise_places365_sev5_state.json").read_text(encoding="utf-8")
    )

    results = []

    def add(name, ok, detail):
        results.append({"check": name, "pass": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    # ---- plain vs instrumented ----
    print("== plain vs instrumented ==", flush=True)
    same_shape = pz["logits"].shape == iz["logits"].shape
    add("plain_instr_shape", same_shape,
        f"plain={pz['logits'].shape} instr={iz['logits'].shape}")

    preds_eq = same_shape and np.array_equal(pz["preds"], iz["preds"])
    n_diff = int((pz["preds"] != iz["preds"]).sum()) if same_shape else -1
    add("plain_instr_preds_exact", preds_eq, f"n_diff={n_diff}")

    if same_shape:
        d = np.abs(pz["logits"].astype(np.float64) - iz["logits"].astype(np.float64))
        max_abs, mean_abs = float(d.max()), float(d.mean())
        add("plain_instr_logits_atol_1e-5", max_abs <= 1e-5,
            f"max={max_abs:.3e} mean={mean_abs:.3e}")
    else:
        add("plain_instr_logits_atol_1e-5", False, "shape mismatch")

    # labels (plain recorded via passive RecLoader)
    if pz["labels"].size > 0 and same_shape:
        labels_eq = np.array_equal(pz["labels"], iz["labels"])
        add("plain_instr_labels_exact", labels_eq,
            f"n_diff={int((pz['labels'] != iz['labels']).sum())}")
    else:
        add("plain_instr_labels_exact", False, "plain labels missing")

    # id_mask
    if pz["id_mask"].size > 0 and same_shape:
        idm_eq = np.array_equal(pz["id_mask"], iz["id_mask"])
        add("plain_instr_id_mask_exact", idm_eq,
            f"n_diff={int((pz['id_mask'] != iz['id_mask']).sum())}")
    else:
        add("plain_instr_id_mask_exact", False, "plain id_mask missing")

    sp, si = plain_state["state"], instr_state["state"]
    state_diffs = {}
    state_ok = set(sp.keys()) == set(si.keys())
    if state_ok:
        for k in sp:
            a, b = sp[k], si[k]
            if a is None or b is None:
                if a != b:
                    state_ok = False
                    state_diffs[k] = (a, b)
            elif isinstance(a, float):
                if abs(a - b) > 1e-6:
                    state_ok = False
                    state_diffs[k] = (a, b)
            elif a != b:
                state_ok = False
                state_diffs[k] = (a, b)
    add("plain_instr_state_fingerprint", state_ok,
        "identical" if state_ok else f"diffs={state_diffs}")

    # metrics recompute equality
    if same_shape and pz["labels"].size > 0:
        def energy_acc_auc(logits, labels):
            idm = (labels >= 0) & (labels < 1000)
            m = logits.max(axis=1, keepdims=True)
            e = np.log(np.exp(logits - m).sum(axis=1)) + m.ravel()
            acc = float((logits[idm].argmax(1) == labels[idm]).mean())
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(idm.astype(int), e))
            return acc, auc

        acc_p, auc_p = energy_acc_auc(pz["logits"].astype(np.float64), pz["labels"])
        acc_i, auc_i = energy_acc_auc(iz["logits"].astype(np.float64), iz["labels"])
        ok = abs(acc_p - acc_i) <= 1e-12 and abs(auc_p - auc_i) <= 1e-12
        add("plain_instr_metrics_recompute", ok,
            f"acc {acc_p:.6f} vs {acc_i:.6f}; auc {auc_p:.6f} vs {auc_i:.6f}")
    else:
        add("plain_instr_metrics_recompute", False, "missing labels/shape")

    add("plain_instr_config", 
        plain_state["corruption"] == instr_state["corruption"]
        and plain_state["seed"] == instr_state["seed"]
        and plain_state["num_ex"] == instr_state["num_ex"]
        and plain_state["num_ood"] == instr_state["num_ood"]
        and instr_state["batches"] == 156 and instr_state["n_samples"] == 9984,
        f"plain(cor={plain_state['corruption']},seed={plain_state['seed']}) "
        f"instr(cor={instr_state['corruption']},seed={instr_state['seed']},"
        f"batches={instr_state['batches']},n={instr_state['n_samples']})")

    # ---- instrumented vs existing cold-start cache ----
    print("== instrumented vs old cold-start cache ==", flush=True)
    paths_eq = np.array_equal(iz["paths"], old["paths"])
    n_path_diff = int((iz["paths"] != old["paths"]).sum()) if len(iz["paths"]) == len(old["paths"]) else -1
    add("instr_old_paths_exact", paths_eq, f"n_diff={n_path_diff}")

    labels_old_eq = np.array_equal(iz["labels"], old["labels"])
    add("instr_old_labels_exact", labels_old_eq,
        f"n_diff={int((iz['labels'] != old['labels']).sum())}")

    preds_old_eq = np.array_equal(iz["preds"], old["preds"])
    add("instr_old_preds_exact", preds_old_eq,
        f"n_diff={int((iz['preds'] != old['preds']).sum())}")

    idm_old_eq = np.array_equal(iz["id_mask"], old["id_mask"])
    add("instr_old_id_mask_exact", idm_old_eq,
        f"n_diff={int((iz['id_mask'] != old['id_mask']).sum())}")

    if "max_cos" in iz.files and "max_cos" in old.files:
        mc_diff = np.abs(iz["max_cos"].astype(np.float64) - old["max_cos"].astype(np.float64))
        add("instr_old_max_cos_atol_1e-5", float(mc_diff.max()) <= 1e-5,
            f"max={float(mc_diff.max()):.3e}")
    else:
        add("instr_old_max_cos_atol_1e-5", False, "max_cos missing")

    if iz["logits"].shape == old["logits"].shape:
        ld = np.abs(iz["logits"].astype(np.float64) - old["logits"].astype(np.float64))
        add("instr_old_logits_atol_1e-5", float(ld.max()) <= 1e-5,
            f"max={float(ld.max()):.3e} mean={float(ld.mean()):.3e}")
    else:
        add("instr_old_logits_atol_1e-5", False,
            f"shape {iz['logits'].shape} vs {old['logits'].shape}")

    so, si2 = old_state["state"], instr_state["state"]
    sdiff = {}
    sok = set(so.keys()) == set(si2.keys())
    if sok:
        for k in so:
            a, b = so[k], si2[k]
            if a is None or b is None:
                if a != b:
                    sok = False
                    sdiff[k] = (a, b)
            elif isinstance(a, float):
                if abs(a - b) > 1e-6:
                    sok = False
                    sdiff[k] = (a, b)
            elif a != b:
                sok = False
                sdiff[k] = (a, b)
    add("instr_old_state_fingerprint", sok, "identical" if sok else f"diffs={sdiff}")

    add("instr_old_counts",
        instr_state["batches"] == 156 and instr_state["n_samples"] == 9984
        and len(old["paths"]) == 9984,
        f"instr batches={instr_state['batches']} n={instr_state['n_samples']} old_n={len(old['paths'])}")

    # bootstrap/refine sanity: cold start single domain -> exactly 1 bootstrap
    add("instr_bootstrap_once", instr_state.get("bootstrap_count") == 1,
        f"bootstrap_count={instr_state.get('bootstrap_count')} "
        f"refine_count={instr_state.get('refine_count')} (expect refine=155)")

    all_ok = all(r["pass"] for r in results)
    report = {
        "s1_verdict": "PASS" if all_ok else "FAIL",
        "cell": {
            "benchmark": "imagenet_c", "corruption": "gaussian_noise",
            "ood": "places365", "severity": 5,
            "num_id": 5000, "num_ood": 5000, "seed": 1, "batch_size": 64,
        },
        "timings": {
            "plain_build_s": plain_state["build_s"], "plain_run_s": plain_state["run_s"],
            "instr_build_s": instr_state["build_s"], "instr_run_s": instr_state["run_s"],
        },
        "checks": results,
        "note": (
            "Plain uses unmodified load_eval_with_ood (num_workers=4) + get_metrics. "
            "Instr uses identical dataset construction with path indices and "
            "num_workers as configured. Old cache is prior cold-start audit "
            "artifact (num_workers=0 instrumented)."
        ),
    }
    U.write_json(OUT / "progress" / "s1_comparison.json", report)

    lines = [
        "# S1 — Full-scale Instrumentation Equivalence",
        "",
        f"**Verdict: {report['s1_verdict']}**",
        "",
        f"Cell: ImageNet-C gaussian_noise / places365 / sev5 / 5000+5000 / seed 1 / bs 64",
        "",
        f"- plain: build {plain_state['build_s']:.1f}s, run {plain_state['run_s']:.1f}s, "
        f"peak {plain_state['peak_mib']:.0f} MiB",
        f"- instrumented: build {instr_state['build_s']:.1f}s, run {instr_state['run_s']:.1f}s, "
        f"peak {instr_state['peak_mib']:.0f} MiB, batches {instr_state['batches']}, "
        f"n={instr_state['n_samples']}",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['check']} | {'PASS' if r['pass'] else 'FAIL'} | {r['detail']} |")
    lines.append("")
    lines.append(
        "Sample ordering is certified by exact path-sequence equality "
        "(instrumented vs old cache) and exact prediction/logit-sequence equality "
        "(plain vs instrumented). No extra model forwards: plain records inside "
        "the get_metrics forward; instrumented records inside the same single "
        "forward per batch."
    )
    (OUT / "progress" / "s1_equivalence_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"\nS1 VERDICT: {report['s1_verdict']}", flush=True)
    return 0 if all_ok else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["plain", "instr", "compare", "all"], required=True)
    p.add_argument("--num_workers", type=int, default=0)
    a = p.parse_args()
    rc = 0
    if a.stage in ("plain", "all"):
        stage_plain()
    if a.stage in ("instr", "all"):
        stage_instr(num_workers=a.num_workers)
    if a.stage in ("compare", "all"):
        rc = stage_compare()
    sys.exit(rc)


if __name__ == "__main__":
    main()

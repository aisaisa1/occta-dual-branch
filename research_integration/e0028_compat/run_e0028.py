"""E0028 entry point: frozen run_p3b.execute + isolated runtime compat + stream-start hooks for gaussian_noise only.

Same CLI as run_p3b (--domain --rules --tag --rng-offset). Rules, thresholds, layout, seeds, probe and evaluation are
those of the unmodified run_p3b.py / admission_rules.py / source_calibration.json (SHA-pinned below).

--prefix-preflight: build the model and replay ONLY native prefix batches 0..19 with the bitwise P1 check, then stop.
It never loads window (20..39) or probe (40..55) images, never runs a selector, and never evaluates H. Output goes to
research_integration/e0028_compat/preflight/<domain>.json.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from research_integration import e0028_compat

rt = e0028_compat.install_runtime()  # must precede every import that touches preprocessing_table1.runtime

import numpy as np  # noqa: E402

from research_integration.e0028_compat.integrity import (  # noqa: E402
    LogitCapture, SavedPromptWatch, assert_no_prompt_aliasing, dump, use_p1_image_root,
)
from research_integration.e0028_compat.stream_start import STREAM_START_DOMAIN, PrefixGuard, make_stream_start_model  # noqa: E402
from research_integration.hguc_e0 import update_e0 as e0  # noqa: E402
from research_integration.hguc_e0.run_e0 import CACHE, CORRUPTIONS, domain_path  # noqa: E402
from research_integration.utility_hierarchical_routing.p3b_core import run_p3b  # noqa: E402

HERE = Path(__file__).resolve().parent
VAL_DOMAINS = ("gaussian_noise", "motion_blur", "zoom_blur", "frost")
FROZEN_SHA256 = {  # values at E0021/E0024 time (all files older than the DEV runs)
    "research_integration/utility_hierarchical_routing/p3b_core/run_p3b.py": "bf4cf5c420b4aa91",
    "research_integration/utility_hierarchical_routing/p3b_core/admission_rules.py": "96b27754bdd09c95",
    "research_integration/utility_hierarchical_routing/p3b_core/source_calibration.json": "4cb9b91954c7936e",
    "research_integration/utility_hierarchical_routing/p3b_core/L.npy": "2adc0125c651d4a0",
    "research_integration/utility_hierarchical_routing/p3b_core/L_shuf.npy": "2187ccda5b520250",
    "research_integration/utility_hierarchical_routing/p3b_core/group3.npy": "902ccd07ddb5f9be",
    "research_integration/oracle_ub/run_ub.py": "45ef11469840f940",
    "research_integration/hguc_e0/update_e0.py": "8489d3aaa8261f86",
    "research_integration/hguc_e0/run_e0.py": "947666accc97fd69",
    "research_integration/hguc_e1/run_e1.py": "abe035e8532c96b2",
    "imagenet/method/doco.py": "77aa851c694a4d37",
}


def verify_frozen():
    for rel, prefix in FROZEN_SHA256.items():
        if not hashlib.sha256((e0028_compat.REPO / rel).read_bytes()).hexdigest().startswith(prefix):
            raise RuntimeError(f"frozen dependency changed: {rel}")


def install_stream_start(domain, log):
    """Patch make_model and step for stream domain 0 only. Returns the guard (or None)."""
    if domain != STREAM_START_DOMAIN:
        return None
    index = CORRUPTIONS.index(domain)
    assert index == 0 and run_p3b.LAYOUT[domain] == 20
    with np.load(domain_path("places365", index) / "samples.npz", allow_pickle=False) as z:
        paths, native = z["paths"], z["native_routing_mask"].astype(bool)
    original_make = e0.make_model

    def make_model(initial, state_path):
        if Path(state_path).exists():
            raise RuntimeError("domain 0 unexpectedly has a previous boundary state; refusing")
        return make_stream_start_model(e0, rt, initial, log)

    e0.make_model = make_model
    guard = PrefixGuard(run_p3b.step, paths, native, run_p3b.LAYOUT[domain], log)
    run_p3b.step = guard
    return guard, original_make


def boundary_state_checks(model, path):
    """Compare every restored component with the boundary file, before any forward (motion/zoom/frost path)."""
    import random

    import torch
    s = torch.load(str(path), map_location="cpu")
    eq = lambda a, b: bool(torch.equal(a.detach().cpu(), b.detach().cpu()))  # noqa: E731
    py_state = random.getstate()
    np_state = np.random.get_state()
    checks = {
        "schema": s["schema"], "meta_checkpoint_sha256": s["meta"].get("checkpoint_sha256"),
        "meta_initial_state_sha256": s["meta"].get("initial_state_sha256"), "meta_protocol_hash": s["meta"].get("protocol_hash"),
        "completed_domain_index": int(s["completed_domain_index"]),
        "prompt_equal": eq(model.model.prompts, s["mutable_model"]["model.prompts"]),
        "adapted_prompt_stats_equal": all(eq(a, b) for a, b in zip(model.adapted_prompt_stats, s["adapted_prompt_stats"]))
        and len(model.adapted_prompt_stats) == len(s["adapted_prompt_stats"]),
        "fifo_equal": len(model.ood_scores_pool) == len(s["ood_scores_pool"]) == 512
        and all(eq(torch.as_tensor(a), torch.as_tensor(b)) for a, b in zip(model.ood_scores_pool, s["ood_scores_pool"])),
        "fifo_maxlen": model.ood_scores_pool.maxlen,
        "train_info_equal": all(eq(a, b) for a, b in zip(model.train_info, s["train_info"])),
        "rng_torch_cpu_equal": eq(torch.get_rng_state(), s["rng"]["torch"]),
        "rng_cuda_equal": len(torch.cuda.get_rng_state_all()) == len(s["rng"]["cuda"])
        and all(eq(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), s["rng"]["cuda"])),
        "rng_numpy_equal": np_state[0] == s["rng"]["numpy"][0] and bool(np.array_equal(np_state[1], s["rng"]["numpy"][1]))
        and tuple(np_state[2:]) == tuple(s["rng"]["numpy"][2:]),
        "rng_python_equal": py_state == s["rng"]["python"],
        "prompt_sha256": e0.tensor_hash(model.model.prompts), "boundary_file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    }
    checks["all_equal"] = all(v for k, v in checks.items() if k.endswith("_equal"))
    return checks


def install_e0028_hooks(domain, log):
    """All E0028 process hooks: P1 image root (F0010), stream start (gaussian only), restore-time aliasing assertion
    (F0011) and logit capture for diagnostics. Returns a holder whose 'capture' is set once the model is built."""
    index = CORRUPTIONS.index(domain)
    ddir = domain_path("places365", index)
    with np.load(ddir / "samples.npz", allow_pickle=False) as z:
        paths = z["paths"]
    recorded = json.loads((ddir / "metrics.json").read_text(encoding="utf-8"))["sample_id_sha256"]
    log({"image_root": use_p1_image_root(e0, paths, recorded, rt.paths_hash)})
    install_stream_start(domain, log)
    holder = {}
    build = e0.make_model

    def make_model(initial, state_path):
        model, cfg = build(initial, state_path)
        log({"restore_aliasing": assert_no_prompt_aliasing(model)})
        holder["model"], holder["capture"] = model, LogitCapture(model)
        return model, cfg

    e0.make_model = make_model
    return holder


def prefix_preflight(domain):
    """Model build + native prefix only; mirrors run_p3b.execute up to PREFIX_PASS. Stops at the first mismatch."""
    out = HERE / "preflight" / f"{domain}.json"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True)
    record = {"domain": domain, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "events": [], "prefix": [], "status": "STARTED"}
    save = lambda: out.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")  # noqa: E731
    try:
        holder = install_e0028_hooks(domain, record["events"].append)
        index, start = CORRUPTIONS.index(domain), run_p3b.LAYOUT[domain]
        initial = json.loads((CACHE / "places365/INITIAL_STATE.json").read_text(encoding="utf-8"))
        e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, HERE / "preflight" / domain
        e0.OUT.mkdir(exist_ok=True)
        boundary = domain_path("places365", index - 1) / "boundary_state.pt"
        model, cfg = e0.make_model(initial, boundary)
        record["model_build"] = "PASS"
        if domain != STREAM_START_DOMAIN:
            record["boundary_checks"] = boundary_state_checks(model, boundary)
            if not record["boundary_checks"]["all_equal"]:
                record["status"] = "FAIL_BOUNDARY_STATE"
                return False
        with np.load(domain_path("places365", index) / "samples.npz", allow_pickle=False) as z:
            paths, labels, cl, cm = z["paths"], z["labels"], z["logits"].copy(), z["native_routing_mask"].astype(bool)
        record["samples_npz_sha256"] = hashlib.sha256((domain_path("places365", index) / "samples.npz").read_bytes()).hexdigest()
        tf = e0.p1_build_eval_transform(cfg)
        for b in range(start):  # native prefix only: never window (start..start+19) or probe
            sl = slice(b * 64, (b + 1) * 64)
            batch = e0.batches(paths, labels, tf, [b])[0]
            ids_equal = batch[2] == [str(p) for p in paths[sl]] and bool(np.array_equal(batch[1], labels[sl]))
            watch = SavedPromptWatch(model)
            r = run_p3b.step(model, "NONE", batch, cm[sl], cl[sl])
            saved = watch.check()
            row = {"batch": b, "batch_ids_equal": ids_equal, "logits_bitwise_p1": bool(r["logits_bitwise_p1"]),
                   "own_mask_equal_native": bool(r["own_mask_equal_native"]), "routed": int(cm[sl].sum()), "saved_prompt": saved}
            for k in ("detail", "own_mask_disagreements", "native_grad_norm", "live_step_norm"):
                if k in r:
                    row[k] = r[k]
            if not row["logits_bitwise_p1"]:
                row["logit_diff"] = holder["capture"].diff(cl[sl])
            record["prefix"].append(row)
            if not (ids_equal and row["logits_bitwise_p1"] and row["own_mask_equal_native"]):
                record.update({"status": "FAIL_PREFIX_MISMATCH", "first_mismatch_batch": b})
                return False
            if not all(saved.values()):
                record.update({"status": "FAIL_SAVED_PROMPT", "first_mismatch_batch": b})
                return False
        record["post_prefix_aliasing"] = assert_no_prompt_aliasing(model)
        record.update({"status": "PASS", "all_bitwise": True, "refine_regime_after_prefix": model.adapted_prompt_stats is not None,
                       "fifo_len_after_prefix": len(model.ood_scores_pool),
                       "pre_window_prompt_sha256": e0.tensor_hash(model._get_saved_prompt_tensor())})
        return True
    except Exception as error:  # noqa: BLE001  (recorded, then re-raised)
        record.update({"status": "FAIL_EXCEPTION", "error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save()
        print(json.dumps({k: v for k, v in record.items() if k != "prefix"}, indent=1, default=str)[:6000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=VAL_DOMAINS)
    ap.add_argument("--rules", nargs="+", default=list(run_p3b.RULES), choices=run_p3b.RULES)
    ap.add_argument("--tag", default="val")
    ap.add_argument("--rng-offset", type=int, default=0)
    ap.add_argument("--prefix-preflight", action="store_true")
    a = ap.parse_args()
    verify_frozen()
    if a.prefix_preflight:
        sys.exit(0 if prefix_preflight(a.domain) else 1)
    events = []
    holder = install_e0028_hooks(a.domain, events.append)
    out = run_p3b.HERE / a.tag / a.domain
    try:
        run_p3b.execute(a.domain, tuple(a.rules), a.tag, a.rng_offset)
    except RuntimeError as error:  # diagnostics only; the frozen runner already failed on strict bitwise parity
        found = re.search(r"batch (\d+)", str(error))
        if found and "capture" in holder and out.is_dir():
            b = int(found.group(1))
            with np.load(domain_path("places365", CORRUPTIONS.index(a.domain)) / "samples.npz", allow_pickle=False) as z:
                ref = z["logits"][b * 64:(b + 1) * 64]
            dump(out / "parity_diagnostic.json", {"error": str(error), "batch": b, **holder["capture"].diff(ref)})
        raise
    finally:
        if out.is_dir():
            dump(out / "e0028_compat_events.json", events)


if __name__ == "__main__":
    main()

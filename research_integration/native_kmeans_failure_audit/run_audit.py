"""Main audit runner for native KMeans routing failure analysis."""
import argparse
import json
import os
import sys
import time
import hashlib
from pathlib import Path
from datetime import datetime

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

# Add repo paths
REPO = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
AUDIT_DIR = Path(r"C:\Users\s2\cl try\DOCO\research_integration\native_kmeans_failure_audit")
RESEARCH_INTEGRATION = Path(r"C:\Users\s2\cl try\DOCO\research_integration")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(RESEARCH_INTEGRATION))

# Change working directory to imagenet for robustbench data files
os.chdir(REPO)

from conf import cfg, load_cfg_from_args, reset_cfg  # noqa: E402
from octta_data import (  # noqa: E402
    OODImageFolder,
    RecursiveImageFolderOOD,
    _build_eval_transform,
    _resolve_eval_layout,
    _subset_ood_dataset,
    seed_worker,
)
from robustbench.data import CustomImageFolder  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402
from octta_methods import build_adaptation_model  # noqa: E402
from audit_config import get_all_combinations, get_combination_id, DOCO_CONFIG, DATA_DIR, OUTPUT_ROOT  # noqa: E402

CFG_PATH = "cfgs/ood_doco.yaml"

# Import instrumented runner functions directly
import importlib.util
spec = importlib.util.spec_from_file_location("run_doco_instrumented", r"C:\Users\s2\cl try\DOCO\research_integration\code\run_doco_instrumented.py")
run_doco_instrumented = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_doco_instrumented)

build_instrumented_loader = run_doco_instrumented.build_instrumented_loader
install_capture = run_doco_instrumented.install_capture
state_fingerprint = run_doco_instrumented.state_fingerprint
get_sample_path = run_doco_instrumented.get_sample_path
_WithPaths = run_doco_instrumented._WithPaths


def run_single_combination(combo, output_dir, cache_dir, resume=True):
    """Run instrumented DOCO for a single (corruption, OOD) combination."""
    combo_id = get_combination_id(combo)
    print(f"\n{'='*60}")
    print(f"Running: {combo_id}")
    print(f"{'='*60}")
    
    # Output paths
    cache_out = cache_dir / f"{combo_id}_cache.npz"
    meta_out = cache_dir / f"{combo_id}_meta.jsonl"
    state_out = output_dir / f"{combo_id}_state.json"
    prompts_out = cache_dir / f"{combo_id}_prompts.npy"
    
    # Check if already completed
    if resume and cache_out.exists() and meta_out.exists() and state_out.exists():
        print(f"  [SKIP] Already completed: {combo_id}")
        return {"status": "skipped", "combo_id": combo_id}
    
    # Reset config to default state before each combination
    reset_cfg()
    # Ensure config is not frozen
    cfg.defrost()
    
    # Build config overrides (YACS expects alternating key-value pairs)
    opts = [
        "CORRUPTION.ID_BENCHMARK", combo['benchmark'],
        "CORRUPTION.TYPE", f"['{combo['corruption']}']",
        "CORRUPTION.SEVERITY", f"[{combo['severity']}]",
        "CORRUPTION.OOD_DATASET", combo['ood_dataset'],
        "CORRUPTION.NUM_EX", str(combo['num_id']),
        "CORRUPTION.NUM_OOD_SAMPLES", str(combo['num_ood']),
        "TEST.BATCH_SIZE", str(DOCO_CONFIG['batch_size']),
        "OPTIM.DOCO_BETA", str(DOCO_CONFIG['doco_beta']),
        "OPTIM.DOCO_PROMPT_NUM", str(DOCO_CONFIG['doco_prompt_num']),
        "OPTIM.DOCO_EMA_ALPHA", str(DOCO_CONFIG['doco_ema_alpha']),
        "OPTIM.DOCO_GMM_POOL_SIZE", str(DOCO_CONFIG['doco_gmm_pool_size']),
        "RNG_SEED", str(DOCO_CONFIG['rng_seed']),
        "SAVE_DIR", str(output_dir),
    ]
    
    # Prepare sys.argv for config loading
    sys.argv = [
        "run_audit",
        "--cfg", str(CFG_PATH),
        "--data_dir", DATA_DIR,
    ] + opts
    
    cli_args = load_cfg_from_args("native kmeans audit")
    
    # Build model
    t0 = time.time()
    try:
        base_model = load_model(
            cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions
        ).cuda()
        print(f"  [MODEL] Base model loaded")
        model = build_adaptation_model(cfg, cli_args, base_model)
        print(f"  [MODEL] Adaptation model built")
    except Exception as e:
        import traceback
        print(f"  [MODEL] ERROR during build: {e}")
        traceback.print_exc()
        raise
    build_t = time.time() - t0
    print(f"  [MODEL] Built in {build_t:.1f}s")
    
    # Install capture hooks
    capture = install_capture(model)
    
    # Build loader
    severity = cfg.CORRUPTION.SEVERITY[0]
    corruption = cfg.CORRUPTION.TYPE[0]
    loader, combined = build_instrumented_loader(cfg, severity, corruption)
    
    # Run stream
    device = torch.device("cuda")
    model.eval()
    
    logits_all, labels_all, preds_all, idmask_all = [], [], [], []
    losses_raw, losses_new, losses_adapt = [], [], []
    paths_all = []
    step_ids = []
    
    t0 = time.time()
    step = 0
    with torch.no_grad():
        for imgs, labels, indices in loader:
            imgs = imgs.to(device)
            raw_out = model(imgs)
            if isinstance(raw_out, tuple):
                logits = raw_out[0]
                l_raw, l_new, l_adapt, id_mask = raw_out[1], raw_out[2], raw_out[3], raw_out[4]
            else:
                logits = raw_out
                l_raw = l_new = l_adapt = torch.tensor(0.0)
                id_mask = None
            logits_all.append(logits.detach().float().cpu().numpy())
            labels_all.append(labels.numpy())
            preds_all.append(logits.argmax(1).detach().cpu().numpy())
            if id_mask is not None:
                idmask_all.append(id_mask.detach().cpu().numpy().astype(np.int8))
            losses_raw.append(float(l_raw))
            losses_new.append(float(l_new))
            losses_adapt.append(float(l_adapt))
            idx_np = indices.numpy()
            paths_all.extend(get_sample_path(combined, int(i)) for i in idx_np)
            step_ids.extend([step] * len(idx_np))
            step += 1
    run_t = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"  [STREAM] Done in {run_t:.1f}s, peak GPU {peak:.0f} MiB, batches={step}")
    
    # State fingerprint
    state = state_fingerprint(model)
    
    # Save cache
    raw_arr = np.concatenate(capture["raw_cls"], axis=0)
    comp_parts, b0 = [], 0
    for i, c in enumerate(capture["comp_cls"]):
        bsz = capture["raw_cls"][i].shape[0]
        if c is None:
            comp_parts.append(capture["raw_cls"][i])
        else:
            comp_parts.append(c)
        b0 += bsz
    comp_arr = np.concatenate(comp_parts, axis=0)
    
    np.savez_compressed(
        cache_out,
        raw_cls=raw_arr,
        comp_cls=comp_arr,
        max_cos=np.concatenate(capture["max_cos"]),
        logits=np.concatenate(logits_all),
        labels=np.concatenate(labels_all),
        preds=np.concatenate(preds_all),
        id_mask=np.concatenate(idmask_all) if idmask_all else np.array([]),
        losses_raw=np.asarray(losses_raw),
        losses_new=np.asarray(losses_new),
        losses_adapt=np.asarray(losses_adapt),
        paths=np.asarray(paths_all),
    )
    
    # Save meta
    labels_cat = np.concatenate(labels_all)
    preds_cat = np.concatenate(preds_all)
    idm_cat = np.concatenate(idmask_all) if idmask_all else None
    with open(meta_out, "w", encoding="utf-8") as f:
        for i in range(len(paths_all)):
            rec = {
                "path": paths_all[i],
                "label": int(labels_cat[i]),
                "pred": int(preds_cat[i]),
                "id_mask": int(idm_cat[i]) if idm_cat is not None else None,
                "corruption": corruption,
                "severity": int(severity),
                "adaptation_step": int(step_ids[i]),
                "benchmark": combo['benchmark'],
                "ood_dataset": combo['ood_dataset'],
            }
            f.write(json.dumps(rec) + "\n")
    
    # Save state
    state_out.parent.mkdir(parents=True, exist_ok=True)
    state_out.write_text(
        json.dumps({
            "state": state,
            "build_s": build_t,
            "run_s": run_t,
            "peak_mib": peak,
            "batches": step,
            "corruption": corruption,
            "severity": int(severity),
            "num_ex": int(cfg.CORRUPTION.NUM_EX),
            "num_ood": int(cfg.CORRUPTION.NUM_OOD_SAMPLES),
            "seed": int(cfg.RNG_SEED),
            "benchmark": combo['benchmark'],
            "ood_dataset": combo['ood_dataset'],
            "combo_id": combo_id,
            "timestamp": datetime.now().isoformat(),
        }, indent=2),
        encoding="utf-8",
    )
    
    # Save prompts
    np.save(prompts_out, model.model.prompts.detach().float().cpu().numpy())
    
    # Compute hash for integrity
    cache_hash = hashlib.sha256(cache_out.read_bytes()).hexdigest()
    meta_hash = hashlib.sha256(meta_out.read_bytes()).hexdigest()
    
    print(f"  [SAVE] Cache: {cache_out.name} ({cache_hash[:16]})")
    print(f"  [SAVE] Meta: {meta_out.name} ({meta_hash[:16]})")
    print(f"  [SAVE] State: {state_out.name}")
    
    return {
        "status": "completed",
        "combo_id": combo_id,
        "cache_hash": cache_hash,
        "meta_hash": meta_hash,
        "build_s": build_t,
        "run_s": run_t,
        "peak_mib": peak,
        "batches": step,
        "num_samples": len(paths_all),
    }


def main():
    parser = argparse.ArgumentParser(description="Native KMeans Routing Audit")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from existing caches")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Force re-run all")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of combinations to run")
    parser.add_argument("--benchmark", choices=["imagenet_c", "laion_c", "all"], default="all")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory (state + audit_summary.json)")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override cache directory (default: <output-dir>/cache)")
    args = parser.parse_args()
    
    # Setup directories.
    # Default mengikuti audit_config.OUTPUT_ROOT (D:\DOCO_ROUTING_AUDIT) sehingga
    # runner tidak pernah menulis ke cache lama di repo. --output-dir lama tetap
    # berarti sama: state di <output-dir>, cache di <output-dir>/cache.
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(OUTPUT_ROOT) / "runs"
    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
    elif args.output_dir:
        cache_dir = Path(args.output_dir) / "cache"
    else:
        cache_dir = Path(OUTPUT_ROOT) / "cache"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Get combinations
    all_combos = get_all_combinations()
    if args.benchmark != "all":
        all_combos = [c for c in all_combos if c['benchmark'] == args.benchmark]
    if args.limit:
        all_combos = all_combos[:args.limit]
    
    print(f"Total combinations to process: {len(all_combos)}")
    print(f"Output dir: {output_dir}")
    print(f"Cache dir: {cache_dir}")
    
    # Run all combinations
    results = []
    for i, combo in enumerate(all_combos):
        print(f"\n[{i+1}/{len(all_combos)}]")
        try:
            result = run_single_combination(combo, output_dir, cache_dir, resume=args.resume)
            results.append(result)
        except Exception as e:
            print(f"  [ERROR] {combo}: {e}")
            results.append({"status": "error", "combo_id": get_combination_id(combo), "error": str(e)})
    
    # Save summary
    summary_path = output_dir / "audit_summary.json"
    summary = {
        "total_combinations": len(all_combos),
        "completed": sum(1 for r in results if r["status"] == "completed"),
        "skipped": sum(1 for r in results if r["status"] == "skipped"),
        "errors": sum(1 for r in results if r["status"] == "error"),
        "timestamp": datetime.now().isoformat(),
        "results": results,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SUMMARY] Saved to {summary_path}")
    print(f"  Completed: {summary['completed']}")
    print(f"  Skipped: {summary['skipped']}")
    print(f"  Errors: {summary['errors']}")


if __name__ == "__main__":
    main()
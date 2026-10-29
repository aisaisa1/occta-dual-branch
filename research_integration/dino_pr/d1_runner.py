"""D1 pilot runner: one (arm, stream) job of the paired ViT-DOCO vs DINOv2-DOCO pilot.

Inherits the S3 lifecycle exactly (single model per stream, reset only at
corruption index 0, 5,000 ID + 5,000 OOD, batch 64, seed 1, FIFO 512, KMeans
K=2, cosine to head rows, bootstrap once) and adds only what plan §4.10 needs:

  * one of six arms (V-NAT, V-NRM, V-FRZ, D-NRM, D-NAT, D-FRZ);
  * per-arm target normalization (instance-of-process transform override);
  * pinned source candidate order for every arm, including the native arms
    (deviation from native random source selection, symmetric and recorded);
  * FRZ source-only forward (no prompt, no update, uniform readout);
  * per-domain routing + output metrics and passive prompt-gradient telemetry.

Baseline files and S1-S3 artifacts are read-only; entry requires the D0 gates
and a complete S3 audit (checked here, not assumed).

Usage (repository root, one job per invocation):
  python -B -m research_integration.dino_pr.d1_runner \
      --arm D-NRM --stream-id imagenet_c_places365 --run-root D:\\DOCO_D1_PILOT
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_DEFAULT_RUN_ROOT = Path(r"D:\DOCO_D1_PILOT")
_D0_DIR = _HERE / "results"

if True:  # iopath is pure Python and only needed outside the baseline env
    import importlib.util as _ilu
    if _ilu.find_spec("iopath") is None:
        sys.path.append(
            r"C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\Lib\site-packages"
        )

sys.path.insert(0, str(_REPO / "research_integration" / "continual_routing_audit"))

from . import d1_arms as arms  # noqa: E402
from . import d1_metrics  # noqa: E402
from .artifacts import REPO_ROOT, sha256_file  # noqa: E402
from .loading import build_native_doco, load_local_model  # noqa: E402
from .smoke import BASELINE_FILES  # noqa: E402

import continual_config as CC  # noqa: E402
import continual_common as U  # noqa: E402

ADAPTED = {"V-NAT", "V-NRM", "D-NRM", "D-NAT"}


class LimitedLoader:
    """Development-only batch cap; identical batches otherwise (drop_last kept)."""

    def __init__(self, loader, max_batches):
        self._loader = loader
        self._max = int(max_batches)

    def __iter__(self):
        for index, batch in enumerate(self._loader):
            if index >= self._max:
                break
            yield batch

    def __len__(self):
        return min(self._max, len(self._loader))


def find_stream(stream_id):
    for stream in CC.STREAMS:
        if stream["stream_id"] == stream_id:
            return stream
    raise SystemExit(f"Unknown stream_id: {stream_id} (expected one of "
                     f"{[s['stream_id'] for s in CC.STREAMS]})")


def git_info():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=30)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=60)
        tracked = [line for line in status.stdout.splitlines()
                   if line and not line.startswith("??")]
        return {
            "head": head.stdout.strip() or None,
            "dirty_tracked_files": tracked,
            "repo_is_dirty_tracked": bool(tracked),
        }
    except Exception as exc:  # git is optional evidence, never a run blocker
        return {"error": repr(exc)}


def baseline_hashes():
    return {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in BASELINE_FILES}


def require_d0():
    """Plan §12: D1 may not start before D0 exits. Returns evidence, else raises."""
    evidence = {}
    smoke_path = _D0_DIR / "d0_smoke_001" / "smoke_report.json"
    preflight_path = _HERE / "preflight_cpu.json"
    top1_path = _D0_DIR / "d0_top1_001" / "top1_dinov2.json"
    for key, path in (("smoke", smoke_path), ("preflight", preflight_path),
                      ("top1_dinov2", top1_path)):
        if not path.exists():
            raise SystemExit(f"D0 evidence missing: {path}")
        evidence[key] = {"path": str(path), "sha256": sha256_file(path),
                         "payload": json.loads(path.read_text(encoding="utf-8"))}
    smoke_status = evidence["smoke"]["payload"].get("status", "")
    if not str(smoke_status).startswith("SMOKE_PASSED"):
        raise SystemExit(f"D0 smoke gate not passed (status={smoke_status})")
    if evidence["top1_dinov2"]["payload"].get("status") != "K2_PASS":
        raise SystemExit("D0 gate K-2 (clean top-1) not passed")
    if evidence["preflight"]["payload"].get("status") not in (
            "CPU_PREFLIGHT_PASS", "PASS"):
        raise SystemExit("CPU preflight not passed")
    return {k: {"path": v["path"], "sha256": v["sha256"],
                "status": v["payload"].get("status")}
            for k, v in evidence.items()}


def s3_gate(run_root, full=False):
    """Plan entry gate: 12/12 S3 streams complete. Hash-verify once per run root."""
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    marker = run_root / "s3_gate.json"
    runs_dir = CC.OUT_ROOT / "runs"
    expected = {s["stream_id"]: len(s["corruptions"]) for s in CC.STREAMS}
    if marker.exists() and not full:
        cached = json.loads(marker.read_text(encoding="utf-8"))
        light = {}
        for stream_id, n_corr in expected.items():
            path = runs_dir / stream_id / "stream_complete.json"
            ok = False
            why = "missing"
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                ok = payload.get("status") == "complete" and len(
                    payload.get("domains", [])) == n_corr
                why = "complete" if ok else f"status={payload.get('status')}"
            light[stream_id] = {"ok": ok, "why": why}
        ok_all = all(v["ok"] for v in light.values())
        return {"mode": "light", "ok": ok_all, "streams": light,
                "cached_full_check": cached.get("checked_at")}
    import run_s3_stream as S3
    results = {}
    for stream in CC.STREAMS:
        ok, why = S3.stream_is_complete(stream["stream_id"])
        results[stream["stream_id"]] = {"ok": bool(ok), "why": why}
    payload = {"mode": "full", "ok": all(v["ok"] for v in results.values()),
               "checked_at": datetime.now(timezone.utc).isoformat(),
               "streams": results}
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def prepare_run_dir(run_dir):
    """Resume policy: only a verified complete run is reused; failed attempts are kept."""
    run_dir = Path(run_dir)
    if (run_dir / "stream_complete.json").exists():
        return run_dir, "complete"
    if run_dir.exists():
        attempts = run_dir.parents[1] / "_attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        index = 1
        while (attempts / f"{run_dir.parent.name}__{run_dir.name}__a{index}").exists():
            index += 1
        target = attempts / f"{run_dir.parent.name}__{run_dir.name}__a{index}"
        shutil.move(str(run_dir), str(target))
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir, f"fresh_after_preserving_attempt:{target}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, "new"


def build_model(arm, spec, cfg, cli_args, weights_manifest, source_manifest, log):
    """Returns (doco_model, telemetry_record, source_evidence, build_s, extra)."""
    t0 = time.time()
    extra = {}
    if spec["backbone"] == "native":
        model, build_s = U.build_native_model(cfg, cli_args)
        log(f"native model built in {build_s:.1f}s (includes native obtain_src_stat, "
            "then replaced by the pinned source subset)")
        moments, source_evidence = arms.pinned_source_stats(
            model.model, arm, source_manifest)
        model.train_info = tuple(t.detach().cpu().clone() for t in moments)
        log("pinned source stats applied: dim=%d examined=%s" % (
            source_evidence["feature_dim"], source_evidence["candidate_count_examined"]))
    else:
        prompt_model, evidence = load_local_model(weights_manifest)
        prompt_model = prompt_model.cuda().train()
        extra["dinov2"] = {
            "manifest": str(Path(weights_manifest).resolve()),
            "manifest_sha256": sha256_file(weights_manifest),
            "source_commit": evidence.get("source_commit"),
        }
        moments, source_evidence = arms.pinned_source_stats(
            prompt_model, arm, source_manifest)
        model = build_native_doco(prompt_model, moments)
        model.train()
        build_s = time.time() - t0
        log(f"dinov2 model built + pinned source stats in {build_s:.1f}s "
            "(dim=%d)" % source_evidence["feature_dim"])
    if spec["frozen"]:
        arms.install_source_only(model)
        log("source-only control installed: no prompt, no update, uniform readout")
    telemetry = arms.install_prompt_telemetry(model)
    return model, telemetry, source_evidence, build_s, extra


def run_job(args):
    arm = args.arm
    spec = arms.spec(arm)
    if spec["env"] != args.env_label:
        raise SystemExit(f"Arm {arm} must run in env '{spec['env']}', not "
                         f"'{args.env_label}'")
    stream = find_stream(args.stream_id)
    run_root = Path(args.run_root).resolve()  # resolve before load_cfg chdirs to imagenet/
    log_lines = []

    d0_evidence = require_d0()
    gate = s3_gate(run_root, full=args.full_s3_verify)
    if not gate["ok"]:
        raise SystemExit(f"S3 gate failed: {json.dumps(gate['streams'])}")

    run_dir, state = prepare_run_dir(run_root / arm / stream["stream_id"])
    if state == "complete":
        print(json.dumps({"status": "SKIPPED_COMPLETE",
                          "arm": arm, "stream": stream["stream_id"]}))
        return 0
    log_path = run_dir / "run.log"

    def log(message):
        line = f"[{datetime.now().isoformat()}] {message}"
        print(line, flush=True)
        log_lines.append(line)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    baseline_before = baseline_hashes()
    log(f"job start arm={arm} stream={stream['stream_id']} dir_state={state}")

    opts = CC.base_opts(stream["benchmark"], stream["ood_dataset"], stream["severity"],
                        stream["corruptions"], args.num_id, args.num_ood)
    cfg, cli_args = U.load_cfg(opts, run_dir)
    arms.install_target_transform(arm)
    log("target transform installed: " +
        json.dumps(arms.target_transform_spec(arm), ensure_ascii=False))

    run_meta = {
        "status": "running",
        "arm": arm,
        "arm_spec": spec,
        "target_transform": arms.target_transform_spec(arm),
        "stream": {k: stream[k] for k in
                   ("stream_id", "benchmark", "ood_dataset", "severity", "corruptions")},
        "protocol": {"num_id": args.num_id, "num_ood": args.num_ood,
                     "batch_size": int(cfg.TEST.BATCH_SIZE),
                     "rng_seed": int(cfg.RNG_SEED), "workers": args.workers},
        "env_label": args.env_label,
        "versions": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "torch": __import__("torch").__version__,
            "torchvision": __import__("torchvision").__version__,
            "timm": __import__("timm").__version__,
        },
        "device": None,
        "d0_evidence": d0_evidence,
        "s3_gate": {"mode": gate["mode"], "ok": gate["ok"],
                    "checked_at": gate.get("checked_at")},
        "runner": {"path": str(Path(__file__).resolve()),
                   "sha256": sha256_file(Path(__file__).resolve()),
                   "arms_sha256": sha256_file(Path(arms.__file__)),
                   "metrics_sha256": sha256_file(Path(d1_metrics.__file__))},
        "baseline_before": baseline_before,
        "git": git_info(),
        "max_batches": args.max_batches,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    if not torch_available():
        raise SystemExit("CUDA is not available; D1 requires the GPU")
    import torch
    device = torch.device("cuda")
    run_meta["device"] = torch.cuda.get_device_name(0)

    model, telemetry, source_evidence, build_s, extra = build_model(
        arm, spec, cfg, cli_args, args.weights_manifest, args.source_manifest, log)
    capture = U.install_capture(model)
    counters = U.install_adaptation_counters(model)
    run_meta["build_s"] = round(build_s, 2)
    run_meta["source_statistics"] = source_evidence
    run_meta["frozen_control"] = bool(spec["frozen"])
    run_meta.update(extra)
    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2),
                                           encoding="utf-8")

    boundary_log = run_dir / "boundary_log.jsonl"
    if boundary_log.exists():
        boundary_log.unlink()
    model_obj_id = id(model)
    U.append_jsonl(boundary_log, {
        "phase": "stream_start", "ts": time.time(),
        "snapshot": U.boundary_snapshot(model, extra={
            "counters": dict(counters), "model_obj_id": model_obj_id}),
    })

    domains_meta = []
    stream_t0 = time.time()
    n_corr = len(stream["corruptions"])
    severity = int(cfg.CORRUPTION.SEVERITY[0])

    for i_x, corruption in enumerate(stream["corruptions"]):
        reset_event = U.reset_model_if_needed(model, i_x)
        U.append_jsonl(boundary_log, {
            "phase": "pre_domain", "corruption_index": i_x, "corruption": corruption,
            "event": reset_event["event"], "ts": time.time(),
            "snapshot": U.boundary_snapshot(model, extra={
                "counters": dict(counters), "model_obj_id": id(model)}),
        })
        log(f"domain {i_x}/{n_corr - 1} {corruption}: {reset_event['event']}")

        loader, combined = U.build_path_loader(cfg, severity, corruption,
                                               num_workers=args.workers)
        if args.max_batches:
            loader = LimitedLoader(loader, args.max_batches)
        bootstrap_before = counters["bootstrap"]
        refine_before = counters["refine"]
        grad0 = len(telemetry["grad_norms"])
        delta0 = len(telemetry["prompt_delta_l2"])
        torch.cuda.reset_peak_memory_stats()
        reserved0 = torch.cuda.max_memory_reserved()

        try:
            result = U.run_domain(model, loader, combined, device,
                                  domain_tag=corruption, capture=capture)
        except Exception as exc:
            tb = traceback.format_exc()
            log(f"domain {corruption} FAILED: {exc}\n{tb}")
            (run_dir / "run_meta.json").write_text(json.dumps({
                **run_meta, "status": "failed", "failed_domain": corruption,
                "traceback": tb,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2), encoding="utf-8")
            return 2

        capture["raw_cls"].clear()
        capture["comp_cls"].clear()
        capture["max_cos"].clear()
        capture["route_src"].clear()

        domain_id = CC.domain_id(stream["benchmark"], corruption,
                                 stream["ood_dataset"], stream["severity"])
        grad_slice = telemetry["grad_norms"][grad0:]
        delta_slice = telemetry["prompt_delta_l2"][delta0:]

        metrics = d1_metrics.domain_metrics(result)
        metrics["runtime"] = {
            "run_s": round(result["run_s"], 2),
            "batches": result["batches"],
            "n_samples": result["n_samples"],
            "peak_allocated_mib": round(result["peak_mib"], 1),
            "peak_allocated_delta_mib": round(result["cuda_peak_delta_mib"], 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1),
            "peak_reserved_delta_mib": round(
                (torch.cuda.max_memory_reserved() - reserved0) / 1024 ** 2, 1),
        }
        metrics["adaptation"] = {
            "bootstrap_delta": counters["bootstrap"] - bootstrap_before,
            "refine_delta": counters["refine"] - refine_before,
        }
        metrics["telemetry"] = {
            "grad_steps": len(grad_slice),
            "grad_norm_mean": (float(sum(grad_slice) / len(grad_slice))
                               if grad_slice else None),
            "grad_norm_max": max(grad_slice) if grad_slice else None,
            "prompt_delta_l2_sum": float(sum(delta_slice)) if delta_slice else None,
            "prompt_delta_l2_max": max(delta_slice) if delta_slice else None,
        }
        metrics["domain"] = {
            "domain_id": domain_id, "arm": arm,
            "stream_id": stream["stream_id"], "corruption": corruption,
            "corruption_index": i_x, "severity": stream["severity"],
        }

        cache_path = run_dir / "cache" / f"{domain_id}_cache.npz"
        U.save_domain_npz(cache_path, result, extra_arrays={
            "prompt_grad_norms": np.asarray(grad_slice, dtype="float32"),
            "prompt_delta_l2": np.asarray(delta_slice, dtype="float32"),
        })
        (run_dir / f"{domain_id}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8")

        state_path = run_dir / f"{domain_id}_state.json"
        U.write_json(state_path, {
            "domain_id": domain_id, "arm": arm,
            "benchmark": stream["benchmark"], "ood_dataset": stream["ood_dataset"],
            "corruption": corruption, "corruption_index": i_x,
            "severity": stream["severity"],
            "batches": result["batches"], "n_samples": result["n_samples"],
            "run_s": result["run_s"], "build_s": build_s,
            "bootstrap_delta": counters["bootstrap"] - bootstrap_before,
            "refine_delta": counters["refine"] - refine_before,
            "bootstrap_total": counters["bootstrap"],
            "refine_total": counters["refine"],
            "state_end": U.state_fingerprint(model),
            "num_id": args.num_id, "num_ood": args.num_ood,
            "seed": int(cfg.RNG_SEED), "loader_num_workers": args.workers,
            "timestamp": datetime.now().isoformat(),
        })
        U.append_jsonl(boundary_log, {
            "phase": "post_domain", "corruption_index": i_x,
            "corruption": corruption, "ts": time.time(),
            "snapshot": U.boundary_snapshot(model, extra={
                "counters": dict(counters), "model_obj_id": id(model)}),
            "domain": {"batches": result["batches"], "n_samples": result["n_samples"],
                       "run_s": result["run_s"]},
        })

        domains_meta.append({
            "domain_id": domain_id, "corruption_index": i_x, "corruption": corruption,
            "cache_path": str(cache_path),
            "cache_sha256": U.sha256_file(cache_path),
            "state_path": str(state_path),
            "metrics_path": str(run_dir / f"{domain_id}_metrics.json"),
            "batches": result["batches"], "n_samples": result["n_samples"],
            "bootstrap_delta": counters["bootstrap"] - bootstrap_before,
            "refine_delta": counters["refine"] - refine_before,
        })
        out = metrics["output"]
        r = metrics["routing"]
        log(f"domain {corruption}: batches={result['batches']} n={result['n_samples']} "
            f"run_s={result['run_s']:.1f} peak={metrics['runtime']['peak_allocated_mib']:.0f}MiB "
            f"boot={counters['bootstrap'] - bootstrap_before} "
            f"refine={counters['refine'] - refine_before} "
            f"FR_S={r['fr_s_rate']:.4f} FA_U={r['fa_u_rate']:.4f} "
            f"AUROC_route={r['routing_auroc']} ACC={out['id_acc']:.4f} "
            f"H_energy={out['h_score']['energy']}")

    expected_batches = 156 if not args.max_batches else None
    expected_samples = 9984 if not args.max_batches else None
    problems = []
    if len(domains_meta) != n_corr:
        problems.append(f"domain count {len(domains_meta)} != {n_corr}")
    for entry in domains_meta:
        if expected_batches is not None and entry["batches"] != expected_batches:
            problems.append(f"{entry['corruption']}: batches {entry['batches']} != 156")
        if expected_samples is not None and entry["n_samples"] != expected_samples:
            problems.append(f"{entry['corruption']}: n {entry['n_samples']} != 9984")
    if [e["corruption"] for e in domains_meta] != stream["corruptions"]:
        problems.append("corruption order mismatch")
    expected_bootstrap = 0 if spec["frozen"] else 1
    if counters["bootstrap"] != expected_bootstrap:
        problems.append(f"bootstrap {counters['bootstrap']} != {expected_bootstrap}")
    if spec["frozen"] and counters["refine"] != 0:
        problems.append(f"frozen arm refined {counters['refine']} times")
    if spec["frozen"] and model.adapted_prompt_stats is not None:
        problems.append("frozen arm developed adapted prompt stats")

    baseline_after = baseline_hashes()
    if baseline_after != baseline_before:
        problems.append("baseline file checksum changed during run")

    stream_run_s = time.time() - stream_t0
    status = "invalid" if problems else (
        "dev_smoke_complete" if args.max_batches else "complete")
    complete = {
        "stream_id": stream["stream_id"],
        "arm": arm,
        "arm_spec": spec,
        "status": status,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": stream["benchmark"],
        "ood_dataset": stream["ood_dataset"],
        "severity": stream["severity"],
        "corruption_order": stream["corruptions"],
        "n_domains": len(domains_meta),
        "domains": domains_meta,
        "expected_batches_per_domain": expected_batches,
        "expected_samples_per_domain": expected_samples,
        "stream_run_s": round(stream_run_s, 1),
        "build_s": round(build_s, 2),
        "counters": dict(counters),
        "baseline_unchanged": baseline_after == baseline_before,
        "problems": problems,
    }
    (run_dir / "stream_complete.json").write_text(
        json.dumps(complete, indent=2), encoding="utf-8")
    run_meta.update({
        "status": status, "baseline_after": baseline_after,
        "baseline_unchanged": baseline_after == baseline_before,
        "stream_run_s": round(stream_run_s, 1), "counters": dict(counters),
        "problems": problems,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    })
    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2),
                                           encoding="utf-8")
    log(f"job {status}: domains={len(domains_meta)} stream_run_s={stream_run_s:.0f} "
        f"counters={counters} problems={problems}")
    if problems:
        return 3
    return 0


def torch_available():
    import torch
    return torch.cuda.is_available()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=sorted(arms.ARMS))
    p.add_argument("--stream-id", required=True)
    p.add_argument("--run-root", default=str(_DEFAULT_RUN_ROOT))
    p.add_argument("--env-label", required=True, choices=["ananc", "doco"])
    p.add_argument("--weights-manifest",
                   default=str(_HERE / "weights_manifest.local.json"))
    p.add_argument("--source-manifest",
                   default=str(_HERE / "source_candidates.local.json"))
    p.add_argument("--num-id", type=int, default=5000)
    p.add_argument("--num-ood", type=int, default=5000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-batches", type=int, default=0,
                   help="development smoke only: cap batches per domain")
    p.add_argument("--full-s3-verify", action="store_true",
                   help="force the expensive 126-file hash re-verification")
    args = p.parse_args(argv)
    return run_job(args)


if __name__ == "__main__":
    sys.exit(main())

"""S3 — One native continual OOD stream runner.

Runs the complete corruption sequence of one OOD condition in a SINGLE model
lifecycle with native reset semantics (reset only at i_x==0), capturing routing
evidence passively for every domain.

Resume policy (B): a stream is only publishable as COMPLETE when all its
domains finish within one continuous run. On failure the attempt directory is
preserved and the stream is restarted from corruption 0 in a new attempt dir.

Usage:
  python run_s3_stream.py --stream_id imagenet_c_places365
  python run_s3_stream.py --stream_id laion_c_places365
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import continual_config as CC  # noqa: E402
import continual_common as U  # noqa: E402

OUT = CC.OUT_ROOT
RUNS = OUT / "runs"
CACHE = OUT / "cache"
ATTEMPTS = RUNS / "_attempts"
PROGRESS = OUT / "progress"


def get_stream(spec_id):
    for s in CC.STREAMS:
        if s["stream_id"] == spec_id:
            return s
    raise SystemExit(f"Unknown stream_id: {spec_id}")


def next_attempt_dir(stream_id, status_filter=None):
    ATTEMPTS.mkdir(parents=True, exist_ok=True)
    k = 1
    while True:
        d = ATTEMPTS / f"{stream_id}__a{k}"
        if not d.exists():
            return d, k
        if status_filter is None:
            k += 1
            continue
        status_file = d / "attempt_status.json"
        if status_file.exists():
            st = json.loads(status_file.read_text(encoding="utf-8"))
            if st.get("status") in status_filter:
                return d, k
        k += 1


def stream_is_complete(stream_id):
    marker = RUNS / stream_id / "stream_complete.json"
    if not marker.exists():
        return False, "no stream_complete.json"
    sc = json.loads(marker.read_text(encoding="utf-8"))
    n_expected = len(get_stream(stream_id)["corruptions"])
    domains = sc.get("domains", [])
    if len(domains) != n_expected:
        return False, f"domains {len(domains)} != expected {n_expected}"
    for d in domains:
        p = Path(d["cache_path"])
        if not p.exists():
            return False, f"missing cache {p}"
        if U.sha256_file(p) != d["cache_sha256"]:
            return False, f"hash mismatch {p}"
        npz = np.load(p)
        if npz["labels"].shape[0] != 9984:
            return False, f"bad n {npz['labels'].shape} in {p}"
    if sc.get("status") != "complete":
        return False, "status not complete"
    return True, "complete"


def publish_attempt(attempt_dir, stream, domains_meta, stream_meta):
    """Atomically publish a finished attempt to runs/<id> and cache/."""
    final_run = RUNS / stream["stream_id"]
    tmp_final = RUNS / f"{stream['stream_id']}__publishing"
    if tmp_final.exists():
        shutil.rmtree(tmp_final)
    tmp_final.mkdir(parents=True)

    published_domains = []
    for dm in domains_meta:
        src = Path(dm["cache_path"])
        dst = CACHE / src.name
        if dst.exists():
            dst.unlink()
        shutil.move(str(src), str(dst))
        item = dict(dm)
        item["cache_path"] = str(dst)
        item["cache_sha256"] = U.sha256_file(dst)
        published_domains.append(item)
        # stream-local copy of domain state json
        shutil.copy2(dm["state_path"], tmp_final / Path(dm["state_path"]).name)

    for extra in ["boundary_log.jsonl", "stream_meta.json", "attempt_status.json",
                  "stream_run.log"]:
        s = attempt_dir / extra
        if s.exists():
            shutil.copy2(s, tmp_final / extra)

    sc = {
        "stream_id": stream["stream_id"],
        "status": "complete",
        "completed_at": datetime.now().isoformat(),
        "benchmark": stream["benchmark"],
        "ood_dataset": stream["ood_dataset"],
        "severity": stream["severity"],
        "corruption_order": stream["corruptions"],
        "n_domains": len(published_domains),
        "domains": published_domains,
        "stream_meta": stream_meta,
        "expected_batches_per_domain": 156,
        "expected_samples_per_domain": 9984,
    }
    (tmp_final / "stream_complete.json").write_text(
        json.dumps(sc, indent=2), encoding="utf-8")

    # swap into place
    if final_run.exists():
        shutil.rmtree(final_run)
    shutil.move(str(tmp_final), str(final_run))
    # attempt marked published
    (attempt_dir / "attempt_status.json").write_text(json.dumps({
        "status": "published",
        "published_to": str(final_run),
        "ts": datetime.now().isoformat(),
    }, indent=2), encoding="utf-8")
    return final_run, sc


def run_stream(stream, num_id=5000, num_ood=5000):
    stream_id = stream["stream_id"]
    ok, why = stream_is_complete(stream_id)
    if ok:
        print(f"[s3] SKIP {stream_id}: already complete ({why})", flush=True)
        return 0
    print(f"[s3] {stream_id}: existing status -> {why}; starting new attempt", flush=True)

    attempt_dir, attempt_n = next_attempt_dir(stream_id)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    (attempt_dir / "attempt_status.json").write_text(json.dumps({
        "status": "running",
        "attempt": attempt_n,
        "started_at": datetime.now().isoformat(),
        "stream_id": stream_id,
    }, indent=2), encoding="utf-8")
    print(f"[s3] attempt dir: {attempt_dir}", flush=True)

    log_path = attempt_dir / "stream_run.log"

    def log(msg):
        line = f"[{datetime.now().isoformat()}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    opts = CC.base_opts(
        stream["benchmark"], stream["ood_dataset"], stream["severity"],
        stream["corruptions"], num_id, num_ood,
    )
    cfg, cli_args = U.load_cfg(opts, attempt_dir)

    t_build = time.time()
    model, build_s = U.build_native_model(cfg, cli_args)
    capture = U.install_capture(model)
    counters = U.install_adaptation_counters(model)
    device = torch.device("cuda")
    model_obj_id = id(model)
    log(f"model built in {build_s:.1f}s (single lifecycle, obj {model_obj_id})")

    boundary_log = attempt_dir / "boundary_log.jsonl"
    if boundary_log.exists():
        boundary_log.unlink()

    # stream-start boundary
    U.append_jsonl(boundary_log, {
        "phase": "stream_start",
        "ts": time.time(),
        "snapshot": U.boundary_snapshot(model, extra={
            "counters": dict(counters),
            "model_obj_id": model_obj_id,
        }),
    })

    domains_meta = []
    stream_t0 = time.time()
    n_corr = len(stream["corruptions"])

    for i_x, corr in enumerate(stream["corruptions"]):
        reset_ev = U.reset_model_if_needed(model, i_x)
        U.append_jsonl(boundary_log, {
            "phase": "pre_domain",
            "corruption_index": i_x,
            "corruption": corr,
            "event": reset_ev["event"],
            "ts": time.time(),
            "snapshot": U.boundary_snapshot(model, extra={
                "counters": dict(counters),
                "model_obj_id": id(model),
                "model_same_as_stream_start": id(model) == model_obj_id,
            }),
        })
        log(f"domain {i_x}/{n_corr-1} {corr}: {reset_ev['event']}")

        severity = int(cfg.CORRUPTION.SEVERITY[0])
        loader, combined = U.build_path_loader(
            cfg, severity, corr, num_workers=4
        )
        boot_before = counters["bootstrap"]
        refine_before = counters["refine"]

        try:
            result = U.run_domain(
                model, loader, combined, device,
                domain_tag=corr, capture=capture,
            )
        except Exception as e:
            tb = traceback.format_exc()
            log(f"domain {corr} FAILED: {e}\n{tb}")
            (attempt_dir / "attempt_status.json").write_text(json.dumps({
                "status": "failed",
                "attempt": attempt_n,
                "failed_at_domain": corr,
                "corruption_index": i_x,
                "error": repr(e),
                "traceback": tb,
                "ts": datetime.now().isoformat(),
            }, indent=2), encoding="utf-8")
            return 2

        # clear capture lists (per-domain, but keep hooks installed)
        capture["raw_cls"].clear()
        capture["comp_cls"].clear()
        capture["max_cos"].clear()
        capture["route_src"].clear()

        d_id = CC.domain_id(stream["benchmark"], corr, stream["ood_dataset"],
                            stream["severity"])
        # write cache into attempt dir; published atomically at stream end
        cache_path = attempt_dir / "cache" / f"{d_id}_cache.npz"
        U.save_domain_npz(cache_path, result)

        snap_end = U.boundary_snapshot(model, extra={
            "counters": dict(counters),
            "model_obj_id": id(model),
            "route_src_batches": result["route_src_per_batch"],
        })
        U.append_jsonl(boundary_log, {
            "phase": "post_domain",
            "corruption_index": i_x,
            "corruption": corr,
            "ts": time.time(),
            "snapshot": snap_end,
            "domain": {
                "batches": result["batches"],
                "n_samples": result["n_samples"],
                "run_s": result["run_s"],
                "peak_mib": result["peak_mib"],
                "bootstrap_delta": counters["bootstrap"] - boot_before,
                "refine_delta": counters["refine"] - refine_before,
                "route_src_unique": sorted(set(result["route_src_per_batch"] or [])),
            },
        })

        state_path = attempt_dir / f"{d_id}_state.json"
        domain_metrics = U.routing_metrics(
            result["labels"], result["id_mask"], result.get("max_cos"), result["logits"])
        update_count = (
            (counters["bootstrap"] - boot_before) * int(model.warmup_step)
            + (counters["refine"] - refine_before) * int(model.refine_step)
        )
        U.write_json(state_path, {
            "domain_id": d_id,
            "benchmark": stream["benchmark"],
            "ood_dataset": stream["ood_dataset"],
            "corruption": corr,
            "corruption_index": i_x,
            "severity": stream["severity"],
            "batches": result["batches"],
            "n_samples": result["n_samples"],
            "run_s": result["run_s"],
            "peak_mib": result["peak_mib"],
            "build_s": build_s,
            "bootstrap_delta": counters["bootstrap"] - boot_before,
            "refine_delta": counters["refine"] - refine_before,
            "bootstrap_total": counters["bootstrap"],
            "refine_total": counters["refine"],
            "actual_update_count": int(update_count),
            "metrics": domain_metrics,
            "state_end": U.state_fingerprint(model),
            "num_id": num_id, "num_ood": num_ood, "seed": int(cfg.RNG_SEED),
            "loader_num_workers": 4,
            "timestamp": datetime.now().isoformat(),
        })

        domains_meta.append({
            "domain_id": d_id,
            "corruption_index": i_x,
            "corruption": corr,
            "cache_path": str(cache_path),
            "state_path": str(state_path),
            "batches": result["batches"],
            "n_samples": result["n_samples"],
            "bootstrap_delta": counters["bootstrap"] - boot_before,
            "refine_delta": counters["refine"] - refine_before,
        })
        log(
            f"domain {corr}: batches={result['batches']} n={result['n_samples']} "
            f"run_s={result['run_s']:.1f} boot_delta="
            f"{counters['bootstrap']-boot_before} refine_delta="
            f"{counters['refine']-refine_before} "
            f"route={sorted(set(result['route_src_per_batch'] or []))}"
        )
        # per-domain quick metrics for progress visibility
        m = domain_metrics
        log(f"  routing: FA_U={m['fa_u_rate']:.4f} FR_S={m['fr_s_rate']:.4f} "
            f"BalAcc={m['balanced_accuracy']:.4f} AUROC={m['routing_auroc']}")

    stream_meta = {
        "stream_id": stream_id,
        "attempt": attempt_n,
        "build_s": build_s,
        "stream_run_s": time.time() - stream_t0,
        "total_setup_s": time.time() - t_build,
        "counters": dict(counters),
        "n_domains": len(domains_meta),
        "model_obj_id_same_throughout": id(model) == model_obj_id,
        "expected_bootstrap": 1,
    }

    # pre-publish integrity checks (never publish from cache presence alone)
    problems = []
    if len(domains_meta) != n_corr:
        problems.append(f"domain count {len(domains_meta)} != {n_corr}")
    for dm in domains_meta:
        if dm["batches"] != 156:
            problems.append(f"{dm['corruption']}: batches {dm['batches']} != 156")
        if dm["n_samples"] != 9984:
            problems.append(f"{dm['corruption']}: n {dm['n_samples']} != 9984")
    if counters["bootstrap"] != 1:
        problems.append(f"bootstrap {counters['bootstrap']} != 1")
    # order check
    if [d["corruption"] for d in domains_meta] != stream["corruptions"]:
        problems.append("corruption order mismatch")

    (attempt_dir / "stream_meta.json").write_text(
        json.dumps({"stream_meta": stream_meta, "problems": problems}, indent=2),
        encoding="utf-8",
    )

    if problems:
        (attempt_dir / "attempt_status.json").write_text(json.dumps({
            "status": "invalid",
            "attempt": attempt_n,
            "problems": problems,
            "ts": datetime.now().isoformat(),
        }, indent=2), encoding="utf-8")
        log(f"INVALID stream: {problems}")
        return 3

    final_run, sc = publish_attempt(attempt_dir, stream, domains_meta, stream_meta)
    log(f"PUBLISHED {stream_id} -> {final_run} "
        f"({sc['n_domains']} domains, stream_run_s={stream_meta['stream_run_s']:.0f})")
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stream_id", required=True)
    p.add_argument("--num_id", type=int, default=5000)
    p.add_argument("--num_ood", type=int, default=5000)
    a = p.parse_args()
    stream = get_stream(a.stream_id)
    sys.exit(run_stream(stream, a.num_id, a.num_ood))


if __name__ == "__main__":
    main()

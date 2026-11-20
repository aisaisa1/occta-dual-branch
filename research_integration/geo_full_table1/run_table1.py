"""GEO-T1: GEO_K (GEO-FC frozen selector, self-state K) full continual on the remaining five P1 Table 1 OOD streams.

The selector (GeoHooks), knn support, top-K and metrics are imported unchanged from the frozen GEO-FC code
(research_integration/geo_full_continual/run_geo.py, geo_lib.py; hashes verified). Only stream parameterisation is new.

  --freeze
  --run ARM --stream S --domain-index I [--batches N] [--tag T]     ARM in {A0, GEO}
Outputs: runs/<tag>/<stream>/<ARM>/<II>_<domain>/
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from research_integration.geo_full_continual import run_geo as R  # installs the archived runtime; GeoHooks, sha, verify

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

G = R.G
rt = R.rt
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
P1ROOT = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1")
STREAMS = ("places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco")
NEW_STREAMS = STREAMS[1:]
OWN_PROTOCOL_ID = "geo-full-table1-v1"
OWN = ["BENCHMARK_PROTOCOL.md", "run_table1.py", "test_table1.py", "summarize_table1.py"]
GEOFC = REPO / "research_integration/geo_full_continual"


class GateFailure(RuntimeError):
    pass


sha = R.sha


def geofc_places_files():
    out = []
    for d in sorted((GEOFC / "runs/main/GEO").iterdir()):
        out += [f"runs/main/GEO/{d.name}/{n}" for n in ("COMPLETE.json", "metrics.json", "outputs.npz", "batches.csv", "boundary_state.pt")]
    return out


def freeze():
    out = HERE / "FREEZE.json"
    if out.exists():
        raise FileExistsError(out)
    rec = {"own": {f: sha(HERE / f) for f in OWN},
           "geofc_frozen_code": json.loads((GEOFC / "FREEZE.json").read_text())["own"],
           "geofc_places_results": {f: sha(GEOFC / f) for f in geofc_places_files()},
           "p1_reference": {f"{s}/{n}": sha(P1ROOT / s / n) for s in STREAMS for n in ("INITIAL_STATE.json", "RUN_MANIFEST.json", "STREAM_COMPLETE.json")}}
    for s in STREAMS:
        for i, d in enumerate(G.DOMAINS):
            for n in ("metrics.json", "boundary_state.pt", "samples.npz"):
                rec["p1_reference"][f"{s}/domains/{i:02d}_{d}/{n}"] = sha(P1ROOT / s / "domains" / f"{i:02d}_{d}" / n)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    (HERE / "BENCHMARK_PROTOCOL.sha256").write_text(rec["own"]["BENCHMARK_PROTOCOL.md"] + "  BENCHMARK_PROTOCOL.md\n", encoding="utf-8")
    print("frozen", sum(len(v) for v in rec.values()), "entries; protocol", rec["own"]["BENCHMARK_PROTOCOL.md"])


def verify(full=False):
    R.verify()  # GEO-FC frozen code, harness, pins (checkpoint, bank, shared runtime) and Places P1 references
    fr = json.loads((HERE / "FREEZE.json").read_text(encoding="utf-8"))
    bad = [f for f, h in fr["own"].items() if sha(HERE / f) != h]
    bad += [f for f, h in fr["geofc_frozen_code"].items() if sha(GEOFC / f) != h]
    if full:
        bad += [f for f, h in fr["geofc_places_results"].items() if sha(GEOFC / f) != h]
        bad += [f for f, h in fr["p1_reference"].items() if sha(P1ROOT / f) != h]
    else:  # per-process: light references (large samples.npz checked at preflight and at the end)
        bad += [f for f, h in fr["p1_reference"].items() if not f.endswith("samples.npz") and sha(P1ROOT / f) != h]
    if bad:
        raise GateFailure(f"hash mismatch: {bad[:10]} (+{max(0, len(bad) - 10)})")
    return fr


def stream_start(e0, stream, initial, log):
    """e0028_compat.stream_start.make_stream_start_model with the stream as a parameter (same checks)."""
    from research_integration.e0028_compat.stream_start import P1_DATA_DIR
    _, installed = rt.install_target_transform("P1")
    if not installed:
        raise GateFailure("P1 target transform not installed")
    cfg, args = rt.load_native_config(stream, "P1", e0.OUT / "gpu_logs", rt.Path(P1_DATA_DIR), False)
    if str(cfg.DATA_DIR) != P1_DATA_DIR:
        raise GateFailure(f"DATA_DIR {cfg.DATA_DIR}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    model, build_s = rt.build_native_model(cfg, args)
    contract = json.loads(json.dumps(rt.validate_runtime_contract(model, cfg, "P1")))
    expected = initial["runtime_contract"]
    mism = sorted(k for k in set(expected) | set(contract) if expected.get(k) != contract.get(k))
    if mism:
        raise GateFailure(f"runtime contract differs from P1 INITIAL_STATE ({stream}): {mism}")
    ident = rt.canonical_json_hash(rt.runtime_config_identity_for_arm(cfg, "P1"))
    if ident != initial["config_identity_sha256"]:
        raise GateFailure(f"config identity differs from P1 INITIAL_STATE ({stream})")
    if model.adapted_prompt_stats is not None or len(model.ood_scores_pool) != 0:
        raise GateFailure("stream-start model is not fresh")
    model.eval()
    log({"stream_start": True, "stream": stream, "build_s": build_s, "config_identity_sha256": ident,
         "runtime_contract_equal_initial_state": True})
    return model, cfg


def build_model(e0, stream, initial, index, prev, log):
    from research_integration.e0028_compat.integrity import assert_no_prompt_aliasing
    from research_integration.e0028_compat.stream_start import P1_DATA_DIR
    if index == 0:
        return stream_start(e0, stream, initial, log)
    rt.install_target_transform("P1")
    cfg, _ = rt.load_native_config(stream, "P1", e0.OUT / "gpu_logs", rt.Path(P1_DATA_DIR), False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    base = e0.load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, e0.ThreatModel.corruptions).cuda()
    prompted = e0.doco.configure_model(base, cfg)
    if e0.tensor_hash(prompted.prompts) != initial["runtime_contract"]["initial_prompt_hash"]:
        raise GateFailure("initial prompt hash")
    optimizer = e0.setup_optimizer(e0.doco.collect_params(prompted), cfg)
    model = e0.doco.DOCO(prompted, optimizer, ema_alpha=cfg.OPTIM.DOCO_EMA_ALPHA, warmup_step=cfg.OPTIM.STEPS,
                         gmm_pool_size=cfg.OPTIM.DOCO_GMM_POOL_SIZE, reg_beta=cfg.OPTIM.DOCO_BETA, lr=cfg.OPTIM.LR)
    rt.load_boundary_state(prev, model, index - 1, OWN_PROTOCOL_ID, R.PINS["checkpoint"][1], initial["initial_state_sha256"])
    if e0.tensor_hash(model.train_info[0]) != initial["runtime_contract"]["source_std_hash"] or \
            e0.tensor_hash(model.train_info[1]) != initial["runtime_contract"]["source_mean_hash"]:
        raise GateFailure("source statistics hash")
    log({"restore_aliasing": assert_no_prompt_aliasing(model), "resumed_from": str(prev)})
    model.eval()
    return model, cfg


def run(stream, arm, index, n_batches, tag):
    from research_integration.hguc_e0 import update_e0 as e0
    from research_integration.e0028_compat.integrity import use_p1_image_root
    if stream not in NEW_STREAMS and not (tag.startswith("equiv") and n_batches is not None):
        raise GateFailure("Places365 GEO is reused from GEO-FC; only the five new streams run here (except the equivalence test)")
    domain = G.DOMAINS[index]
    P1 = P1ROOT / stream
    root = HERE / "runs" / tag / stream / arm
    out = root / f"{index:02d}_{domain}"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    state = {"stream": stream, "arm": arm, "domain": domain, "index": index, "tag": tag, "status": "STARTED",
             "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "events": []}
    gates = {"batches": 0}
    rows = []

    def save(status):
        state.update({"status": status, "gates": gates, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30})
        (out / "run_state.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
        if rows:
            with (out / "batches.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    try:
        fr = verify()
        state["protocol_sha256"] = fr["own"]["BENCHMARK_PROTOCOL.md"]
        initial = json.loads((P1 / "INITIAL_STATE.json").read_text(encoding="utf-8"))
        ddir = P1 / "domains" / f"{index:02d}_{domain}"
        p1m = json.loads((ddir / "metrics.json").read_text(encoding="utf-8"))
        with np.load(ddir / "samples.npz", allow_pickle=False) as z:
            paths, labels = z["paths"], z["labels"]
            ref = {"logits": z["logits"], "mask": z["native_routing_mask"].astype(bool)} if arm == "A0" else None
        e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, out
        state["events"].append({"image_root": use_p1_image_root(e0, paths, p1m["sample_id_sha256"], rt.paths_hash)})
        prev = None if index == 0 else root / f"{index - 1:02d}_{G.DOMAINS[index - 1]}" / "boundary_state.pt"
        if prev is not None and not (prev.is_file() and json.loads((prev.parent / "COMPLETE.json").read_text())["complete"]):
            raise GateFailure(f"previous domain incomplete: {prev}")
        model, cfg = build_model(e0, stream, initial, index, prev, state["events"].append)
        hooks = R.GeoHooks(model, F.normalize(torch.tensor(np.load(R.POOL), device="cuda"), dim=1)) if arm == "GEO" else None
        tf = e0.p1_build_eval_transform(cfg)
        nb = len(labels) // 64 if n_batches is None else n_batches
        acc = {k: [] for k in ("pred", "negent", "used", "own", "support")}
        torch.cuda.reset_peak_memory_stats()
        t_dom = time.perf_counter()
        for b in range(nb):
            batch = e0.batches(paths, labels, tf, [b])[0]
            if [str(p) for p in batch[2]] != [str(p) for p in paths[b * 64:(b + 1) * 64]]:
                raise GateFailure(f"batch {b} paths")
            x = batch[0].cuda()
            pre = None if model.adapted_prompt_stats is None else model.adapted_prompt_stats[2].detach().clone()
            pool_before = list(model.ood_scores_pool)
            if hooks:
                hooks.reset()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                o = model(x)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            logits = o[0].detach().float().cpu().numpy()
            used = o[4].detach().cpu().numpy().astype(bool)
            if not np.isfinite(logits).all():
                raise GateFailure(f"non-finite logits batch {b}")
            post = model.adapted_prompt_stats[2] if model.adapted_prompt_stats is not None else None
            r = {"stream": stream, "domain": domain, "index": index, "batch": b, "n_used": int(used.sum()), "t_s": dt,
                 "fifo_len": len(model.ood_scores_pool),
                 "saved_step_norm": float((post.double() - pre.double()).norm()) if (pre is not None and post is not None) else "",
                 "saved_prompt_norm": float(post.norm()) if post is not None else "", "bootstrap": pre is None and post is not None}
            if hooks:
                expected_pool = (pool_before + list(hooks.scores))[-model.ood_scores_pool.maxlen:]
                g = {"crf_once": hooks.n_crf == 1, "pim_once": hooks.n_pim == 1, "used_is_geo": bool(np.array_equal(used, hooks.geo)),
                     "K_self_state": int(used.sum()) == int(hooks.own.sum()), "fifo_appended_once": list(model.ood_scores_pool) == expected_pool}
                if not all(g.values()):
                    raise GateFailure(f"GEO gate batch {b}: {g}")
                r.update({"K_own": int(hooks.own.sum()), "overlap_own": int((used & hooks.own).sum()),
                          "support_mean_used": float(hooks.support[used].mean()) if used.any() else ""})
                acc["own"].append(hooks.own)
                acc["support"].append(hooks.support.astype(np.float32))
                if index == 0 and b == 0:
                    with np.load(ddir / "samples.npz") as z0:
                        gates["first_batch_own_mask_equals_P1"] = bool(np.array_equal(hooks.own, z0["native_routing_mask"][:64].astype(bool)))
                    if not gates["first_batch_own_mask_equals_P1"]:
                        raise GateFailure("GEO first-batch own routing differs from P1")
            else:
                r["K_own"] = int(used.sum())
                sl = slice(b * 64, (b + 1) * 64)
                pa = {"logits": bool(np.array_equal(logits, ref["logits"][sl])), "mask": bool(np.array_equal(used, ref["mask"][sl]))}
                if not all(pa.values()):
                    raise GateFailure(f"A0 parity batch {b}: {pa}")
            rows.append(r)
            acc["pred"].append(logits.argmax(1).astype(np.int16))
            acc["negent"].append(G.neg_entropy(logits))
            acc["used"].append(used)
            gates["batches"] += 1
            if b % 20 == 0:
                save("RUNNING")
        runtime = time.perf_counter() - t_dom
        arrays = {k: np.concatenate(v) for k, v in acc.items() if v}
        arrays["labels"] = labels[: nb * 64]
        np.savez_compressed(out / "outputs.npz", **arrays)
        full = nb * 64 == len(labels)
        res = {"runtime_s": runtime, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "complete": full}
        if full:
            res.update(G.domain_metrics(arrays["pred"], arrays["negent"], arrays["used"], arrays["labels"]))
            rt.save_boundary_state(out / "boundary_state.pt", model, index,
                                   {"arm": arm, "stream": stream, "corruption": domain, "protocol_hash": OWN_PROTOCOL_ID,
                                    "initial_state_sha256": initial["initial_state_sha256"], "checkpoint_sha256": R.PINS["checkpoint"][1]})
            res["boundary_sha256"] = sha(out / "boundary_state.pt")
            if arm == "A0":
                from research_integration.e0028_compat.run_e0028 import boundary_state_checks
                bc = boundary_state_checks(model, ddir / "boundary_state.pt")
                gates["A0_boundary_equals_P1"] = bc.get("all_equal")
                gates["A0_metrics_equal_P1"] = abs(res["acc"] - p1m["acc"]) < 1e-7 and abs(res["auc"] - p1m["auc"]) < 1e-6
                if not (bc.get("all_equal") and gates["A0_metrics_equal_P1"]):
                    raise GateFailure(f"A0 boundary/metrics parity: {bc} {res}")
        (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        verify()
        (out / "COMPLETE.json").write_text(json.dumps({"complete": full, "batches": nb, "boundary_sha256": res.get("boundary_sha256"),
                                                       "outputs_sha256": sha(out / "outputs.npz")}, indent=1), encoding="utf-8")
        save("COMPLETE" if full else "PARTIAL_COMPLETE")
        print(stream, arm, domain, "OK", json.dumps({k: res[k] for k in res if k in ("acc", "auc", "h", "fa_u", "runtime_s")}))
    except Exception as e:
        state["failure"] = f"{type(e).__name__}: {e}"
        save("BLOCKED")
        print("BLOCKED", e)
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--verify-full", action="store_true")
    ap.add_argument("--run", choices=("A0", "GEO"))
    ap.add_argument("--stream", choices=STREAMS)
    ap.add_argument("--domain-index", type=int)
    ap.add_argument("--batches", type=int)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    if a.freeze:
        freeze()
    elif a.verify_full:
        verify(full=True)
        print("VERIFY_FULL OK")
    else:
        run(a.stream, a.run, a.domain_index, a.batches, a.tag)

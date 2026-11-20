"""GEO-ADD factorial admission decomposition, full continual (PROTOCOL.md). One domain per process.

The harness is the verified GEO-T1 harness: stream_start is imported from geo_full_table1/run_table1.py, and the GEO
support score / top-K / metrics come from the frozen GEO-FC geo_lib. Only the admission mask differs per arm (add_lib.py).

  --freeze | --verify-full
  --run ARM --stream S --domain-index I [--batches N] [--tag T]     ARM in {A0, GEO, ADD, DROP, ADD_RAND}
Outputs: runs/<tag>/<stream>/<ARM>/<II>_<domain>/ (batches.csv, outputs.npz, metrics.json, boundary_state.pt, COMPLETE.json)
"""
import argparse
import csv
import json
import time
from pathlib import Path

from research_integration.geo_full_continual import run_geo as R  # installs the archived runtime first
from research_integration.geo_full_table1 import run_table1 as T1

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from research_integration.geo_add import add_lib as A  # noqa: E402

G, rt, sha = R.G, R.rt, R.sha
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
P1ROOT = T1.P1ROOT
STREAMS = T1.STREAMS
OWN_PROTOCOL_ID = "geo-add-v1"
OWN = ["PROTOCOL.md", "add_lib.py", "run_add.py", "test_add.py", "summarize_add.py"]
T1_CODE = ["run_table1.py"]  # harness functions reused (stream_start); summarize_table1 is not used here


class GateFailure(RuntimeError):
    pass


def ref_results():
    """A0 (P1) and GEO (GEO-FC Places + GEO-T1 five streams) result files used by the analysis."""
    out = {}
    for s in STREAMS:
        base = (REPO / "research_integration/geo_full_continual/runs/main/GEO") if s == "places365" else \
            (REPO / "research_integration/geo_full_table1/runs/main" / s / "GEO")
        for i, d in enumerate(G.DOMAINS):
            for n in ("outputs.npz", "metrics.json", "COMPLETE.json"):
                out[str((base / f"{i:02d}_{d}" / n).relative_to(REPO)).replace("\\", "/")] = base / f"{i:02d}_{d}" / n
            for n in ("metrics.json", "samples.npz", "boundary_state.pt"):
                p = P1ROOT / s / "domains" / f"{i:02d}_{d}" / n
                out[f"P1/{s}/{i:02d}_{d}/{n}"] = p
        out[f"P1/{s}/INITIAL_STATE.json"] = P1ROOT / s / "INITIAL_STATE.json"
    return out


def freeze():
    out = HERE / "FREEZE.json"
    if out.exists():
        raise FileExistsError(out)
    rec = {"own": {f: sha(HERE / f) for f in OWN},
           "t1_code": {f: sha(REPO / "research_integration/geo_full_table1" / f) for f in T1_CODE},
           "geofc_frozen_code": json.loads((REPO / "research_integration/geo_full_continual/FREEZE.json").read_text())["own"],
           "references": {k: sha(p) for k, p in ref_results().items()}}
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    (HERE / "PROTOCOL.sha256").write_text(rec["own"]["PROTOCOL.md"] + "  PROTOCOL.md\n", encoding="utf-8")
    print("frozen", sum(len(v) for v in rec.values()), "entries; protocol", rec["own"]["PROTOCOL.md"])


def verify(full=False):
    R.verify()  # GEO-FC frozen code, harness, pins (checkpoint, bank, shared runtime 2c0180d6...), Places P1 refs
    fr = json.loads((HERE / "FREEZE.json").read_text(encoding="utf-8"))
    bad = [f for f, h in fr["own"].items() if sha(HERE / f) != h]
    bad += [f for f, h in fr["t1_code"].items() if sha(REPO / "research_integration/geo_full_table1" / f) != h]
    bad += [f for f, h in fr["geofc_frozen_code"].items() if sha(REPO / "research_integration/geo_full_continual" / f) != h]
    refs = ref_results()
    for k, h in fr["references"].items():
        if (full or not k.endswith(("samples.npz", "outputs.npz", "boundary_state.pt"))) and sha(refs[k]) != h:
            bad.append(k)
    if bad:
        raise GateFailure(f"hash mismatch: {bad[:10]} (+{max(0, len(bad) - 10)})")
    return fr


class AddHooks:
    """Native routing runs exactly once on the arm's own state; the returned mask is the arm's factorial mask."""

    def __init__(self, model, pool, arm, stream, index):
        self.model, self.pool, self.arm, self.stream, self.index = model, pool, arm, stream, index
        self.orig_crf, self.orig_pim = model._compute_routing_features, model._predict_id_mask
        model._compute_routing_features, model._predict_id_mask = self.crf, self.pim
        self.batch = None
        self.reset()

    def reset(self):
        self.n_crf = self.n_pim = 0
        self.support = self.own = self.mask = self.scores = self.info = None

    def crf(self, x, return_raw_logits=False):
        out = self.orig_crf(x, return_raw_logits=return_raw_logits)
        self.support = G.knn_support(out[0], self.pool)  # prompt-free raw CLS, identical to GeoHooks
        self.n_crf += 1
        return out

    def pim(self, ood_scores, device, eligibility=None):
        if eligibility is not None:
            raise GateFailure("native routing path expected (eligibility None)")
        own = self.orig_pim(ood_scores, device, eligibility)
        self.n_pim += 1
        self.own = own.detach().cpu().numpy().astype(bool)
        self.scores = ood_scores.detach().cpu().numpy()
        self.mask, self.info = A.arm_mask(self.arm, self.own, self.support, self.stream, self.index, self.batch)
        return torch.from_numpy(self.mask).to(device)


def build_model(e0, stream, initial, index, prev, log):
    from research_integration.e0028_compat.integrity import assert_no_prompt_aliasing
    from research_integration.e0028_compat.stream_start import P1_DATA_DIR
    if index == 0:
        return T1.stream_start(e0, stream, initial, log)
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
    domain = G.DOMAINS[index]
    P1 = P1ROOT / stream
    root = HERE / "runs" / tag / stream / arm
    out = root / f"{index:02d}_{domain}"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    state = {"stream": stream, "arm": arm, "domain": domain, "index": index, "tag": tag, "status": "STARTED",
             "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "events": []}
    gates = {"batches": 0, "no_adapt_batches": 0}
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
        state["protocol_sha256"] = fr["own"]["PROTOCOL.md"]
        initial = json.loads((P1 / "INITIAL_STATE.json").read_text(encoding="utf-8"))
        ddir = P1 / "domains" / f"{index:02d}_{domain}"
        p1m = json.loads((ddir / "metrics.json").read_text(encoding="utf-8"))
        with np.load(ddir / "samples.npz", allow_pickle=False) as z:
            paths, labels = z["paths"], z["labels"]  # stream order; labels for evaluation only
            ref = {"logits": z["logits"], "mask": z["native_routing_mask"].astype(bool)} if arm == "A0" else None
            p1_first_mask = z["native_routing_mask"][:64].astype(bool)
        e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, out
        state["events"].append({"image_root": use_p1_image_root(e0, paths, p1m["sample_id_sha256"], rt.paths_hash)})
        prev = None if index == 0 else root / f"{index - 1:02d}_{G.DOMAINS[index - 1]}" / "boundary_state.pt"
        if prev is not None and not (prev.is_file() and json.loads((prev.parent / "COMPLETE.json").read_text())["complete"]):
            raise GateFailure(f"previous domain incomplete: {prev}")
        model, cfg = build_model(e0, stream, initial, index, prev, state["events"].append)
        hooks = None if arm == "A0" else AddHooks(model, F.normalize(torch.tensor(np.load(R.POOL), device="cuda"), dim=1), arm, stream, index)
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
                hooks.batch = b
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
            step = float((post.double() - pre.double()).norm()) if (pre is not None and post is not None) else ""
            r = {"stream": stream, "domain": domain, "index": index, "batch": b, "n_used": int(used.sum()), "t_s": dt,
                 "fifo_len": len(model.ood_scores_pool), "saved_step_norm": step,
                 "saved_prompt_norm": float(post.norm()) if post is not None else "", "bootstrap": pre is None and post is not None}
            if int(used.sum()) <= model.min_samples_for_adapt:
                gates["no_adapt_batches"] += 1  # native DOCO path: no adaptation when |admitted| <= 1 (logged, not altered)
            if hooks:
                expected_pool = (pool_before + list(hooks.scores))[-model.ood_scores_pool.maxlen:]
                g = {"crf_once": hooks.n_crf == 1, "pim_once": hooks.n_pim == 1, "used_is_arm_mask": bool(np.array_equal(used, hooks.mask)),
                     "arm_invariants": A.check_mask(arm, used, hooks.own, hooks.info),
                     "fifo_appended_once": list(model.ood_scores_pool) == expected_pool}
                if not all(g.values()):
                    raise GateFailure(f"{arm} gate batch {b}: {g}")
                r.update({"K_own": hooks.info["K_native"], "m": hooks.info["m"], "overlap_own": int((used & hooks.own).sum()),
                          "support_mean_used": float(hooks.support[used].mean()) if used.any() else ""})
                acc["own"].append(hooks.own)
                acc["support"].append(hooks.support.astype(np.float32))
                if index == 0 and b == 0:
                    gates["first_batch_own_mask_equals_P1"] = bool(np.array_equal(hooks.own, p1_first_mask))
                    if not gates["first_batch_own_mask_equals_P1"]:
                        raise GateFailure("first-batch own routing differs from P1")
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
        res = {"runtime_s": runtime, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "complete": full,
               "no_adapt_batches": gates["no_adapt_batches"]}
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
        print(stream, arm, domain, "OK", json.dumps({k: res[k] for k in res if k in ("acc", "auc", "h", "fa_u", "runtime_s", "no_adapt_batches")}))
    except Exception as e:
        state["failure"] = f"{type(e).__name__}: {e}"
        save("BLOCKED")
        print("BLOCKED", e)
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--verify-full", action="store_true")
    ap.add_argument("--run", choices=("A0",) + A.ARMS)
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

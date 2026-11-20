"""GEO_K vs DOCO+P1 full continual (PROTOCOL.md). One domain per process; each arm carries its own boundary state.

  --freeze
  --run ARM --domain-index I [--batches N] [--tag T]      ARM in {A0, GEO}; I=0 starts from the P1 stream start
  --selector-check                                         preflight item 4 (glass state b0 vs E0024 cache)
Outputs: runs/<tag>/<ARM>/<II>_<domain>/ (batches.csv, outputs.npz, metrics.json, boundary_state.pt, COMPLETE.json)
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from research_integration import e0028_compat

rt = e0028_compat.install_runtime()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from research_integration.geo_full_continual import geo_lib as G  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365")
POOL = Path(r"D:\audit\visual_cluster_audit\embeddings\native_source_prototype.npy")
E0024 = REPO / "research_integration/utility_hierarchical_routing/p3b_core/posthoc/utility_probe"
OWN_PROTOCOL_ID = "geo-full-continual-v1"
PINS = {"checkpoint": (REPO / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
                               "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors"),
                       "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b"),
        "source_bank": (POOL, "90bec09fa7f633e43a06c2f2483f68197a2a80e4b4840d25df5c94e4ecd5c640"),
        "shared_runtime": (REPO / "research_integration/preprocessing_table1/runtime.py",
                           "2c0180d69b9c561e10b9088deb7bcd9964e6548f0663804dd3b40dc768aa3900"),
        "p1_initial_state": (P1 / "INITIAL_STATE.json", None)}
OWN = ["PROTOCOL.md", "geo_lib.py", "test_geo.py", "run_geo.py", "summarize_geo.py"]
HARNESS = ["imagenet/method/doco.py", "imagenet/method/vpt.py", "imagenet/octta_metrics.py", "research_integration/hguc_e0/update_e0.py",
           "research_integration/hguc_e0/run_e0.py", "research_integration/e0028_compat/__init__.py",
           "research_integration/e0028_compat/_runtime_compat_20261114.py", "research_integration/e0028_compat/integrity.py",
           "research_integration/e0028_compat/stream_start.py", "research_integration/e0028_compat/run_e0028.py",
           "research_integration/utility_hierarchical_routing/p3b_core/run_p3b.py",
           "research_integration/utility_hierarchical_routing/p3b_core/admission_rules.py"]


class GateFailure(RuntimeError):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def freeze():
    out = HERE / "FREEZE.json"
    if out.exists():
        raise FileExistsError(out)
    rec = {"own": {f: sha(HERE / f) for f in OWN}, "harness": {f: sha(REPO / f) for f in HARNESS},
           "pins": {k: (h or sha(p)) for k, (p, h) in PINS.items()},
           "p1_reference": {f"{i:02d}_{d}/{n}": sha(P1 / "domains" / f"{i:02d}_{d}" / n) for i, d in enumerate(G.DOMAINS)
                            for n in ("metrics.json", "boundary_state.pt")}}
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    (HERE / "PROTOCOL.sha256").write_text(rec["own"]["PROTOCOL.md"] + "  PROTOCOL.md\n", encoding="utf-8")
    print("frozen", sum(len(v) for v in rec.values()), "entries; protocol", rec["own"]["PROTOCOL.md"])


def verify():
    fr = json.loads((HERE / "FREEZE.json").read_text(encoding="utf-8"))
    bad = [f for f, h in fr["own"].items() if sha(HERE / f) != h] + [f for f, h in fr["harness"].items() if sha(REPO / f) != h]
    bad += [k for k, (p, _) in PINS.items() if sha(p) != fr["pins"][k]]
    bad += [f for f, h in fr["p1_reference"].items() if sha(P1 / "domains" / f) != h]
    if bad:
        raise GateFailure(f"hash mismatch: {bad}")
    return fr


class GeoHooks:
    """Self-state GEO_K admission: native routing on GEO's own state gives K_t; mask = top-K_t prompt-free support."""

    def __init__(self, model, pool):
        self.model, self.pool = model, pool
        self.orig_crf, self.orig_pim = model._compute_routing_features, model._predict_id_mask
        model._compute_routing_features, model._predict_id_mask = self.crf, self.pim
        self.reset()

    def reset(self):
        self.n_crf = self.n_pim = 0
        self.support = self.own = self.geo = self.scores = None

    def crf(self, x, return_raw_logits=False):
        out = self.orig_crf(x, return_raw_logits=return_raw_logits)
        self.support = G.knn_support(out[0], self.pool)  # out[0] = prompt-free raw CLS (forward_raw_features(x)[:, 0])
        self.n_crf += 1
        return out

    def pim(self, ood_scores, device, eligibility=None):
        if eligibility is not None:
            raise GateFailure("native routing path expected (eligibility None)")
        own = self.orig_pim(ood_scores, device, eligibility)  # native FIFO + KMeans on GEO's own state, exactly once
        self.n_pim += 1
        self.own = own.detach().cpu().numpy().astype(bool)
        self.scores = ood_scores.detach().cpu().numpy()
        self.geo = G.top_k_mask(self.support, int(self.own.sum()))
        return torch.from_numpy(self.geo).to(device)


def build_model(e0, initial, index, prev_boundary, log):
    from research_integration.e0028_compat.integrity import assert_no_prompt_aliasing
    from research_integration.e0028_compat.stream_start import P1_DATA_DIR, make_stream_start_model
    if index == 0:
        model, cfg = make_stream_start_model(e0, rt, initial, log)
        return model, cfg
    rt.install_target_transform("P1")
    cfg, _ = rt.load_native_config("places365", "P1", e0.OUT / "gpu_logs", rt.Path(P1_DATA_DIR), False)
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
    rt.load_boundary_state(prev_boundary, model, index - 1, OWN_PROTOCOL_ID, PINS["checkpoint"][1], initial["initial_state_sha256"])
    if e0.tensor_hash(model.train_info[0]) != initial["runtime_contract"]["source_std_hash"] or \
            e0.tensor_hash(model.train_info[1]) != initial["runtime_contract"]["source_mean_hash"]:
        raise GateFailure("source statistics hash")
    log({"restore_aliasing": assert_no_prompt_aliasing(model), "resumed_from": str(prev_boundary)})
    model.eval()
    return model, cfg


def run(arm, index, n_batches, tag):
    from research_integration.hguc_e0 import update_e0 as e0
    from research_integration.e0028_compat.integrity import use_p1_image_root
    domain = G.DOMAINS[index]
    root = HERE / "runs" / tag / arm
    out = root / f"{index:02d}_{domain}"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    state = {"arm": arm, "domain": domain, "index": index, "tag": tag, "status": "STARTED",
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
        state["protocol_sha256"] = fr["own"]["PROTOCOL.md"]
        initial = json.loads((P1 / "INITIAL_STATE.json").read_text(encoding="utf-8"))
        ddir = P1 / "domains" / f"{index:02d}_{domain}"
        p1m = json.loads((ddir / "metrics.json").read_text(encoding="utf-8"))
        with np.load(ddir / "samples.npz", allow_pickle=False) as z:
            paths, labels = z["paths"], z["labels"]          # stream order and evaluation labels only
            ref = {"logits": z["logits"], "mask": z["native_routing_mask"].astype(bool)} if arm == "A0" else None
        e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, out
        state["events"].append({"image_root": use_p1_image_root(e0, paths, p1m["sample_id_sha256"], rt.paths_hash)})
        prev = None if index == 0 else root / f"{index - 1:02d}_{G.DOMAINS[index - 1]}" / "boundary_state.pt"
        if prev is not None and not prev.is_file():
            raise GateFailure(f"missing previous boundary {prev}")
        if prev is not None and not json.loads((prev.parent / "COMPLETE.json").read_text())["complete"]:
            raise GateFailure("previous domain not complete")
        model, cfg = build_model(e0, initial, index, prev, state["events"].append)
        hooks = GeoHooks(model, F.normalize(torch.tensor(np.load(POOL), device="cuda"), dim=1)) if arm == "GEO" else None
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
            r = {"domain": domain, "index": index, "batch": b, "n_used": int(used.sum()), "t_s": dt,
                 "fifo_len": len(model.ood_scores_pool),
                 "saved_step_norm": float((post.double() - pre.double()).norm()) if (pre is not None and post is not None) else "",
                 "saved_prompt_norm": float(post.norm()) if post is not None else "", "bootstrap": pre is None and post is not None}
            if hooks:
                expected_pool = (pool_before + list(hooks.scores))[-model.ood_scores_pool.maxlen:]
                fifo_tail_ok = list(model.ood_scores_pool) == expected_pool  # appended exactly once with this batch's scores
                g = {"crf_once": hooks.n_crf == 1, "pim_once": hooks.n_pim == 1, "used_is_geo": bool(np.array_equal(used, hooks.geo)),
                     "K_self_state": int(used.sum()) == int(hooks.own.sum()), "fifo_appended_once": fifo_tail_ok}
                if not all(g.values()):
                    raise GateFailure(f"GEO gate batch {b}: {g}")
                r.update({"K_own": int(hooks.own.sum()), "overlap_own": int((used & hooks.own).sum()),
                          "support_mean_used": float(hooks.support[used].mean()) if used.any() else ""})
                acc["own"].append(hooks.own)
                acc["support"].append(hooks.support.astype(np.float32))
                if index == 0 and b == 0:  # identical start state -> own routing equals P1 batch 0
                    with np.load(ddir / "samples.npz") as z0:
                        gates["first_batch_own_mask_equals_P1"] = bool(np.array_equal(hooks.own, z0["native_routing_mask"][:64].astype(bool)))
                    if not gates["first_batch_own_mask_equals_P1"]:
                        raise GateFailure("GEO first-batch own routing differs from P1 (start states not identical)")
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
                                   {"arm": arm, "stream": "places365", "corruption": domain, "protocol_hash": OWN_PROTOCOL_ID,
                                    "initial_state_sha256": initial["initial_state_sha256"], "checkpoint_sha256": PINS["checkpoint"][1]})
            res["boundary_sha256"] = sha(out / "boundary_state.pt")
            if arm == "A0":
                from research_integration.e0028_compat.run_e0028 import boundary_state_checks
                bc = boundary_state_checks(model, ddir / "boundary_state.pt")
                gates["A0_boundary_equals_P1"] = bc
                gates["A0_metrics_equal_P1"] = abs(res["acc"] - p1m["acc"]) < 1e-7 and abs(res["auc"] - p1m["auc"]) < 1e-6
                if not (bc.get("all_equal") and gates["A0_metrics_equal_P1"]):
                    raise GateFailure(f"A0 boundary/metrics parity: {bc} {res}")
        (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        verify()
        (out / "COMPLETE.json").write_text(json.dumps({"complete": full, "batches": nb, "boundary_sha256": res.get("boundary_sha256"),
                                                       "outputs_sha256": sha(out / "outputs.npz")}, indent=1), encoding="utf-8")
        save("COMPLETE" if full else "PARTIAL_COMPLETE")
        print(arm, domain, "OK", json.dumps({k: res[k] for k in res if k in ("acc", "auc", "h", "fa_u", "fr_s", "runtime_s")}))
    except Exception as e:
        state["failure"] = f"{type(e).__name__}: {e}"
        save("BLOCKED")
        print("BLOCKED", e)
        raise SystemExit(1)


def selector_check():
    """Preflight 4: at the P1 state before glass batch 0, the hook's support equals the E0024 Evidence support and
    top-K_t(cached) equals the frozen set_GEO_K."""
    from research_integration.hguc_e0 import update_e0 as e0
    from research_integration.hguc_e0.run_e0 import domain_path
    out = HERE / "preflight" / "selector_check"
    out.mkdir(parents=True, exist_ok=False)
    initial = json.loads((P1 / "INITIAL_STATE.json").read_text(encoding="utf-8"))
    index, domain = G.DOMAINS.index("glass_blur"), "glass_blur"
    e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, out
    from research_integration.e0028_compat.integrity import use_p1_image_root
    with np.load(P1 / "domains" / f"{index:02d}_{domain}" / "samples.npz") as z:
        paths, labels = z["paths"], z["labels"]
    p1m = json.loads((P1 / "domains" / f"{index:02d}_{domain}" / "metrics.json").read_text())
    use_p1_image_root(e0, paths, p1m["sample_id_sha256"], rt.paths_hash)
    model, cfg = e0.make_model(initial, domain_path("places365", index - 1) / "boundary_state.pt")
    hooks = GeoHooks(model, F.normalize(torch.tensor(np.load(POOL), device="cuda"), dim=1))
    x = e0.batches(paths, labels, e0.p1_build_eval_transform(cfg), [0])[0][0].cuda()
    with torch.no_grad():
        model._compute_routing_features(x)
    z24 = np.load(E0024 / domain / "state_b0.npz")
    k = int(z24["native"].sum())
    res = {"support_bitwise": bool(np.array_equal(hooks.support, z24["support"])),
           "support_max_abs_diff": float(np.abs(hooks.support - z24["support"]).max()),
           "mask_equals_set_GEO_K": bool(np.array_equal(G.top_k_mask(hooks.support, k), z24["set_GEO_K"].astype(bool))), "K": k}
    res["pass"] = res["mask_equals_set_GEO_K"] and res["support_max_abs_diff"] <= 1e-6
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    if not res["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--selector-check", action="store_true")
    ap.add_argument("--run", choices=("A0", "GEO"))
    ap.add_argument("--domain-index", type=int)
    ap.add_argument("--batches", type=int)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    if a.freeze:
        freeze()
    elif a.selector_check:
        verify()
        selector_check()
    else:
        run(a.run, a.domain_index, a.batches, a.tag)

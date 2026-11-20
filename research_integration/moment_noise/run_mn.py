"""MN-POOL: pooled-moment DOCO + same-state dual scoring, Places365 full continual (PROTOCOL.md). One domain per process.

Arms (all with dual scoring):
  A0       native DOCO (must stay bitwise P1 every batch: proves dual scoring does not perturb state)
  ADD_RAND native routing mask + m_t uniform rejected images (GEO-ADD add_lib, unchanged)
  POOL     native routing; L_stat moments computed over [last POOL_N detached admitted prompted-CLS rows ; current rows]
Dual scoring: every batch also scored entirely with the pre-update saved prompt and with the post-update saved prompt,
so arms can be compared at a single state per batch (removes DOCO's pre/post scoring-path confound).
The DOCO source file is not edited; POOL overrides the module-level forward_and_adapt in this process only.

  --freeze | --run ARM --domain-index I [--batches N] [--tag T]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from research_integration.geo_full_continual import run_geo as R  # installs archived runtime first
from research_integration.geo_add import run_add as RA

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

G, rt, sha = R.G, R.rt, R.sha
HERE = Path(__file__).resolve().parent
P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365")
STREAM = "places365"
OWN_PROTOCOL_ID = "moment-noise-v1"
OWN = ["PROTOCOL.md", "AMENDMENT_M1.md", "run_mn.py", "summarize_mn.py", "snr_diag.py", "NOISE_FLOOR_AUDIT.md"]
RUNS = Path("E:/DOCO_MN/runs")  # amendment M1: C: has <6 GB free; image pools need ~150 MB per domain
POOL_N = 256  # PROTOCOL §2: noise floor at n=256 (3.36) ~ DOCO's own source-statistic error (3.1); chosen before any POOL run
ARMS = ("A0", "ADD_RAND", "POOL", "POOL_FRESH")


class GateFailure(RuntimeError):
    pass


def freeze():
    out = HERE / "FREEZE.json"
    if out.exists():
        raise FileExistsError(out)
    rec = {"own": {f: sha(HERE / f) for f in OWN}}
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    (HERE / "PROTOCOL.sha256").write_text(rec["own"]["PROTOCOL.md"] + "  PROTOCOL.md\n", encoding="utf-8")
    print("frozen; protocol", rec["own"]["PROTOCOL.md"])


def verify():
    RA.verify()  # GEO-ADD freeze: add_lib/run_add, GEO-FC code, pins incl. shared runtime, references (light)
    fr = json.loads((HERE / "FREEZE.json").read_text(encoding="utf-8"))
    bad = [f for f, h in fr["own"].items() if sha(HERE / f) != h]
    if bad:
        raise GateFailure(f"hash mismatch: {bad}")
    return fr


class Pool:
    def __init__(self, buf=None):
        self.buf, self.last, self.calls = buf, None, 0

    def stats_input(self, cls):
        return cls if self.buf is None or len(self.buf) == 0 else torch.cat([self.buf.to(cls), cls])

    def commit(self):
        if self.last is not None:
            new = self.last if self.buf is None else torch.cat([self.buf.to(self.last), self.last])
            self.buf = new[-POOL_N:].detach()
        self.last = None


class FreshPool:
    """Amendment M1: keep the last POOL_N admitted *images*; recompute their prompted CLS under the current prompt (no grad)."""

    def __init__(self, imgs=None):
        self.buf, self.last, self.calls = imgs, None, 0

    def stats_input(self, cls, vit_model):
        if self.buf is None or len(self.buf) == 0:
            return cls
        with torch.no_grad():
            feats = torch.cat([vit_model.forward_features(self.buf[i:i + 64])[:, 0] for i in range(0, len(self.buf), 64)])
        return torch.cat([feats.to(cls), cls])

    def commit(self):
        if self.last is not None:
            new = self.last if self.buf is None else torch.cat([self.buf, self.last])
            self.buf = new[-POOL_N:].detach()
        self.last = None


def install_pool(model, pool):
    mod = sys.modules[type(model).__module__]
    pcm = mod.pairwise_cosine_matrix

    @torch.enable_grad()
    def pooled_forward_and_adapt(x, model, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix=None):
        # identical to native forward_and_adapt except the std/mean input (pool rows are detached)
        features_prompted = model.forward_features(x)
        cls_features_prompted = features_prompted[:, 0]
        stats_in = pool.stats_input(cls_features_prompted, model) if isinstance(pool, FreshPool) else pool.stats_input(cls_features_prompted)
        batch_std, batch_mean = torch.std_mean(stats_in, dim=0)
        src_std = train_info[0].to(device=batch_std.device, dtype=batch_std.dtype)
        src_mean = train_info[1].to(device=batch_mean.device, dtype=batch_mean.dtype)
        std_loss = torch.norm(batch_std - src_std, p=2)
        mean_loss = torch.norm(batch_mean - src_mean, p=2)
        loss_stat = std_loss + mean_loss
        loss_reg = torch.tensor(0.0).cuda()
        if x.shape[0] > 1 and reg_beta > 0:
            sim_prompted = pcm(cls_features_prompted)
            sim_raw = raw_sim_matrix if raw_sim_matrix is not None else pcm(raw_cls_features)
            loss_reg = torch.norm(sim_prompted - sim_raw, p="fro")
        loss = loss_stat + reg_beta * loss_reg
        output = model.vit.forward_head(features_prompted)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        pool.last = x.detach() if isinstance(pool, FreshPool) else cls_features_prompted.detach()
        pool.calls += 1
        return output, loss, batch_mean, batch_std

    mod.forward_and_adapt = pooled_forward_and_adapt


@torch.no_grad()
def logits_under(model, x, prompt):
    p = model.model.prompts
    old, was_training = p.data.clone(), model.model.training
    model.model.eval()
    p.data.copy_(prompt.to(device=p.device, dtype=p.dtype))
    out = model.model(x).float().cpu().numpy()
    p.data.copy_(old)
    model.model.train(was_training)
    return out


def build_model(e0, initial, index, prev, log):
    from research_integration.e0028_compat.integrity import assert_no_prompt_aliasing
    from research_integration.e0028_compat.stream_start import P1_DATA_DIR
    if index == 0:
        return RA.T1.stream_start(e0, STREAM, initial, log)
    rt.install_target_transform("P1")
    cfg, _ = rt.load_native_config(STREAM, "P1", e0.OUT / "gpu_logs", rt.Path(P1_DATA_DIR), False)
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
    log({"restore_aliasing": assert_no_prompt_aliasing(model), "resumed_from": str(prev)})
    model.eval()
    return model, cfg


def run(arm, index, n_batches, tag):
    from research_integration.hguc_e0 import update_e0 as e0
    from research_integration.e0028_compat.integrity import use_p1_image_root
    domain = G.DOMAINS[index]
    root = RUNS / tag / STREAM / arm
    out = root / f"{index:02d}_{domain}"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    state = {"arm": arm, "domain": domain, "index": index, "tag": tag, "status": "STARTED", "pool_n": POOL_N,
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
            paths, labels = z["paths"], z["labels"]
            ref = {"logits": z["logits"], "mask": z["native_routing_mask"].astype(bool)}
        e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, out
        state["events"].append({"image_root": use_p1_image_root(e0, paths, p1m["sample_id_sha256"], rt.paths_hash)})
        prev = None if index == 0 else root / f"{index - 1:02d}_{G.DOMAINS[index - 1]}"
        if prev is not None and not ((prev / "COMPLETE.json").is_file() and json.loads((prev / "COMPLETE.json").read_text())["complete"]):
            raise GateFailure(f"previous domain incomplete: {prev}")
        model, cfg = build_model(e0, initial, index, None if prev is None else prev / "boundary_state.pt", state["events"].append)
        pool = None
        if arm in ("POOL", "POOL_FRESH"):
            buf = None
            if prev is not None:
                pc = json.loads((prev / "COMPLETE.json").read_text())
                if sha(prev / "pool_state.pt") != pc["pool_sha256"]:
                    raise GateFailure("pool state hash")
                buf = torch.load(prev / "pool_state.pt", map_location="cuda")
            pool = FreshPool(buf) if arm == "POOL_FRESH" else Pool(buf)
            install_pool(model, pool)
        hooks = RA.AddHooks(model, F.normalize(torch.tensor(np.load(R.POOL), device="cuda"), dim=1), "ADD_RAND", STREAM, index) \
            if arm == "ADD_RAND" else None
        tf = e0.p1_build_eval_transform(cfg)
        nb = len(labels) // 64 if n_batches is None else n_batches
        acc = {k: [] for k in ("pred", "negent", "used", "pred_pre", "negent_pre", "pred_post", "negent_post")}
        torch.cuda.reset_peak_memory_stats()
        t_dom = time.perf_counter()
        for b in range(nb):
            batch = e0.batches(paths, labels, tf, [b])[0]
            if [str(p) for p in batch[2]] != [str(p) for p in paths[b * 64:(b + 1) * 64]]:
                raise GateFailure(f"batch {b} paths")
            x = batch[0].cuda()
            pre = (model.adapted_prompt_stats[2] if model.adapted_prompt_stats is not None else model.model.prompts).detach().clone().cpu()
            pool_len_before = 0 if (pool is None or pool.buf is None) else len(pool.buf)
            if hooks:
                hooks.reset(); hooks.batch = b
            if pool:
                pool.calls = 0
            with torch.no_grad():
                o = model(x)
            logits = o[0].detach().float().cpu().numpy()
            used = o[4].detach().cpu().numpy().astype(bool)
            if not np.isfinite(logits).all():
                raise GateFailure(f"non-finite logits batch {b}")
            post = model.adapted_prompt_stats[2].detach().clone().cpu() if model.adapted_prompt_stats is not None else pre
            lp, lq = logits_under(model, x, pre), logits_under(model, x, post)
            r = {"batch": b, "n_used": int(used.sum()), "step_norm": float((post.double() - pre.double()).norm()), "pool_len": pool_len_before}
            sl = slice(b * 64, (b + 1) * 64)
            if arm == "A0" or (arm in ("POOL", "POOL_FRESH") and index == 0 and b == 0):
                pa = {"logits": bool(np.array_equal(logits, ref["logits"][sl])), "mask": bool(np.array_equal(used, ref["mask"][sl]))}
                if not all(pa.values()):
                    raise GateFailure(f"{arm} P1 parity batch {b}: {pa}")
            if hooks:
                if not (RA.A.check_mask("ADD_RAND", used, hooks.own, hooks.info) and np.array_equal(used, hooks.mask)
                        and hooks.n_pim == 1 and hooks.n_crf == 1):
                    raise GateFailure(f"ADD_RAND gates batch {b}")
                if index == 0 and b == 0 and not np.array_equal(hooks.own, ref["mask"][:64]):
                    raise GateFailure("ADD_RAND first-batch own routing differs from P1")
            if pool:
                adapted = int(used.sum()) > model.min_samples_for_adapt
                if adapted and pool.calls < 1:
                    raise GateFailure(f"POOL adapt call missing batch {b}")
                pool.commit()
                if pool.buf is not None and len(pool.buf) > POOL_N:
                    raise GateFailure("pool overflow")
            rows.append(r)
            acc["pred"].append(logits.argmax(1).astype(np.int16)); acc["negent"].append(G.neg_entropy(logits)); acc["used"].append(used)
            acc["pred_pre"].append(lp.argmax(1).astype(np.int16)); acc["negent_pre"].append(G.neg_entropy(lp))
            acc["pred_post"].append(lq.argmax(1).astype(np.int16)); acc["negent_post"].append(G.neg_entropy(lq))
            gates["batches"] += 1
            if b % 20 == 0:
                save("RUNNING")
        runtime = time.perf_counter() - t_dom
        arrays = {k: np.concatenate(v) for k, v in acc.items()}
        arrays["labels"] = labels[: nb * 64]
        np.savez_compressed(out / "outputs.npz", **arrays)
        full = nb * 64 == len(labels)
        res = {"runtime_s": runtime, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "complete": full}
        comp = {"complete": full, "batches": nb}
        if full:
            res.update(G.domain_metrics(arrays["pred"], arrays["negent"], arrays["used"], arrays["labels"]))
            for tagp in ("pre", "post"):
                m = G.domain_metrics(arrays[f"pred_{tagp}"], arrays[f"negent_{tagp}"], arrays["used"], arrays["labels"])
                res.update({f"{k}_{tagp}_all": m[k] for k in ("acc", "auc", "h")})
            rt.save_boundary_state(out / "boundary_state.pt", model, index,
                                   {"arm": arm, "stream": STREAM, "corruption": domain, "protocol_hash": OWN_PROTOCOL_ID,
                                    "initial_state_sha256": initial["initial_state_sha256"], "checkpoint_sha256": R.PINS["checkpoint"][1]})
            comp["boundary_sha256"] = sha(out / "boundary_state.pt")
            if pool:
                torch.save(pool.buf, out / "pool_state.pt")
                comp["pool_sha256"] = sha(out / "pool_state.pt")
            if arm == "A0":
                from research_integration.e0028_compat.run_e0028 import boundary_state_checks
                bc = boundary_state_checks(model, ddir / "boundary_state.pt")
                gates["A0_boundary_equals_P1"] = bc.get("all_equal")
                if not bc.get("all_equal") or abs(res["acc"] - p1m["acc"]) > 1e-7:
                    raise GateFailure(f"A0 boundary/metrics parity {bc}")
        (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        comp["outputs_sha256"] = sha(out / "outputs.npz")
        (out / "COMPLETE.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
        save("COMPLETE" if full else "PARTIAL_COMPLETE")
        print(arm, domain, "OK", json.dumps({k: res[k] for k in res if k in ("acc", "auc", "h", "auc_post_all", "runtime_s")}))
    except Exception as e:
        state["failure"] = f"{type(e).__name__}: {e}"
        save("BLOCKED")
        print("BLOCKED", e)
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", choices=ARMS)
    ap.add_argument("--domain-index", type=int)
    ap.add_argument("--batches", type=int)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    if a.freeze:
        freeze()
    else:
        run(a.run, a.domain_index, a.batches, a.tag)

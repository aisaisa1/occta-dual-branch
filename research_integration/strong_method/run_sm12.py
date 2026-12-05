"""SM harness v12 = run_sm11 + arms PO_LR_MLL3 / PO_LR_MLL2 (PROTOCOL_SM12_MLLATE.md, frozen 2026-12-05): PO_LR with the
ML loss path restricted to the CLS moments of layers {10, 11, 12} / {11, 12} (layer 12 = native target). Generated
by make_run_sm12.py; the ML / PO_ML arms are unchanged (layer set = all 12).
SM harness v11 = run_sm8 + arms PO_LR_LN3 / PO_LR_LN4 (PROTOCOL_SM11.md, frozen 2026-11-23): PO_LR plus SAR's
ViT LayerNorm affine set (blocks 0-8) trained by a persistent SGD(m 0.9) on the same DOCO loss, refine steps only.
L_reg raw anchor computed with the original LN values; LN state persists across domains in ln_state.pt.
SM harness v8 = v5 + arm PS_LR (persistent SGD-momentum, control C3; PROTOCOL_SM8.md).
SM harness v5 = v4 + review-driven arms (PROTOCOL_SM5.md):
  A0X    native DOCO trajectory (bitwise A0 parity every batch) + extra inference outputs per batch:
         logits under Polyak/EMA-averaged saved prompts (decays EMA_DECAYS) and logits of the horizontally flipped batch
         under the post-update saved prompt. Pure inference: the adaptation trajectory is untouched.
  PO_LR  persistent AdamW with lr x PO_LR_SCALE (6.5 = native/PO median live step ratio measured in SM-1 smoke), so the
         SNR-weighted step has the native step size.
SM harness v4 = v3 + --stream (all six OOD streams; P1 cache per stream).
SM harness v3 = v2 + SS10 (final-layer target from src_stats_n10.pt, 10 images/class).
SM harness v2 = run_sm.py (unchanged arms) + factorial extension (PROTOCOL_SM2.md).
Arm name = <UPDATE>[_ALL]. UPDATE in {A0, PO, ML, PO_ML, SS}; suffix _ALL admits every image of the batch into the
update (native routing still runs once so the FIFO evolves as in KR-ALL). SS = final-layer-only alignment with the
1,865-image layer-12 source statistics of src_stats_ml.pt instead of DOCO's 300-image train_info.
Original docstring follows.
Strong-method screening harness (Places365 DEV, full continual, one domain per process). PROTOCOL.md.

Arms (all on the verified GEO-ADD/MN harness; doco.py is never edited, overrides live in this process only):
  A0     native DOCO+P1 (bitwise parity with the P1 cache on every batch)
  PO     persistent optimizer: the refine AdamW keeps its (step, exp_avg, exp_avg_sq) state across batches and
         domains instead of being re-created per batch. Same lr/betas/eps/wd. Bootstrap (batch 0) unchanged.
  ML     multi-layer moment alignment: L_stat = mean_l ( ||sigma_l - sigma_s,l|| + ||mu_l - mu_s,l|| ) over the 12
         per-layer CLS vectors (FOA convention); layer 12 uses DOCO's own train_info, layers 1..11 E:/DOCO_SM/src_stats_ml.pt.
         L_reg (beta 0.5) unchanged. Refine only; bootstrap unchanged.
  PO_ML  both.
Logged per batch: admitted count, live/saved step norm, losses; outputs: pred, negent, used, logits (fp16), labels.

  python -B -m research_integration.strong_method.run_sm --run ARM --domain-index I [--batches N] [--tag T]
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

G, rt, sha = R.G, R.rt, R.sha
HERE = Path(__file__).resolve().parent
import os as _os0
P1ROOT = Path(_os0.environ.get("SM_P1ROOT", r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1"))  # LAION-C: set by laion_c/run_sm_laion.py
STREAM = "places365"  # set per process by --stream
P1 = P1ROOT / STREAM
OWN_PROTOCOL_ID = "strong-method-v1"
import os as _os
_cal = Path(__file__).resolve().parent / "logs" / "sm8_calibration.json"
PS_LR = float(_os.environ["SM8_PS_LR"]) if "SM8_PS_LR" in _os.environ else (json.loads(_cal.read_text())["eta_s"] if _cal.is_file() else None)
RUNS = Path("E:/DOCO_SM/runs")  # same root; arm names do not collide with run_sm.py
SRC_ML = Path("E:/DOCO_SM/src_stats_ml.pt")
UPDATES = ("A0", "PO", "ML", "PO_ML", "SS", "SS10", "A0X", "PO_LR", "PS_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_LN3", "PO_LR_LN4", "PO_LR_MLL3", "PO_LR_MLL2")
MLL = {"PO_LR_MLL3": (10, 11, 12), "PO_LR_MLL2": (11, 12)}  # PROTOCOL_SM12 (1-indexed CLS layers; 12 = native)
assert all(12 in v for v in MLL.values())
LN_LR = {"PO_LR_LN3": 1e-3, "PO_LR_LN4": 1e-4}  # PROTOCOL_SM11 (SAR ViT lr 0.001 and one decade lower)
DP_MAX = {"PO_LR_DP10": 0.1, "PO_LR_DP20": 0.2}  # PROTOCOL_SM9
EMA_DECAYS = (0.5, 0.9, 0.97)
PO_LR_SCALE = 6.5
ARMS = UPDATES + tuple(u + "_ALL" for u in UPDATES)


class GateFailure(RuntimeError):
    pass


class PersistentAdamW:
    """Carries torch AdamW per-parameter state across DOCO's per-batch optimizer re-creation."""

    def __init__(self, state=None):
        self.state = state  # {"step", "exp_avg", "exp_avg_sq"} or None
        self.opt = None

    def build(self, param, lr):
        self.opt = torch.optim.AdamW([param], lr=lr)  # identical constructor to DOCO._build_prompt_optimizer
        if self.state is not None:
            self.opt.state[param] = {k: v.clone().to(param.device) if torch.is_tensor(v) else v for k, v in self.state.items()}
        return self.opt

    def harvest(self):
        if self.opt is not None:
            (p,) = self.opt.param_groups[0]["params"]
            st = self.opt.state.get(p)
            if st:
                self.state = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in st.items()}


class PersistentSGD:
    """Control C3: SGD(momentum=0.9) whose momentum buffer persists across batches. Bootstrap uses a fresh native AdamW (not carried)."""

    def __init__(self, state=None, lr=None):
        self.state = state  # {"momentum_buffer", "step"} or None
        self.opt = None
        self.lr = lr
        self._step = 0 if state is None else int(state["step"])

    def build(self, param, native_lr, bootstrap):
        if bootstrap:
            self.opt = None
            return torch.optim.AdamW([param], lr=native_lr)  # identical to DOCO._build_prompt_optimizer
        self.opt = torch.optim.SGD([param], lr=self.lr, momentum=0.9, dampening=0, nesterov=False, weight_decay=0)
        if self.state is not None:
            self.opt.state[param] = {"momentum_buffer": self.state["momentum_buffer"].clone().to(param.device)}
        return self.opt

    def harvest(self):
        if self.opt is not None:
            (p,) = self.opt.param_groups[0]["params"]
            st = self.opt.state.get(p)
            if st and st.get("momentum_buffer") is not None:
                self._step += 1
                self.state = {"momentum_buffer": st["momentum_buffer"].detach().clone(), "step": self._step}
            self.opt = None


SAR_SKIP = ("blocks.9", "blocks.10", "blocks.11")


def sar_ln_params(vit):
    """SAR collect_params for ViT-Base (official sar.py, verified 2026-11-23): LayerNorm weight/bias, blocks 0-8 only."""
    ps, names = [], []
    for nm, m in vit.named_modules():
        if any(s in nm for s in SAR_SKIP) or "norm." in nm or nm == "norm":
            continue
        if isinstance(m, torch.nn.LayerNorm):
            for pn, p in m.named_parameters(recurse=False):
                if pn in ("weight", "bias"):
                    ps.append(p); names.append(f"{nm}.{pn}")
    return ps, names


class LNAdapter:
    """Persistent SGD(momentum 0.9) on SAR's LN set; original values kept for the raw anchor and the boundary checkpoint."""

    def __init__(self, vit, lr, state=None):
        import contextlib
        self._ctx = contextlib.contextmanager
        self.params, self.names = sar_ln_params(vit)
        if len(self.params) != 36:
            raise GateFailure(f"SAR LN set has {len(self.params)} tensors, expected 36")
        self.orig = [p.detach().clone() for p in self.params]
        self.lr, self.steps = lr, 0
        self.opt = torch.optim.SGD(self.params, lr=lr, momentum=0.9, dampening=0, nesterov=False, weight_decay=0)
        if state is not None:
            if state["names"] != self.names or abs(state["lr"] - lr) > 0:
                raise GateFailure("ln state names/lr mismatch")
            for p, o, v in zip(self.params, self.orig, state["orig"]):
                if not torch.equal(o.cpu(), v):
                    raise GateFailure("ln original values differ from checkpoint")
            with torch.no_grad():
                for p, v in zip(self.params, state["values"]):
                    p.copy_(v.to(p))
            for p, mb in zip(self.params, state["momentum"]):
                if mb is not None:
                    self.opt.state[p] = {"momentum_buffer": mb.clone().to(p)}
            self.steps = int(state["steps"])
        self.set_trainable(False)

    def set_trainable(self, on):
        for p in self.params:
            p.requires_grad_(on)
            if not on:
                p.grad = None

    def step(self):
        if any(p.grad is None for p in self.params):
            raise GateFailure("LN grad missing on a refine step")
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.steps += 1

    def original(self):
        @self._ctx
        def cm():
            cur = [p.detach().clone() for p in self.params]
            with torch.no_grad():
                for p, o in zip(self.params, self.orig):
                    p.copy_(o)
            try:
                yield
            finally:
                with torch.no_grad():
                    for p, c in zip(self.params, cur):
                        p.copy_(c)
        return cm()

    def drift(self):
        return float(sum(float((p.detach().double() - o.double()).pow(2).sum()) for p, o in zip(self.params, self.orig)) ** 0.5)

    def state(self):
        return {"names": self.names, "lr": self.lr, "steps": self.steps,
                "orig": [o.detach().cpu().clone() for o in self.orig],
                "values": [p.detach().cpu().clone() for p in self.params],
                "momentum": [None if self.opt.state.get(p, {}).get("momentum_buffer") is None
                             else self.opt.state[p]["momentum_buffer"].detach().cpu().clone() for p in self.params]}


def install_ln(model, ln):
    """Refine steps: LN trainable and stepped on the same backward as the prompts; bootstrap: LN frozen.
    Raw (un-prompted) features, used for routing at batch 0 and the L_reg anchor, use the original LN values."""
    model._sm11_ln = ln
    native_raw = model.model.forward_raw_features

    def raw_with_original_ln(x):
        with ln.original():
            return native_raw(x)
    model.model.forward_raw_features = raw_with_original_ln


def install(model, arm_full, po, src_ml):
    arm = arm_full.replace("_ALL", "")
    mod = sys.modules[type(model).__module__]
    pcm = mod.pairwise_cosine_matrix
    native_fa = mod.forward_and_adapt
    log = {"calls": 0, "loss_stat_l12": None, "loss_stat_ml": None}
    if arm in ("PO", "PO_ML"):
        model._build_prompt_optimizer = lambda: po.build(model.model.prompts, model.lr)
    if arm in ("PO_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_LN3", "PO_LR_LN4") or arm in MLL:
        # bootstrap (no adapted prompt yet) keeps the native lr; the scale applies to refine steps only (fix 2026-11-17)
        model._build_prompt_optimizer = lambda: po.build(model.model.prompts,
                                                         model.lr if model.adapted_prompt_stats is None else model.lr * PO_LR_SCALE)
    if arm in DP_MAX:
        from timm.layers import DropPath
        blocks = model.model.vit.blocks
        dps = []
        for l, blk in enumerate(blocks):
            p = DP_MAX[arm] * l / (len(blocks) - 1)
            blk.drop_path1, blk.drop_path2 = DropPath(p), DropPath(p)
            dps += [(blk.drop_path1, p), (blk.drop_path2, p)]
        log["dp_max"] = DP_MAX[arm]

        def _set_dp(on):
            for m_, p in dps:
                m_.drop_prob = p if on else 0.0
        _set_dp(False)
        model._sm9_set_dp = _set_dp
    if arm == "PS_LR":
        model._build_prompt_optimizer = lambda: po.build(model.model.prompts, model.lr, model.adapted_prompt_stats is None)
    if arm_full.endswith("_ALL"):
        orig_pim = model._predict_id_mask

        def pim_all(ood_scores, device, eligibility=None):
            own = orig_pim(ood_scores, device, eligibility)  # FIFO append + KMeans exactly once (logged)
            log["own_k"] = int(own.sum())
            return torch.ones_like(own, dtype=torch.bool)
        model._predict_id_mask = pim_all
    if arm in ("SS", "SS10"):
        ss_mean = src_ml["mean"][-1].clone()
        ss_std = src_ml["std"][-1].clone()
        log["ss_swapped"] = False

        @torch.enable_grad()
        def ss_forward_and_adapt(x, model_, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix=None):
            log["calls"] += 1
            if model.adapted_prompt_stats is None:  # bootstrap native
                return native_fa(x, model_, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix)
            return native_fa(x, model_, optimizer, (ss_std.to(train_info[0]), ss_mean.to(train_info[1])),
                             raw_cls_features, reg_beta, raw_sim_matrix)
        mod.forward_and_adapt = ss_forward_and_adapt
        return log
    if arm in ("ML", "PO_ML") or arm in MLL:
        layers = MLL.get(arm, tuple(range(1, 13)))  # PROTOCOL_SM12; ML / PO_ML: all 12 layers as before
        log["layers"] = layers
        mu_s = src_ml["mean"].cuda()
        sd_s = src_ml["std"].cuda()

        @torch.enable_grad()
        def ml_forward_and_adapt(x, model_, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix=None):
            if model.adapted_prompt_stats is None:  # stream bootstrap (50 steps on batch 0): native, unchanged
                log["calls"] += 1
                return native_fa(x, model_, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix)
            v = model_.vit
            h = v.norm_pre(model_.prompt_injection(v._pos_embed(v.patch_embed(x))))
            cls = []
            for i, blk in enumerate(v.blocks):
                h = blk(h)
                if i < len(v.blocks) - 1:
                    cls.append(v.blocks[i + 1].norm1(h[:, 0]))
            features_prompted = v.norm(h)
            cls.append(features_prompted[:, 0])
            terms = []
            for li, c in enumerate(cls):
                if li + 1 not in layers:
                    continue
                sd, mu = torch.std_mean(c, dim=0)
                if li == len(cls) - 1:  # layer 12: DOCO's own source statistics (native term)
                    ss, ms = train_info[0].to(sd), train_info[1].to(mu)
                    batch_std, batch_mean = sd, mu
                else:
                    ss, ms = sd_s[li].to(sd), mu_s[li].to(mu)
                terms.append(torch.norm(sd - ss, p=2) + torch.norm(mu - ms, p=2))
            loss_stat = torch.stack(terms).mean()
            loss_reg = torch.tensor(0.0).cuda()
            cls_features_prompted = features_prompted[:, 0]
            if x.shape[0] > 1 and reg_beta > 0:
                sim_prompted = pcm(cls_features_prompted)
                sim_raw = raw_sim_matrix if raw_sim_matrix is not None else pcm(raw_cls_features)
                loss_reg = torch.norm(sim_prompted - sim_raw, p="fro")
            loss = loss_stat + reg_beta * loss_reg
            output = v.forward_head(features_prompted)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            log["calls"] += 1
            log["loss_stat_l12"] = float(terms[-1])
            log["loss_stat_ml"] = float(loss_stat)
            log["loss_terms"] = ";".join(f"{float(t):.6g}" for t in terms)
            return output, loss, batch_mean, batch_std

        mod.forward_and_adapt = ml_forward_and_adapt
    else:
        @torch.enable_grad()
        def counted(*a, **k):
            log["calls"] += 1
            ln = getattr(model, "_sm11_ln", None)
            if ln is not None:  # PROTOCOL_SM11
                refine = model.adapted_prompt_stats is not None
                ln.set_trainable(refine)
                out_ = native_fa(*a, **k)
                if refine:
                    ln.step()
                else:
                    ln.set_trainable(False)
                return out_
            setdp = getattr(model, "_sm9_set_dp", None)
            if setdp is None:
                return native_fa(*a, **k)
            setdp(model.adapted_prompt_stats is not None)  # DropPath only on refine updates (PROTOCOL_SM9)
            try:
                return native_fa(*a, **k)
            finally:
                setdp(False)
        mod.forward_and_adapt = counted
    return log


def run(arm, index, n_batches, tag, seed=1):
    if (seed == 1) != (not tag.startswith("seed")):
        raise GateFailure("seed != 1 requires tag 'seed<k>' and vice versa")
    from research_integration.hguc_e0 import update_e0 as e0
    from research_integration.e0028_compat.integrity import use_p1_image_root
    domain = G.DOMAINS[index]
    root = RUNS / tag / STREAM / arm
    out = root / f"{index:02d}_{domain}"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    state = {"arm": arm, "domain": domain, "index": index, "tag": tag, "status": "STARTED",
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
        RA.verify()  # frozen GEO-ADD/GEO-FC harness, pinned checkpoint, bank, shared runtime 2c0180d6..., P1 refs
        state["own_sha"] = {f: sha(HERE / f) for f in ("run_sm12.py", "PROTOCOL_SM12_MLLATE.md", "make_run_sm12.py", "run_sm11.py", "PROTOCOL_SM11.md", "run_sm8.py", "PROTOCOL.md", "PROTOCOL_SM2.md", "PROTOCOL_SM4.md", "PROTOCOL_SM5.md", "PROTOCOL_SM8.md", "PROTOCOL_SM9.md")}
        initial = json.loads((P1 / "INITIAL_STATE.json").read_text(encoding="utf-8"))
        ddir = P1 / "domains" / f"{index:02d}_{domain}"
        p1m = json.loads((ddir / "metrics.json").read_text(encoding="utf-8"))
        with np.load(ddir / "samples.npz", allow_pickle=False) as z:
            paths, labels = z["paths"], z["labels"]  # labels for evaluation only
            ref = {"logits": z["logits"], "mask": z["native_routing_mask"].astype(bool)}
        e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, out
        state["events"].append({"image_root": use_p1_image_root(e0, paths, p1m["sample_id_sha256"], rt.paths_hash)})
        prev = None if index == 0 else root / f"{index - 1:02d}_{G.DOMAINS[index - 1]}"
        if prev is not None and not ((prev / "COMPLETE.json").is_file() and json.loads((prev / "COMPLETE.json").read_text())["complete"]):
            raise GateFailure(f"previous domain incomplete: {prev}")
        RA.OWN_PROTOCOL_ID = OWN_PROTOCOL_ID  # boundary meta tag for this harness
        model, cfg = RA.build_model(e0, STREAM, initial, index, None if prev is None else prev / "boundary_state.pt", state["events"].append)
        if arm.replace("_ALL", "") in DP_MAX:  # fix 2026-11-20: `upd` is assigned below (was NameError for every arm)
            torch.manual_seed(10_000 * int(seed) + int(index))
            state["events"].append({"sm9_torch_seed": 10_000 * int(seed) + int(index)})
        if index == 0 and seed != 1:
            # trajectory replicate: only the stream-start prompt initialisation changes (VPT xavier-uniform, same bound)
            import math as _m
            pr = model.model.prompts
            val = _m.sqrt(6. / float(3 * 16 * 16 + pr.shape[-1]))
            g = torch.Generator().manual_seed(int(seed))
            new = ((torch.rand(tuple(pr.shape), generator=g) * 2 - 1) * val).to(pr)
            with torch.no_grad():
                pr.data.copy_(new)
            if "prompts" not in model.model_state:
                raise GateFailure("model_state has no prompts key")
            model.model_state["prompts"] = new.detach().clone()
            state["events"].append({"seed": seed, "init_prompt_norm": float(new.norm())})
        state["seed"] = seed
        po = None
        upd = arm.replace("_ALL", "")
        if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_LN3", "PO_LR_LN4") or upd in MLL:
            st = None
            if prev is not None:
                pc = json.loads((prev / "COMPLETE.json").read_text())
                if pc.get("po_state_sha256") is not None:
                    if sha(prev / "po_state.pt") != pc["po_state_sha256"]:
                        raise GateFailure("po state hash")
                    st = torch.load(prev / "po_state.pt", map_location="cuda", weights_only=False)
            po = PersistentAdamW(st)
        if upd == "PS_LR":
            if PS_LR is None:
                raise GateFailure("PS_LR step size not calibrated (logs/sm8_calibration.json or SM8_PS_LR)")
            st = None
            if prev is not None:
                pc = json.loads((prev / "COMPLETE.json").read_text())
                if pc.get("po_state_sha256") is not None:
                    if sha(prev / "po_state.pt") != pc["po_state_sha256"]:
                        raise GateFailure("po state hash")
                    st = torch.load(prev / "po_state.pt", map_location="cuda", weights_only=False)
            po = PersistentSGD(st, PS_LR)
            state["events"].append({"ps_lr": PS_LR, "ps_resumed_step": None if st is None else int(st["step"])})
            state["events"].append({"po_resumed_step": None if st is None else float(st["step"])})
        src_ml = None
        if upd in ("ML", "PO_ML", "SS", "SS10") or upd in MLL:
            src_path = Path("E:/DOCO_SM/src_stats_n10.pt") if upd == "SS10" else SRC_ML
            src_ml = torch.load(src_path, map_location="cpu", weights_only=False)
            state["events"].append({"src_ml_sha256": sha(src_path), "src_ml_n": src_ml["n"]})
        alog = install(model, "A0" if arm == "A0X" else arm, po, src_ml)
        ln = None
        if upd in LN_LR:  # PROTOCOL_SM11
            lst = None
            if prev is not None:
                pc = json.loads((prev / "COMPLETE.json").read_text())
                if sha(prev / "ln_state.pt") != pc.get("ln_state_sha256"):
                    raise GateFailure("ln state hash")
                lst = torch.load(prev / "ln_state.pt", map_location="cpu", weights_only=False)
            ln = LNAdapter(model.model.vit, LN_LR[upd], lst)
            install_ln(model, ln)
            state["events"].append({"ln_lr": ln.lr, "ln_tensors": len(ln.params), "ln_resumed_steps": ln.steps,
                                    "ln_resumed_drift": ln.drift()})
        ema = None
        if arm == "A0X":
            ema = {}
            if prev is not None:
                pc = json.loads((prev / "COMPLETE.json").read_text())
                if sha(prev / "ema_state.pt") != pc["ema_sha256"]:
                    raise GateFailure("ema state hash")
                ema = torch.load(prev / "ema_state.pt", map_location="cpu", weights_only=False)
        tf = e0.p1_build_eval_transform(cfg)
        nb = len(labels) // 64 if n_batches is None else n_batches
        acc = {k: [] for k in ("pred", "negent", "used", "logits")}
        if arm == "A0X":
            from research_integration.moment_noise.run_mn import logits_under
            for dcy in EMA_DECAYS:
                acc[f"logits_ema{dcy}"] = []
            acc["logits_flip"] = []
        torch.cuda.reset_peak_memory_stats()
        t_dom = time.perf_counter()
        for b in range(nb):
            batch = e0.batches(paths, labels, tf, [b])[0]
            if [str(p) for p in batch[2]] != [str(p) for p in paths[b * 64:(b + 1) * 64]]:
                raise GateFailure(f"batch {b} paths")
            x = batch[0].cuda()
            pre = None if model.adapted_prompt_stats is None else model.adapted_prompt_stats[2].detach().clone()
            alog["calls"] = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                o = model(x)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if po is not None:
                po.harvest()
            logits = o[0].detach().float().cpu().numpy()
            used = o[4].detach().cpu().numpy().astype(bool)
            if not np.isfinite(logits).all():
                raise GateFailure(f"non-finite logits batch {b}")
            post = model.adapted_prompt_stats[2] if model.adapted_prompt_stats is not None else None
            step = float((post.double() - pre.double()).norm()) if (pre is not None and post is not None) else ""
            adapted = int(used.sum()) > model.min_samples_for_adapt
            if not adapted:
                gates["no_adapt_batches"] += 1
            r = {"batch": b, "n_used": int(used.sum()), "t_s": dt, "saved_step_norm": step,
                 "saved_prompt_norm": float(post.norm()) if post is not None else "", "fa_calls": alog["calls"],
                 "loss_stat_l12": alog["loss_stat_l12"], "loss_stat_ml": alog["loss_stat_ml"], "loss_terms": alog.get("loss_terms", ""),
                 "po_step": float(po.state["step"]) if (po is not None and po.state is not None) else "", "own_k": alog.get("own_k", ""),
                 "ln_drift": ln.drift() if ln is not None else "", "ln_steps": ln.steps if ln is not None else ""}
            sl = slice(b * 64, (b + 1) * 64)
            # fix 2026-11-22 (PROTOCOL_CLOSED C2): A0_ALL has upd "A0" but admits every sample, so it must not be held to A0 parity
            if seed == 1 and not arm.endswith("_ALL") and (upd in ("A0", "A0X") or (index == 0 and b == 0)):  # batch 0 = native bootstrap
                pa = {"logits": bool(np.array_equal(logits, ref["logits"][sl])), "mask": bool(np.array_equal(used, ref["mask"][sl]))}
                if not all(pa.values()):
                    raise GateFailure(f"{arm} P1 parity batch {b}: {pa}")
            if index == 0 and b == 0 and upd not in ("A0", "A0X") and adapted and alog["calls"] != 50:
                raise GateFailure(f"bootstrap call count {alog['calls']}")
            if not (index == 0 and b == 0) and adapted and alog["calls"] != 1:
                raise GateFailure(f"refine call count {alog['calls']} batch {b}")
            if arm == "A0X":
                pcur = (post if post is not None else model.model.prompts).detach().cpu().float()
                for dcy in EMA_DECAYS:
                    key = str(dcy)
                    ema[key] = pcur.clone() if key not in ema else dcy * ema[key] + (1 - dcy) * pcur
                    acc[f"logits_ema{dcy}"].append(logits_under(model, x, ema[key]).astype(np.float16))
                acc["logits_flip"].append(logits_under(model, torch.flip(x, dims=[3]), pcur).astype(np.float16))
            rows.append(r)
            acc["pred"].append(logits.argmax(1).astype(np.int16)); acc["negent"].append(G.neg_entropy(logits))
            acc["used"].append(used); acc["logits"].append(logits.astype(np.float16))
            gates["batches"] += 1
            if b % 20 == 0:
                save("RUNNING")
        runtime = time.perf_counter() - t_dom
        arrays = {k: np.concatenate(v) for k, v in acc.items()}
        arrays["labels"] = labels[: nb * 64]
        np.savez_compressed(out / "outputs.npz", **arrays)
        full = nb * 64 == len(labels)
        res = {"runtime_s": runtime, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "complete": full,
               "no_adapt_batches": gates["no_adapt_batches"]}
        comp = {"complete": full, "batches": nb}
        if full:
            res.update(G.domain_metrics(arrays["pred"], arrays["negent"], arrays["used"], arrays["labels"]))
            if upd == "PS_LR":
                # fix 2026-11-20: the boundary stores model.optimizer.state_dict() and the resume loads it into DOCO's
                # AdamW; an SGD state there raises KeyError 'step'. DOCO re-creates its optimizer every batch, so the
                # boundary optimizer is a fresh native AdamW; the SGD momentum persists via po_state.pt as before.
                model.optimizer = torch.optim.AdamW([model.model.prompts], lr=model.lr)
            import contextlib as _cl
            with (ln.original() if ln is not None else _cl.nullcontext()):  # compact checkpoint stores prompts only
                rt.save_boundary_state(out / "boundary_state.pt", model, index,
                                       {"arm": arm, "stream": STREAM, "corruption": domain, "protocol_hash": OWN_PROTOCOL_ID,
                                        "initial_state_sha256": initial["initial_state_sha256"], "checkpoint_sha256": R.PINS["checkpoint"][1]})
            if ln is not None:
                torch.save(ln.state(), out / "ln_state.pt")
                comp["ln_state_sha256"] = sha(out / "ln_state.pt")
                res["ln_drift_end"], res["ln_steps"] = ln.drift(), ln.steps
            comp["boundary_sha256"] = sha(out / "boundary_state.pt")
            if po is not None and po.state is not None:
                torch.save(po.state, out / "po_state.pt")
                comp["po_state_sha256"] = sha(out / "po_state.pt")
            if ema is not None:
                torch.save(ema, out / "ema_state.pt")
                comp["ema_sha256"] = sha(out / "ema_state.pt")
            if upd in ("A0", "A0X") and seed == 1 and not arm.endswith("_ALL"):  # PROTOCOL_CLOSED C2a: no A0 boundary parity for _ALL
                from research_integration.e0028_compat.run_e0028 import boundary_state_checks
                bc = boundary_state_checks(model, ddir / "boundary_state.pt")
                gates["A0_boundary_equals_P1"] = bc.get("all_equal")
                if not bc.get("all_equal") or abs(res["acc"] - p1m["acc"]) > 1e-7:
                    raise GateFailure(f"A0 boundary/metrics parity {bc}")
        (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        comp["outputs_sha256"] = sha(out / "outputs.npz")
        (out / "COMPLETE.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
        save("COMPLETE" if full else "PARTIAL_COMPLETE")
        print("ARM", arm, domain, "OK", json.dumps({k: res[k] for k in res if k in ("acc", "auc", "h", "fa_u", "fr_s", "runtime_s")}))
    except Exception as e:
        state["failure"] = f"{type(e).__name__}: {e}"
        save("BLOCKED")
        print("BLOCKED", e)
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=ARMS, required=True)
    ap.add_argument("--domain-index", type=int, required=True)
    ap.add_argument("--batches", type=int)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stream", default="places365", choices=RA.STREAMS)
    a = ap.parse_args()
    STREAM = a.stream
    P1 = P1ROOT / STREAM
    run(a.run, a.domain_index, a.batches, a.tag, a.seed)

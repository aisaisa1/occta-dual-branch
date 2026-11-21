"""DCP harness (dual_backbone/AUDIT_DCP.md, DESIGN_INTERACTIVE_DB.md) = run_xd.py + DINO-conditioned-prompt arms.
  The classification arm only: per-sample prompts P.expand(B) + U(P, D_i), U = zero-init-W_o cross-attention read-out
  (dcp.DCPReadout, init wo0), D_i = frozen DINOv2-L/14 last-block patch tokens of the same image (PIL path, E4/DB0 transform).
  Routing and the stream bootstrap run unconditioned; the detection arm (PO_LR_ALL) is untouched; native loss unchanged.
  Arms (DCP_ARMS): PO_LR_DCPF (read-out frozen = PO_LR parity), PO_LR_DCP{4,3} (paired tokens, lr_U 1e-4 / 1e-3),
  PO_LR_DCPS{4,3} (shuffled: tokens of the next image of the same batch), PO_LR_DCPC{4,3} (CLS-only token),
  A0_DCP{4,3} (DOCO_DCP: native per-batch prompt optimizer). Read-out + its AdamW state persist via dcp_state.pt.
  Online monitors (no labels) go to batches.csv; ACC / AUROC / H only in the offline analysis (dual_backbone/dcp_analyze.py).
DB1-E3 harness (PROTOCOL_DB1_E3.md) = run_sm10.py + arms PO_LR_XD05 / PO_LR_XD10 (frozen-anchor co-adaptation):
  PO_LR plus, on refine steps, lambda * CE(student logits, fused pseudo-label) on samples admitted by the native mask
  AND known under the online fused detector (ZRUN of PO_LR_ALL energy and frozen-candidate energy, causal z-scores
  carried over the stream). Pseudo-label = argmax(log_softmax(student, detached) + log_softmax(candidate)) (LOGP, D1).
  Candidate logits come from the DB0 cache ($DB1_CAND_ROOT/<stream>/<NN_domain>.npz); the candidate is frozen.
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
XD_LAMBDA = {"PO_LR_XD05": 0.5, "PO_LR_XD10": 1.0}
DCP_ARMS = {"PO_LR_DCPF": ("paired", True, 1e-4), "PO_LR_DCP4": ("paired", False, 1e-4), "PO_LR_DCP3": ("paired", False, 1e-3),
            "PO_LR_DCPS4": ("shuffled", False, 1e-4), "PO_LR_DCPS3": ("shuffled", False, 1e-3),
            "PO_LR_DCPC4": ("cls", False, 1e-4), "PO_LR_DCPC3": ("cls", False, 1e-3),
            "A0_DCP4": ("paired", False, 1e-4), "A0_DCP3": ("paired", False, 1e-3)}   # (token mode, read-out frozen, lr_U)
DCP_INIT_SEED = 20261121
PO_DCP = tuple(a for a in DCP_ARMS if a.startswith("PO_LR"))
UPDATES = ("A0", "PO", "ML", "PO_ML", "SS", "SS10", "A0X", "PO_LR", "PS_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_EG", "PO_LR_XD05", "PO_LR_XD10") + tuple(DCP_ARMS)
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


def install(model, arm_full, po, src_ml):
    arm = arm_full.replace("_ALL", "")
    mod = sys.modules[type(model).__module__]
    pcm = mod.pairwise_cosine_matrix
    native_fa = mod.forward_and_adapt
    log = {"calls": 0, "loss_stat_l12": None, "loss_stat_ml": None}
    if arm in ("PO", "PO_ML"):
        model._build_prompt_optimizer = lambda: po.build(model.model.prompts, model.lr)
    if arm in ("PO_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_EG", "PO_LR_XD05", "PO_LR_XD10") + PO_DCP:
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
    if arm == "PO_LR_EG":
        # PROTOCOL_SM10: refine steps admit the top-n samples by detection-path (PO_LR_ALL, same seed/tag) energy,
        # n = this arm's own native routing count. Native routing still runs once (FIFO + KMeans unchanged).
        # Bootstrap (no adapted prompt yet) stays native, so the batch-0 parity gate is unchanged.
        orig_pim_eg = model._predict_id_mask

        def pim_eg(ood_scores, device, eligibility=None):
            own = orig_pim_eg(ood_scores, device, eligibility)
            if model.adapted_prompt_stats is None:
                return own
            n = int(own.sum())
            b = log["eg_batch"]
            e = torch.as_tensor(log["eg_energy"][b * 64:(b + 1) * 64])
            if e.numel() != own.numel():
                raise GateFailure(f"EG energy length {e.numel()} != batch {own.numel()}")
            m = torch.zeros_like(own, dtype=torch.bool)
            if n > 0:
                m[torch.argsort(-e, stable=True)[:n].to(m.device)] = True
            log["own_k"] = n
            log["eg_overlap"] = int((m & own).sum())
            return m
        model._predict_id_mask = pim_eg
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
    if arm in ("ML", "PO_ML"):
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
            return output, loss, batch_mean, batch_std

        mod.forward_and_adapt = ml_forward_and_adapt
    else:
        @torch.enable_grad()
        def counted(*a, **k):
            log["calls"] += 1
            setdp = getattr(model, "_sm9_set_dp", None)
            if setdp is None:
                return native_fa(*a, **k)
            setdp(model.adapted_prompt_stats is not None)  # DropPath only on refine updates (PROTOCOL_SM9)
            try:
                return native_fa(*a, **k)
            finally:
                setdp(False)
        mod.forward_and_adapt = counted
    if arm in XD_LAMBDA:
        lam = XD_LAMBDA[arm]
        orig_pim_xd = model._predict_id_mask

        def pim_xd(ood_scores, device, eligibility=None):
            m_ = orig_pim_xd(ood_scores, device, eligibility)
            log["xd_mask"] = m_.detach().clone()
            return m_
        model._predict_id_mask = pim_xd
        log["xd_stats"] = []

        @torch.enable_grad()
        def xd_forward_and_adapt(x, model_, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix=None):
            log["calls"] += 1
            if model.adapted_prompt_stats is None:  # stream bootstrap (50 steps on batch 0): native, unchanged
                return native_fa(x, model_, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix)
            features_prompted = model_.forward_features(x)
            cls_features_prompted = features_prompted[:, 0]
            batch_std, batch_mean = torch.std_mean(cls_features_prompted, dim=0)
            src_std = train_info[0].to(device=batch_std.device, dtype=batch_std.dtype)
            src_mean = train_info[1].to(device=batch_mean.device, dtype=batch_mean.dtype)
            loss_stat = torch.norm(batch_std - src_std, p=2) + torch.norm(batch_mean - src_mean, p=2)
            loss_reg = torch.tensor(0.0).cuda()
            if x.shape[0] > 1 and reg_beta > 0:
                sim_prompted = pcm(cls_features_prompted)
                sim_raw = raw_sim_matrix if raw_sim_matrix is not None else pcm(raw_cls_features)
                loss_reg = torch.norm(sim_prompted - sim_raw, p="fro")
            output = model_.vit.forward_head(features_prompted)
            # positions of x (= x_id, admitted samples in batch order) inside the stream
            mask = log["xd_mask"]
            pos_in_batch = torch.nonzero(mask, as_tuple=False).flatten().cpu().numpy()
            if len(pos_in_batch) != x.shape[0]:
                raise GateFailure(f"XD: admitted {len(pos_in_batch)} != x_id {x.shape[0]}")
            gpos = log["eg_batch"] * 64 + pos_in_batch
            known = torch.as_tensor(log["xd_known"][gpos], device=output.device)
            cand_lp = torch.as_tensor(log["xd_cand_logp"][gpos], device=output.device)
            with torch.no_grad():
                y_hat = (torch.log_softmax(output.detach().float(), 1) + cand_lp).argmax(1)
                y_self = output.detach().argmax(1)
            n_sel = int(known.sum())
            loss_xd = torch.nn.functional.cross_entropy(output[known], y_hat[known]) if n_sel > 0 else torch.tensor(0.0).cuda()
            loss = loss_stat + reg_beta * loss_reg + lam * loss_xd
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            log["xd_stats"].append([int(log["eg_batch"]), int(x.shape[0]), n_sel,
                                    int((y_hat[known] != y_self[known]).sum()) if n_sel > 0 else 0, float(loss_xd)])
            return output, loss, batch_mean, batch_std

        mod.forward_and_adapt = xd_forward_and_adapt
    if arm in DCP_ARMS:
        from research_integration.dual_backbone import dcp as DC
        mode, frozen, lr_u = DCP_ARMS[arm]
        with torch.random.fork_rng(devices=[]):   # read-out init must not move the global RNG of the stream
            torch.manual_seed(DCP_INIT_SEED)
            ro = DC.DCPReadout(init="wo0")
        ro = ro.cuda()
        DC.install(model.model, ro)
        dopt = DC.DCPOptimizer(ro, lr_u, frozen)
        ctx = DC.install_token_routing(model, {})
        orig_build = model._build_prompt_optimizer
        model._build_prompt_optimizer = lambda: dopt.bind(orig_build(), bootstrap=model.adapted_prompt_stats is None)

        def dcp_forward_and_adapt(x, model_, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix=None):
            log["calls"] += 1
            out = native_fa(x, model_, optimizer, train_info, raw_cls_features, reg_beta, raw_sim_matrix)
            _, loss, bm, bs = out   # online monitor: split the native loss into L_stat and L_reg (no recomputation of the update)
            ls = float(torch.norm(bs - train_info[0].to(bs)) + torch.norm(bm - train_info[1].to(bm)))
            log["dcp_lstat"], log["dcp_lreg"] = ls, (float(loss) - ls) / reg_beta if reg_beta > 0 else 0.0
            return out
        mod.forward_and_adapt = dcp_forward_and_adapt
        log.update({"dcp_mode": mode, "dcp_frozen": frozen, "dcp_lr_u": lr_u, "dcp_ro": ro, "dcp_opt": dopt, "dcp_ctx": ctx,
                    "dcp_lstat": "", "dcp_lreg": ""})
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
        state["own_sha"] = {f: sha(HERE / f) for f in ("run_dcp.py", "PROTOCOL.md", "PROTOCOL_SM2.md", "PROTOCOL_SM4.md", "PROTOCOL_SM5.md", "PROTOCOL_SM8.md", "PROTOCOL_SM9.md", "PROTOCOL_SM10.md", "../dual_backbone/AUDIT_DCP.md", "../dual_backbone/dcp.py")}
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
        if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_EG", "PO_LR_XD05", "PO_LR_XD10") + PO_DCP:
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
        if upd in ("ML", "PO_ML", "SS", "SS10"):
            src_path = Path("E:/DOCO_SM/src_stats_n10.pt") if upd == "SS10" else SRC_ML
            src_ml = torch.load(src_path, map_location="cpu", weights_only=False)
            state["events"].append({"src_ml_sha256": sha(src_path), "src_ml_n": src_ml["n"]})
        alog = install(model, "A0" if arm == "A0X" else arm, po, src_ml)
        dino = None
        if arm in DCP_ARMS:  # restore the read-out across domains; frozen DINOv2 for the tokens of each batch
            dopt, ctx = alog["dcp_opt"], alog["dcp_ctx"]
            if prev is not None:
                pc = json.loads((prev / "COMPLETE.json").read_text())
                if sha(prev / "dcp_state.pt") != pc.get("dcp_state_sha256"):
                    raise GateFailure("dcp state hash")
                dopt.load(torch.load(prev / "dcp_state.pt", map_location="cuda", weights_only=False), "cuda")
            state["events"].append({"dcp_readout_sha256_at_start": __import__("hashlib").sha256(
                b"".join(v.detach().cpu().numpy().tobytes() for v in alog["dcp_ro"].state_dict().values())).hexdigest(),
                "dcp_mode": alog["dcp_mode"], "dcp_frozen": alog["dcp_frozen"], "dcp_lr_u": alog["dcp_lr_u"]})
            from PIL import Image as _Image
            from torchvision import transforms as _T
            from research_integration.dual_backbone.dcp import load_dinov2_lc_local as _ld
            dino = _ld().eval().cuda()   # local hub cache only, no download
            for p_ in dino.parameters():
                p_.requires_grad_(False)
            tf_d = _T.Compose([_T.Resize(256, interpolation=_T.InterpolationMode.BICUBIC), _T.CenterCrop(224), _T.ToTensor(),
                               _T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])     # E4 / DB0 transform
            tr_path = getattr(e0, "translated", None) or (lambda p_: p_)
            cand_ref = Path(_os.environ.get("DB1_CAND_ROOT", "/media/aisya/Data/DOCO_5080/DB0/dinov2_l14_lc")) / STREAM / f"{index:02d}_{domain}.npz"
            cand_ref = np.load(cand_ref)["logits"] if cand_ref.is_file() else None
        if arm in XD_LAMBDA:  # PROTOCOL_DB1_E3: frozen candidate + online fused detector (causal over the stream)
            from research_integration.dual_backbone.db1_e1_fusion import RunningZ, logsm, lse
            cand_root = Path(_os.environ.get("DB1_CAND_ROOT", "/media/aisya/Data/DOCO_5080/DB0/dinov2_l14_lc")) / STREAM
            za, zb = RunningZ(), RunningZ()
            for j in range(index + 1):
                dj = f"{j:02d}_{G.DOMAINS[j]}"
                ddet = RUNS / tag / STREAM / "PO_LR_ALL" / dj
                cdet = json.loads((ddet / "COMPLETE.json").read_text())
                if not cdet.get("complete") or sha(ddet / "outputs.npz") != cdet.get("outputs_sha256"):
                    raise GateFailure(f"detection path run incomplete or hash mismatch: {ddet}")
                with np.load(ddet / "outputs.npz", allow_pickle=False) as zd:
                    ld, yd = zd["logits"], zd["labels"]
                with np.load(cand_root / f"{dj}.npz", allow_pickle=False) as zc:
                    lc, yc = zc["logits"], zc["labels"]
                if not np.array_equal(yd, yc):
                    raise GateFailure(f"XD: candidate / detection sample order differs on {dj}")
                zf = za(lse(ld)) + zb(lse(lc))
                if j == index:
                    if not np.array_equal(yc, labels):
                        raise GateFailure("XD: candidate sample order differs from this run")
                    alog["xd_known"] = zf > 0
                    alog["xd_cand_logp"] = logsm(lc).astype(np.float32)
                    state["events"].append({"xd_lambda": XD_LAMBDA[arm], "xd_cand": str(cand_root / f"{dj}.npz"),
                                            "xd_cand_sha256": sha(cand_root / f"{dj}.npz"), "xd_known_frac": float((zf > 0).mean())})
        if arm == "PO_LR_EG":  # PROTOCOL_SM10: detection-path energies of the same seed/tag (pre-update logits, causal)
            ddet = RUNS / tag / STREAM / "PO_LR_ALL" / out.name
            cdet = json.loads((ddet / "COMPLETE.json").read_text())
            if not cdet.get("complete") or sha(ddet / "outputs.npz") != cdet.get("outputs_sha256"):
                raise GateFailure(f"detection path run incomplete or hash mismatch: {ddet}")
            with np.load(ddet / "outputs.npz", allow_pickle=False) as zd:
                if not np.array_equal(zd["labels"], labels):
                    raise GateFailure("detection path sample order differs")
                ld = zd["logits"].astype(np.float32)
            mx = ld.max(1)
            alog["eg_energy"] = mx + np.log(np.exp(ld - mx[:, None]).sum(1))
            state["events"].append({"eg_detection_outputs": str(ddet / "outputs.npz"), "eg_outputs_sha256": cdet["outputs_sha256"]})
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
            alog["eg_batch"] = b
            if dino is not None:  # DINO tokens of exactly this batch's images (same canonical paths as x)
                t_d = time.perf_counter()
                with torch.no_grad():
                    xd = torch.stack([tf_d(_Image.open(tr_path(str(p_))).convert("RGB")) for p_ in paths[b * 64:(b + 1) * 64]]).cuda()
                    fd = dino.backbone.forward_features(xd)
                    patch, clst = fd["x_norm_patchtokens"], fd["x_norm_clstoken"][:, None]
                    if index == 0 and b < 2:   # S1a: DINO path parity vs the DB0 cache (logits of the same images)
                        if cand_ref is None:
                            raise GateFailure("DB0 cache missing for the DINO parity gate")
                        dmax = float((dino(xd).float().cpu() - torch.from_numpy(cand_ref[b * 64:(b + 1) * 64].astype(np.float32))).abs().max())
                        gates[f"dino_parity_b{b}"] = dmax
                        if dmax > 0.05:
                            raise GateFailure(f"DINO logits differ from DB0 cache, batch {b}: {dmax}")
                from research_integration.dual_backbone import dcp as _DC
                ctx["tokens"] = _DC.select_tokens(patch, alog["dcp_mode"], clst)
                t_dino = time.perf_counter() - t_d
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
                 "loss_stat_l12": alog["loss_stat_l12"], "loss_stat_ml": alog["loss_stat_ml"],
                 "po_step": float(po.state["step"]) if (po is not None and po.state is not None) else "", "own_k": alog.get("own_k", ""), "eg_overlap": alog.get("eg_overlap", "")}
            if dino is not None:   # online, label-free monitors
                ro_ = alog["dcp_ro"]
                pr = torch.softmax(torch.from_numpy(logits), 1)
                hist = torch.bincount(pr.argmax(1), minlength=pr.shape[1]).float() / pr.shape[0]
                r.update({"dcp_t_dino_s": t_dino, "dcp_offset_norm_refine": ctx.get("offset_norm_refine_existing_prompt"),
                          "dcp_offset_norm_ood": ctx.get("offset_norm_infer_ood"),
                          "dcp_wo_norm": float(ro_.o.weight.norm()), "dcp_g_norm": float(ro_.g.norm()),
                          "dcp_lstat": alog["dcp_lstat"], "dcp_lreg": alog["dcp_lreg"],
                          "pred_entropy": float(-(pr * torch.log(pr + 1e-12)).sum(1).mean()),
                          "class_hist_entropy": float(-(hist[hist > 0] * torch.log(hist[hist > 0])).sum())})
                r.update({f"grad_{k}": v for k, v in alog["dcp_opt"].last_grads.items()})
                ctx["tokens"] = None
            sl = slice(b * 64, (b + 1) * 64)
            if seed == 1 and (upd in ("A0", "A0X") or (index == 0 and b == 0 and not arm.endswith("_ALL"))):  # batch 0 = native bootstrap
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
            rt.save_boundary_state(out / "boundary_state.pt", model, index,
                                   {"arm": arm, "stream": STREAM, "corruption": domain, "protocol_hash": OWN_PROTOCOL_ID,
                                    "initial_state_sha256": initial["initial_state_sha256"], "checkpoint_sha256": R.PINS["checkpoint"][1]})
            comp["boundary_sha256"] = sha(out / "boundary_state.pt")
            if po is not None and po.state is not None:
                torch.save(po.state, out / "po_state.pt")
                comp["po_state_sha256"] = sha(out / "po_state.pt")
            if arm in DCP_ARMS:
                torch.save(alog["dcp_opt"].state(), out / "dcp_state.pt")
                comp["dcp_state_sha256"] = sha(out / "dcp_state.pt")
            if ema is not None:
                torch.save(ema, out / "ema_state.pt")
                comp["ema_sha256"] = sha(out / "ema_state.pt")
            if upd in ("A0", "A0X") and seed == 1:
                from research_integration.e0028_compat.run_e0028 import boundary_state_checks
                bc = boundary_state_checks(model, ddir / "boundary_state.pt")
                gates["A0_boundary_equals_P1"] = bc.get("all_equal")
                if not bc.get("all_equal") or abs(res["acc"] - p1m["acc"]) > 1e-7:
                    raise GateFailure(f"A0 boundary/metrics parity {bc}")
        if arm in XD_LAMBDA:
            xs = np.array(alog["xd_stats"], dtype=np.float64).reshape(-1, 5)
            np.savetxt(out / "xd_stats.csv", xs, delimiter=",", header="batch,n_admitted,n_selected,n_label_differs_from_self,loss_xd", comments="")
            state["xd_summary"] = {"refine_steps": int(len(xs)), "mean_selected": float(xs[:, 2].mean()) if len(xs) else 0.0,
                                   "mean_admitted": float(xs[:, 1].mean()) if len(xs) else 0.0,
                                   "label_flip_rate": float(xs[:, 3].sum() / max(xs[:, 2].sum(), 1))}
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

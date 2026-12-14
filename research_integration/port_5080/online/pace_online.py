"""PART 11 A (PREREG_ONLINE.md): PACE online vs replay, and online cost of 4 configs (RTX 5080, GPU).

One process = one domain, exactly like the frozen harness. The frozen run_sm8 harness (through run_sm_linux.install)
runs unmodified; this file only wraps, in memory:
  - update_e0.batches: also decodes the same 64 images with the DINOv2 transform (data-loading phase);
  - RA.build_model: wraps the DOCO instance's forward; after the native forward of a batch, and in the same process,
    it runs K2 -> DINOv2-L lc forward on the same 64 images -> LOGP + RunningZ;
  - a read-only forward hook on vit.head records (input, output) of every head call of the batch, so that the fp32
    CLS feature of every final logit row is found by exact (bitwise) match of the head output.
K2 = strong_method/diag/final_tables_k2.K2, RunningZ / logsm / lse = dual_backbone/final_system (the modules used by
tables_part2.py). ON-N runs K2 on the head-input feature instead of W+(z - b): k2_on_features below is K2.__call__
with the reconstruction line removed (same EMA, same source moments, same chunking); check_k2_features() proves that
it is bitwise equal to K2 when fed the reconstruction.

ON-R and ON-N are computed in the same process from the same ViT/DINOv2 forwards (the modes differ only in the fp16
rounding points and in the K2 input; K2 never feeds back into the prompt update), so one GPU pass gives both.

Modes:
  --online   tag p11_online, arm PO_LR, Textures seed 1; writes online.npz + online_state.pkl per domain.
  --cost CFG one of A0 | VIT_K2 | A0_DINO | PACE (A3); domain 01 from the stored domain-00 boundary; writes cost.json.
Run from the repo root with env_5080.sh sourced; VRDD_DATA_ROOT / VRDD_P1_ROOT must point at the mounted data disk.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

T_PROC = time.perf_counter()
from research_integration.port_5080 import run_sm_linux as RSL  # noqa: E402  (installs archived runtime)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from research_integration.port_5080 import linux_paths as LP  # noqa: E402
from research_integration.hguc_e0 import update_e0  # noqa: E402
from research_integration.geo_add import run_add as RA  # noqa: E402
from research_integration.shared_trunk import prompt_dino as PD  # noqa: E402
from research_integration.shared_trunk.run_st import dino_transform  # noqa: E402
from research_integration.dual_backbone.final_system import RunningZ, logsm, lse  # noqa: E402
from research_integration.strong_method.diag import final_tables_k2 as FK  # noqa: E402
from research_integration.strong_method.diag.final_tables_k2 import K2  # noqa: E402

S = RSL.S
STREAM = "textures"
COST_CFG = {"A0": ("A0", False, False), "VIT_K2": ("PO_LR", True, False),
            "A0_DINO": ("A0", False, True), "PACE": ("PO_LR", True, True)}


def k2_on_features(k, f):
    """K2.__call__ (final_tables_k2.py:51-58) on given float64 features f instead of f = W+(L - b)."""
    out = np.empty_like(f)
    for i in range(0, len(f), 64):
        x = f[i:i + 64]; mu, sd = x.mean(0), x.std(0) + 1e-6
        k.mu = mu if k.mu is None else 0.9 * k.mu + 0.1 * mu
        k.sd = sd if k.sd is None else 0.9 * k.sd + 0.1 * sd
        out[i:i + 64] = (x - k.mu) / k.sd * FK.SD_SRC + FK.MU_SRC
    return out @ FK.W.T + FK.B


def check_k2_features(L):
    a, b = K2(), K2()
    ref = a(L)
    got = k2_on_features(b, (L.astype(np.float64) - FK.B) @ FK.PINV.T)
    return bool(np.array_equal(ref, got))


class Online:
    """Per-batch online pipeline state for one process (one domain)."""

    def __init__(self, k2_on, dino_on, both_modes, state):
        self.k2_on, self.dino_on, self.both = k2_on, dino_on, both_modes
        self.dino = PD.load_dinov2_lc_local().cuda().eval() if dino_on else None
        self.dtf = dino_transform()
        self.st = state or {"k2r": K2(), "k2n": K2(), "zr": (RunningZ(), RunningZ()), "zn": (RunningZ(), RunningZ())}
        self.head_calls = []
        self.xd = None
        self.acc = {k: [] for k in ("Lv32", "K1r", "K1n", "Ld32", "Sr", "Sn", "cls_r", "cls_n", "feat_match")}
        self.timing = []  # per batch: (gpu_interval_s, mem_allocated_after)
        self.timed = False
        self.batch = 0
        self.batch_peaks = []  # cost mode: (peak_alloc, peak_reserved, n_admitted, n) per batch

    def load_dino_batch(self, paths):
        if self.dino_on:
            ims = []
            for p in paths:
                with Image.open(LP.to_linux(p)) as im:
                    ims.append(self.dtf(im.convert("RGB")))
            self.xd = torch.stack(ims)

    def head_hook(self, mod, inp, out):
        self.head_calls.append((inp[0].detach().float(), out.detach().float()))

    def features_for(self, logits):
        """fp32 head input of every final logit row, by exact match of the head output row."""
        n = logits.shape[0]
        feat = torch.full((n, self.head_calls[0][0].shape[1]), float("nan"), device=logits.device)
        found = torch.zeros(n, dtype=torch.bool, device=logits.device)
        for fin, fout in reversed(self.head_calls):  # latest call first
            eq = (logits[:, None, :] == fout[None, :, :]).all(-1)  # [n, m]
            hit = eq.any(1) & ~found
            if hit.any():
                j = eq.float().argmax(1)
                feat[hit] = fin[j[hit]]
                found |= hit
            if found.all():
                break
        return feat, int(found.sum())

    def after_forward(self, o):
        logits = o[0].detach().float()
        feat, nmatch = self.features_for(logits) if self.k2_on else (None, logits.shape[0])
        L32 = logits.cpu().numpy()
        st = self.st
        res = {}
        if self.k2_on:
            f64 = feat.cpu().numpy().astype(np.float64)
            res["K1n"] = k2_on_features(st["k2n"], f64)
            if self.both:
                res["K1r"] = st["k2r"](L32.astype(np.float16))
        if self.dino_on:
            tf_m, tf_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
            with torch.no_grad():
                Ld32 = self.dino(self.xd.cuda(non_blocking=True)).float().cpu().numpy()
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf_m, tf_c
            res["Ld32"] = Ld32
            vit_n = res["K1n"] if self.k2_on else L32  # ON-N: no rounding
            res["Sn"] = st["zn"][0](lse(vit_n)) + st["zn"][1](lse(Ld32))
            res["cls_n"] = ((logsm(vit_n) + logsm(Ld32)) / 2).argmax(1)
            if self.both:
                Ld16 = Ld32.astype(np.float16)
                res["Sr"] = st["zr"][0](lse(res["K1r"])) + st["zr"][1](lse(Ld16))
                res["cls_r"] = ((logsm(res["K1r"]) + logsm(Ld16)) / 2).argmax(1)
        res["Lv32"] = L32
        res["feat_match"] = np.array([nmatch])
        return res

    def wrap(self, model):
        head = model.model.vit.head
        self.head_equals_k2_W = bool(isinstance(head, torch.nn.Linear) and
                                     np.array_equal(head.weight.detach().double().cpu().numpy(), FK.W) and
                                     np.array_equal(head.bias.detach().double().cpu().numpy(), FK.B))
        if self.k2_on:  # the feature hook is part of the K2 online cost only
            head.register_forward_hook(self.head_hook)
        self.prompt_numel = int(model.model.prompts.numel())
        self.prompt_dtype = str(model.model.prompts.dtype)
        native = model.forward
        depth = [0]

        def forward(*a, **k):
            if depth[0]:
                return native(*a, **k)
            depth[0] += 1
            try:
                self.head_calls = []
                torch.cuda.synchronize()
                if self.batch == 0:
                    self.alloc_before_b0 = torch.cuda.memory_allocated()
                t0 = time.perf_counter()
                o = native(*a, **k)
                res = self.after_forward(o) if (self.k2_on or self.dino_on) else {}
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                self.head_calls = []
                self.timing.append((dt, torch.cuda.memory_allocated(), time.perf_counter()))
                if self.timed:  # per-batch peaks (reset after reading, so batch 0 = warm-up can be excluded)
                    self.batch_peaks.append((torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(),
                                             int(o[4].sum()), int(o[4].numel())))
                    torch.cuda.reset_peak_memory_stats()
                self.batch += 1
                if not self.timed:
                    for kk, v in res.items():
                        self.acc[kk].append(v)
                return o
            finally:
                depth[0] -= 1
        model.forward = forward
        return model


def install_wrappers(onl):
    native_batches = update_e0.batches

    def batches(paths, labels, transform, batch_ids):
        out = native_batches(paths, labels, transform, batch_ids)
        onl.load_dino_batch(out[0][2])
        return out
    update_e0.batches = batches
    native_build = RA.build_model

    def build_model(*a, **k):
        model, cfg = native_build(*a, **k)
        onl.wrap(model)
        return model, cfg
    RA.build_model = build_model


def run_online(index, tag, n_batches=None):
    root = S.RUNS / tag / STREAM / "PO_LR"
    prev_state = None
    if index > 0:
        prev = root / f"{index - 1:02d}_{S.G.DOMAINS[index - 1]}" / "online_state.pkl"
        prev_state = pickle.loads(prev.read_bytes())
    onl = Online(True, True, True, prev_state)
    install_wrappers(onl)
    S.run("PO_LR", index, n_batches, tag, 1)  # raises SystemExit on BLOCKED
    out = root / f"{index:02d}_{S.G.DOMAINS[index]}"
    arr = {k: np.concatenate(v) for k, v in onl.acc.items() if v}
    np.savez(out / "online.npz", Lv32=arr["Lv32"].astype(np.float32), K1r=arr["K1r"].astype(np.float32),
             K1n=arr["K1n"].astype(np.float32), Ld32=arr["Ld32"].astype(np.float32), Sr=arr["Sr"], Sn=arr["Sn"],
             cls_r=arr["cls_r"].astype(np.int16), cls_n=arr["cls_n"].astype(np.int16), feat_match=arr["feat_match"])
    # exact float64 copies for the strict ON-R check (K1r max |delta| <= 1e-5 is judged on float64)
    np.save(out / "K1r_f64.npy", arr["K1r"])
    (out / "online_state.pkl").write_bytes(pickle.dumps(onl.st))
    info = {"index": index, "batches": onl.batch, "head_equals_k2_W": onl.head_equals_k2_W, "feat_match_min": int(arr["feat_match"].min()),
            "k2_features_selfcheck": check_k2_features(arr["Lv32"][:640].astype(np.float16)),
            "gpu_interval_s_sum": float(sum(t[0] for t in onl.timing)), "proc_wall_s": time.perf_counter() - T_PROC}
    (out / "online_info.json").write_text(json.dumps(info, indent=1))
    print("ONLINE", index, json.dumps(info), flush=True)


def run_cost(cfg, tag):
    arm, k2_on, dino_on = COST_CFG[cfg]
    onl = Online(k2_on, dino_on, False, None)
    t_load = time.perf_counter() - T_PROC
    install_wrappers(onl)
    onl.timed = True
    # researcher procedure 2026-12-08: before each config (fresh process; DINOv2 already loaded on the GPU; the frozen harness
    # builds the ViT inside S.run and calls reset_peak_memory_stats again right before its batch loop, run_sm8.py:329)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    S.run(arm, 1, None, tag, 1)
    out = S.RUNS / tag / STREAM / arm / f"01_{S.G.DOMAINS[1]}"
    m = json.loads((out / "metrics.json").read_text())
    tm = onl.timing
    assert len(tm) == 156, len(tm)
    span = tm[155][2] - tm[0][2]  # synchronized end of batch 0 -> synchronized end of batch 155
    gpu = sum(t[0] for t in tm[1:156])
    mem = [t[1] for t in tm]
    res = {"config": cfg, "arm": arm, "tag": tag, "k2": k2_on, "dino": dino_on,
           "proc_wall_s": time.perf_counter() - T_PROC, "model_load_s_before_harness": t_load,
           "harness_runtime_s": m["runtime_s"], "timed_span_s_b1_155": span, "gpu_compute_s_b1_155": gpu,
           "ms_per_image_gpu": 1000 * gpu / (155 * 64), "ms_per_image_span": 1000 * span / (155 * 64),
           "peak_allocated_gib": max(p[0] for p in onl.batch_peaks[1:]) / 2**30,  # batches 1-155 (warm-up excluded)
           "peak_reserved_gib": max(p[1] for p in onl.batch_peaks[1:]) / 2**30,
           "peak_allocated_gib_incl_b0": max(p[0] for p in onl.batch_peaks) / 2**30,
           "peak_reserved_gib_incl_b0": max(p[1] for p in onl.batch_peaks) / 2**30,
           "alloc_before_b0_mib": onl.alloc_before_b0 / 2**20,
           "argmax_peak_batch": int(np.argmax([p[0] for p in onl.batch_peaks[1:]])) + 1,
           "per_batch_peak_alloc_mib": [p[0] / 2**20 for p in onl.batch_peaks],
           "per_batch_n_admitted": [p[2] for p in onl.batch_peaks],
           "prompt_numel": onl.prompt_numel, "prompt_dtype": onl.prompt_dtype,
           "alloc_b1_mib": mem[1] / 2**20, "alloc_b155_mib": mem[155] / 2**20,
           "alloc_growth_mib": (mem[155] - mem[1]) / 2**20, "alloc_per_batch_mib": [x / 2**20 for x in mem],
           "acc": m.get("acc"), "device": torch.cuda.get_device_name(0)}
    (out / "cost.json").write_text(json.dumps(res, indent=1))
    print("COST", json.dumps({k: v for k, v in res.items() if not k.startswith(("alloc_per", "per_batch"))}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain-index", type=int)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cost", choices=list(COST_CFG))
    ap.add_argument("--batches", type=int, help="smoke only (tag must start with p11_smoke)")
    a = ap.parse_args()
    RSL.install(STREAM)
    if a.cost:
        run_cost(a.cost, a.tag)
    else:
        if a.batches is not None and not a.tag.startswith("p11_smoke"):
            raise SystemExit("--batches only with a p11_smoke tag")
        run_online(a.domain_index, a.tag, a.batches)

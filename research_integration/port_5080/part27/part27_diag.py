"""PART 27 (PREREG_PART27.md): prompt-contribution and prompt-token diagnostics for TRIADE-FCS. CPU replay, one process.

Calibration, fusion and RunningZ are the PART 25 engine (arm A0) for every arm; only the source of the branch logits differs.
Labels are used for metrics only. Frozen-prompt logits (B0/B1/B4/B5): frozen_open.py (amendment A27-2).
Secondary arms use the Source-only ViT (no prompt tokens at all): S0/S1 in place of B0/B1, S4/S5 in place of B4/B5.

  python -B -m research_integration.port_5080.part27.part27_diag d2|d1|report
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import hm, logsm, lse
from research_integration.port_5080.part25 import part25_role_ref as P
from research_integration.strong_method import sm15_fcs_analyze as S15

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["VRDD_5080_ROOT"])
OUT = ROOT / "PART27"
FROZEN = OUT / "frozen"
SRC_ONLY = ROOT / "PACE_FINAL_EXPERIMENTS" / "01_main" / "source"
P0_HASH_S1 = "f2742cce29533df08c0c681bbf3febe23b0d87b42560a6ca1d7c5717010204d3"
P0_NORM = {2: 2.829700469970703, 3: 2.8338141441345215}          # run_state init_prompt_norm
BR = {"V": "PO_LR_MLL2", "A": "PO_LR_ALL"}
UNITS = [("imagenet_c", "places365", 1, "dev")] \
    + [("imagenet_c", s, k, "test") for s in P.TEST_STREAMS["imagenet_c"] for k in (1, 2, 3)] \
    + [("laion_c", s, k, "test") for s in P.TEST_STREAMS["laion_c"] for k in (1, 2, 3)] \
    + [("laion_c_i1", s, k, "heldout") for s in P.TEST_STREAMS["laion_c_i1"] for k in (1, 2, 3)]


def wait_load():
    lim = os.cpu_count() - 2
    while os.getloadavg()[0] > lim:
        print(time.strftime("%H:%M:%S"), "load", os.getloadavg()[0], ">", lim, "wait 10 min", flush=True); time.sleep(600)


# ---------------------------------------------------------------- D1
class Calib:
    """TRIADE-FCS calibration state for one logit source (V role: K2; A role: K2 then FC), continual over the stream."""

    def __init__(self):
        self.kV, self.kA, self.fc = P.Ref(False), P.Ref(False), P.Ref(True)

    def v(self, L, bl):
        out = []
        for b in bl:
            f = P.feat(L[b]); self.kV.upd(f, None); out.append(logsm(P.logit(P.k2_map(self.kV, f))))
        return np.concatenate(out)

    def a(self, L, bl, mu_t, Ct):
        out = []
        for b in bl:
            f = P.feat(L[b]); self.kA.upd(f, None)
            fA = P.feat(P.logit(P.k2_map(self.kA, f))); self.fc.upd(fA, None)
            out.append(lse(P.logit(P.fc_map(self.fc, fA, Ct, mu_t))))
        return np.concatenate(out)


def static_pass(bn, st, mu_t, Ct, seed=None):
    """Non-adaptive logits: no tokens (seed None, identical for every seed) or prompt frozen at P_0(seed). V and A share them."""
    f = OUT / "src" / (f"{bn}__{st}.npz" if seed is None else f"{bn}__{st}__frozen_s{seed}.npz")
    if f.is_file():
        return dict(np.load(f))
    c, o = Calib(), {}
    for k in P.domains(bn):
        z = np.load((SRC_ONLY / bn / st if seed is None else FROZEN / bn / st / f"s{seed}") / f"{k}.npz"); L = z["logits"]
        LD = np.load(P.bench(bn)["dino"] / st / f"{k}.npz")["logits"]
        bl = [np.arange(j * 64, (j + 1) * 64) for j in range(len(L) // 64)]
        n = len(bl) * 64; lD = logsm(LD[:n]); r = logsm(L[:n]); v = c.v(L, bl)
        o |= {f"{k}|y": z["labels"][:n], f"{k}|raw": (r + lD).argmax(1), f"{k}|cal": (v + lD).argmax(1),
              f"{k}|raw_n": r.argmax(1), f"{k}|cal_n": v.argmax(1), f"{k}|sraw": lse(L[:n]), f"{k}|scal": c.a(L, bl, mu_t, Ct)}
    f.parent.mkdir(parents=True, exist_ok=True); t_ = f.with_name(f.stem + ".tmp.npz"); np.savez(t_, **o); t_.replace(f)
    return o


def d1_unit(bn, st, sd, split):
    f = OUT / "d1" / f"{bn}__{st}__s{sd}.json"
    if f.is_file():
        return
    _, mu_t, Ct, _ = S15.source()
    static = {"s": static_pass(bn, st, mu_t, Ct), "f": static_pass(bn, st, mu_t, Ct, sd)} if (SRC_ONLY / bn).is_dir() else {}
    c, rows, rz = Calib(), [], {}
    z = lambda key, x: np.concatenate([rz.setdefault(key, P.RZ())(x[i:i + 64]) for i in range(0, len(x), 64)])  # noqa: E731
    for k in P.domains(bn):
        LM, LA, LD, y = P.load_domain(bn, st, sd, k)
        bl = P.batches_for(y, None, None); n = len(bl) * 64
        y = y[:n]; kn = y >= 0; lD = logsm(LD[:n]); zD = z("D", lse(LD[:n]))
        r, v = logsm(LM[:n]), c.v(LM, bl)
        cls = {"ad_raw": (r + lD).argmax(1), "ad_cal": (v + lD).argmax(1), "ad_raw_n": r.argmax(1), "ad_cal_n": v.argmax(1)}
        sA = {"ad_raw": lse(LA[:n]), "ad_cal": c.a(LA, bl, mu_t, Ct)}
        arms = {"B2": ("ad_raw", "ad_raw"), "B3": ("ad_cal", "ad_cal")}
        for t, src in static.items():
            assert np.array_equal(src[f"{k}|y"], y)
            for q in ("raw", "cal", "raw_n", "cal_n"):
                cls[f"{t}_{q}"] = src[f"{k}|{q}"]
            sA |= {f"{t}_raw": src[f"{k}|sraw"], f"{t}_cal": src[f"{k}|scal"]}
            n_ = "S" if t == "s" else "B"
            arms |= {n_ + "0": (f"{t}_raw",) * 2, n_ + "1": (f"{t}_cal",) * 2, n_ + "4": ("ad_cal", f"{t}_cal"), n_ + "5": (f"{t}_cal", "ad_cal")}
        zA = {q: z(q, x) for q, x in sA.items()}
        for a, (cv, ca) in arms.items():
            for dino in (True, False):
                if not dino and a[1] in "45":
                    continue
                p = cls[cv if dino else cv + "_n"]; s = zA[ca] + zD if dino else sA[ca]
                acc = float((p[kn] == y[kn]).mean()); u = float(roc_auc_score(kn, s))
                rows.append({"benchmark": bn, "split": split, "stream": st, "group": "near" if st in P.NEAR else "far", "seed": sd,
                             "domain": k, "arm": a if dino else a + "_noDINO", "acc": 100 * acc, "auroc": 100 * u, "h": 100 * hm(acc, u)})
    f.parent.mkdir(parents=True, exist_ok=True); t_ = f.with_suffix(".tmp"); t_.write_text(json.dumps(rows)); t_.replace(f)


def mode_d1():
    for u in UNITS:
        wait_load(); t = time.time(); d1_unit(*u)
        print(time.strftime("%H:%M:%S"), "d1", *u, f"{time.time() - t:.0f}s", flush=True)
    r0()


def r0():
    """Gate R0: B3 vs PART 25 arm A0 (itself bitwise equal to the recorded SM15 T-M1-FCS)."""
    out, bad = [], 0
    for bn, st, sd, split in UNITS:
        new = [r for r in json.loads((OUT / "d1" / f"{bn}__{st}__s{sd}.json").read_text()) if r["arm"] == "B3"]
        if split == "dev":
            old = [r for r in P.read("dev") if r["arm"] == "A0"]
        else:
            old = [r for f in (P.CK / "test").glob(f"{bn}__{st}__s{sd}__*.json") for r in json.loads(f.read_text()) if r["arm"] == "A0"]
        assert len(new) == len(old) == len(P.domains(bn)), (bn, st, sd, len(new), len(old))
        m = lambda R, k: float(np.mean([r[k] for r in R]))  # noqa: E731
        d = {k: m(new, k) - m(old, k) for k in ("acc", "auroc", "h")}
        ok = abs(d["h"]) <= .10 and abs(d["auroc"]) <= .10; bad += not ok
        out.append({"benchmark": bn, "stream": st, "seed": sd, "split": split, **{f"B3_{k}": m(new, k) for k in d},
                    **{f"A0_{k}": m(old, k) for k in d}, **{f"d_{k}": v for k, v in d.items()}, "PASS": ok})
    P.wcsv(HERE / "R0_repro.csv", out)
    print("R0", "PASS" if not bad else "FAIL", "max|d|", max(abs(r[f"d_{k}"]) for r in out for k in ("acc", "auroc", "h")), flush=True)
    if bad:
        raise SystemExit("R0 FAIL")


# ---------------------------------------------------------------- D2
def p0(seed):
    """Seed 1: native build under RNG_SEED 1 (checked against the logged hash). Seeds 2-3: run_sm8.py:269-281 (checked by norm)."""
    import hashlib
    import torch
    if seed == 1:
        import timm
        torch.manual_seed(1)
        vit = timm.create_model("vit_base_patch16_224", pretrained=False)
        sys.path.insert(0, str(P.REPO / "imagenet"))
        from method.vpt import PromptViT
        q = PromptViT(vit, 8).prompts.detach()
        if hashlib.sha256(q.contiguous().numpy().tobytes()).hexdigest() != P0_HASH_S1:
            raise SystemExit("P_0 seed 1 hash mismatch")
    else:
        q = (torch.rand((1, 8, 768), generator=torch.Generator().manual_seed(seed)) * 2 - 1) * math.sqrt(6 / (3 * 16 * 16 + 768))
        if abs(float(q.norm()) - P0_NORM[seed]) > 1e-5:
            raise SystemExit(f"P_0 seed {seed} norm mismatch")
    return q[0].numpy().astype(np.float64)


def token_metrics(Q, Q0):
    n = np.linalg.norm(Q, axis=1); U = Q / n[:, None]
    s2 = np.linalg.svd(Q, compute_uv=False) ** 2; p = s2 / s2.sum(); p = p[p > 0]
    return {"cbar": float(np.mean([U[i] @ U[j] for i, j in combinations(range(8), 2)])), "erank": float(np.exp(-(p * np.log(p)).sum())),
            "norm_min": float(n.min()), "norm_med": float(np.median(n)), "norm_max": float(n.max()),
            "drift": float(np.linalg.norm(Q - Q0) / np.linalg.norm(Q0)),
            "cos_init": float(np.mean(np.sum(U * Q0 / np.linalg.norm(Q0, axis=1)[:, None], 1)))}


def mode_d2():
    import torch
    wait_load()
    init, rows = {s: p0(s) for s in (1, 2, 3)}, []
    for bn, st, sd, split in UNITS:
        b = P.bench(bn)
        for br, arm in BR.items():
            base = {"benchmark": bn, "split": split, "stream": st, "seed": sd, "branch": br, "layer": "input"}
            for kind in ("saved", "live"):
                rows.append({**base, "prompt": kind, "t": 0, "domain": "init", **token_metrics(init[sd], init[sd])})
            for t, k in enumerate(P.domains(bn), 1):
                d = b["runs"] / b["tags"][sd] / st / arm / k
                q = torch.load(d / "boundary_state.pt", map_location="cpu", weights_only=False)
                with open(d / "batches.csv", newline="") as f:
                    nb = [float(r["saved_prompt_norm"]) for r in csv.DictReader(f) if r["saved_prompt_norm"]]
                for kind, x in (("saved", q["adapted_prompt_stats"][2]), ("live", q["mutable_model"]["model.prompts"])):
                    rows.append({**base, "prompt": kind, "t": t, "domain": k,
                                 **token_metrics(x.reshape(8, 768).numpy().astype(np.float64), init[sd]),
                                 "fro_norm_batch_first": nb[0], "fro_norm_batch_last": nb[-1]})
    P.wcsv(HERE / "D2_tokens.csv", rows)
    last = {}
    for r in rows:
        last[tuple(r[k] for k in ("benchmark", "stream", "seed", "branch", "prompt"))] = r
    P.wcsv(HERE / "D2_final.csv", list(last.values()))
    print("D2 snapshots", len(rows), "final", len(last), flush=True)


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "report":
        from research_integration.port_5080.part27 import part27_report as R
        R.main()
    else:
        {"d1": mode_d1, "d2": mode_d2}[m]()

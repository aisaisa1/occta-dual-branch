"""One-step paired update-utility diagnosis for DOCO+P1 (no new method).

Design (matched, held-out, native trajectory):
  stream batches: 0 = bootstrap (not scored); for t = 1..T:
     u_t = batch 2t-1 (adaptation), h_t = batch 2t (held-out, never adapted on).
  At each t the state S_t is the native DOCO trajectory state before u_t.
  Native branch: apply the native AdamW/EMA update computed on u_t.
  Skip branch:   keep S_t (no update on u_t).
  Both branches predict h_t with the non-adapting inference of isolated_inference
  (routing with the branch's EMA prompt, ID and OOD logits); the same h_t and pool.
  Replay control: the skip branch is evaluated twice from identical state (noise floor).
  Harmful step: dH = H(native) - H(skip) < 0 on h_t.

Predeclared before the run (fixed; no target-label tuning, no threshold fitting):
  label-free signals, higher score = predicted more harmful:
    grad_norm, update_norm, neg_cos(d0,-g), loss_stat, loss_reg,
    entropy_u, neg_accept_u, entropy_h_skip, neg_accept_h_skip, random.
  FREQUENT: pooled harmful fraction >= 0.25.
  PREDICTABLE (per signal): pooled AUROC >= 0.70, bootstrap-over-steps 95% CI lower
    bound > 0.5, one-sided permutation p < 0.05, AUROC > 0.5 in both streams.
  Verdict: SPECIFY_ONE_MECHANISM only if FREQUENT and PREDICTABLE; otherwise STOP.
  Labels are used only to compute dH/ACC/AUROC outcomes and the analysis.
"""

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMAGENET = ROOT / "imagenet"
sys.path.insert(0, str(IMAGENET))
sys.path.insert(0, str(ROOT))

from method.doco import pairwise_cosine_matrix  # noqa: E402
from research_integration.preprocessing_table1.runtime import (  # noqa: E402
    build_native_model, install_target_transform, load_native_config, validate_runtime_contract,
)
from research_integration.scdc_doco.run_scdc_smoke import (  # noqa: E402
    assert_frozen, isolated_inference, parameter_hash, restore, route, sha_tensor, snapshot,
)
from research_integration.scdc_doco.scdc_control_matrix import metrics  # noqa: E402

OUT = Path(r"E:\DOCO_UPDATE_UTILITY")
DATA_ROOT = Path(r"D:\datasets\DOCO")
STREAMS = ("places365", "ssb_hard")
CORRUPTION = "gaussian_noise"
STEPS = 16
BOOT = 200
SEED = 20260
FREQUENT_FRACTION = 0.25
PRED_AUROC = 0.70
PERM = 2000
BOOT_STEPS = 2000

SIGNALS = ("grad_norm", "update_norm", "neg_cos_d0_negg", "loss_stat", "loss_reg",
           "entropy_u", "neg_accept_u", "entropy_h_skip", "neg_accept_h_skip", "random")


def entropy_mean(logits):
    logp = F.log_softmax(logits, dim=-1)
    return float((-(logp.exp() * logp).sum(-1)).mean())


def native_loss_and_grad(model, split):
    """Reproduces forward_and_adapt's L_stat + reg_beta*L_reg gradient at the current prompt."""
    x_id, raw = split["x_id"], split["raw_cls_features_id"]
    model.model.eval()
    model.model.prompts.grad = None
    with torch.enable_grad():
        cls = model.model.forward_features(x_id)[:, 0]
        std, mean = torch.std_mean(cls, dim=0)
        src_std = model.train_info[0].to(device=std.device, dtype=std.dtype)
        src_mean = model.train_info[1].to(device=mean.device, dtype=mean.dtype)
        stat = torch.norm(std - src_std, p=2) + torch.norm(mean - src_mean, p=2)
        reg = torch.norm(pairwise_cosine_matrix(cls) - pairwise_cosine_matrix(raw), p="fro")
        loss = stat + model.reg_beta * reg
        grad, = torch.autograd.grad(loss, model.model.prompts)
    return grad.detach(), float(stat), float(reg)


def cosine(a, b):
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def h_of(logits, labels):
    try:
        m = metrics([logits], [labels])
        return m["acc"], m["auc_ent"], m["h"]
    except Exception:
        return float("nan"), float("nan"), float("nan")


def bootstrap_harm(rng, logits_n, logits_s, labels):
    n = labels.shape[0]
    harm, dh = [], []
    for _ in range(BOOT):
        idx = torch.as_tensor(rng.randint(0, n, size=n))
        _, _, hn = h_of(logits_n[idx], labels[idx])
        _, _, hs = h_of(logits_s[idx], labels[idx])
        if math.isfinite(hn) and math.isfinite(hs):
            dh.append((hn - hs) * 100)
    if not dh:
        return float("nan"), float("nan"), float("nan")
    dh = np.array(dh)
    return float((dh < 0).mean()), float(np.percentile(dh, 2.5)), float(np.percentile(dh, 97.5))


def run_stream(stream, batches_cpu):
    install_target_transform("P1")
    cfg, cli = load_native_config(stream, "P1", OUT / "runtime_config" / stream, DATA_ROOT, False)
    model, build_s = build_native_model(cfg, cli)
    contract = validate_runtime_contract(model, cfg, "P1")
    assert_frozen(model)
    frozen = parameter_hash(model, exclude_prompt=True)

    model.reset()
    model.eval()
    with torch.no_grad():
        model(batches_cpu[0][0].cuda())
    if model.adapted_prompt_stats is None:
        raise RuntimeError("bootstrap failed")

    rows = []
    for t in range(1, STEPS + 1):
        u_img, u_lab = batches_cpu[2 * t - 1][0].cuda(), batches_cpu[2 * t - 1][1]
        h_img, h_lab = batches_cpu[2 * t][0].cuda(), batches_cpu[2 * t][1]
        h_lab = h_lab.cpu()
        base = {"stream": stream, "corruption": CORRUPTION, "step": t,
                "heldout_sha256": sha_tensor(h_lab), "adapt_sha256": sha_tensor(u_lab)}

        ref = snapshot(model)
        split, routed = route(model, u_img)
        mask_u = split["id_mask"].detach().clone()
        if split["x_id"].shape[0] <= model.min_samples_for_adapt:
            restore(model, ref)
            model(u_img)
            rows.append({**base, "status": "ineligible_skipped"})
            continue

        with torch.no_grad():
            logits_u = model.model(u_img)
        g, stat, reg = native_loss_and_grad(model, split)
        p = model.model.prompts.detach().clone()

        model._refine_existing_prompt(split["x_id"], split["raw_cls_features_id"])
        cand = snapshot(model)
        d0 = model.model.prompts.detach() - p
        d0_norm = float(torch.linalg.vector_norm(d0))
        g_norm = float(torch.linalg.vector_norm(g))
        cos_neg = cosine(d0, -g)

        restore(model, cand)
        logits_n, rout_n = isolated_inference(model, h_img)
        restore(model, routed)
        logits_s, rout_s = isolated_inference(model, h_img)
        logits_s2, _ = isolated_inference(model, h_img)   # replay noise floor
        restore(model, cand)                               # advance native trajectory

        hn = h_of(logits_n, h_lab)
        hs = h_of(logits_s, h_lab)
        hs2 = h_of(logits_s2, h_lab)
        rng = np.random.RandomState(SEED + 1000 * STREAMS.index(stream) + t)
        p_harm, ci_lo, ci_hi = bootstrap_harm(rng, logits_n.cpu(), logits_s.cpu(), h_lab)

        dH = (hn[2] - hs[2]) * 100
        rows.append({
            **base, "status": "scored",
            "pseudo_id_u": float(mask_u.float().mean()),
            "accept_h_native": float(rout_n.float().mean()),
            "accept_h_skip": float(rout_s.float().mean()),
            "acc_native": hn[0] * 100, "acc_skip": hs[0] * 100,
            "auroc_native": hn[1] * 100, "auroc_skip": hs[1] * 100,
            "h_native": hn[2] * 100, "h_skip": hs[2] * 100,
            "dACC_pp": (hn[0] - hs[0]) * 100, "dAUROC_pp": (hn[1] - hs[1]) * 100,
            "dH_pp": dH, "harmful": int(dH < 0),
            "replay_dH_pp": (hs2[2] - hs[2]) * 100,
            "P_harm_boot": p_harm, "dH_ci95_lo": ci_lo, "dH_ci95_hi": ci_hi,
            "update_norm": d0_norm, "grad_norm": g_norm, "cos_d0_negg": cos_neg,
            "loss_stat": stat, "loss_reg": reg,
            "entropy_u": entropy_mean(logits_u),
            "entropy_h_skip": entropy_mean(logits_s), "entropy_h_native": entropy_mean(logits_n),
        })
        print(f"[{stream}] step {t}: dH={dH:+.3f}pp harmful={int(dH<0)} |d0|={d0_norm:.3f} "
              f"|g|={g_norm:.4f} cos={cos_neg:+.3f}", flush=True)

    frozen_after = parameter_hash(model, exclude_prompt=True)
    meta = {"stream": stream, "contract": contract, "build_s": build_s,
            "frozen_before": frozen, "frozen_after": frozen_after}
    del model
    torch.cuda.empty_cache()
    return rows, meta


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(set(y.tolist())) < 2 or not np.all(np.isfinite(s)):
        return float("nan")
    return float(roc_auc_score(y, s))


def analyse(rows):
    scored = [r for r in rows if r["status"] == "scored"]
    rng = np.random.RandomState(SEED)
    out = {"n_scored": len(scored), "per_stream": {}, "pooled": {}}

    def summary(subset):
        y = np.array([r["harmful"] for r in subset])
        dh = np.array([r["dH_pp"] for r in subset])
        dacc = np.array([r["dACC_pp"] for r in subset])
        dauc = np.array([r["dAUROC_pp"] for r in subset])
        rep = np.array([abs(r["replay_dH_pp"]) for r in subset])
        pb = np.array([r["P_harm_boot"] for r in subset])
        boot = [dh[rng.randint(0, len(dh), len(dh))].mean() for _ in range(BOOT_STEPS)]
        return {
            "n_steps": len(subset), "harmful_steps": int(y.sum()), "harmful_fraction": float(y.mean()),
            "mean_dH_pp": float(dh.mean()), "mean_dH_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "mean_dACC_pp": float(dacc.mean()), "mean_dAUROC_pp": float(dauc.mean()),
            "steps_confident_harm_Pboot>=0.9": int((pb >= 0.9).sum()),
            "steps_confident_help_Pboot<=0.1": int((pb <= 0.1).sum()),
            "replay_max_abs_dH_pp": float(rep.max()), "replay_nonzero_steps": int((rep > 0).sum()),
            "mean_update_norm": float(np.mean([r["update_norm"] for r in subset])),
            "mean_cos_d0_negg": float(np.nanmean([r["cos_d0_negg"] for r in subset])),
        }

    def predictor_table(subset, pooled):
        y = np.array([r["harmful"] for r in subset])
        table = {}
        for sig in SIGNALS:
            if sig == "random":
                s = np.random.RandomState(SEED).rand(len(subset))
            elif sig == "neg_cos_d0_negg":
                s = -np.array([r["cos_d0_negg"] for r in subset])
            elif sig == "neg_accept_u":
                s = -np.array([r["pseudo_id_u"] for r in subset])
            elif sig == "neg_accept_h_skip":
                s = -np.array([r["accept_h_skip"] for r in subset])
            else:
                s = np.array([r[sig] for r in subset], dtype=float)
            a = auroc(y, s)
            entry = {"auroc": a}
            if pooled:
                boot = []
                for _ in range(BOOT_STEPS):
                    i = rng.randint(0, len(y), len(y))
                    v = auroc(y[i], s[i])
                    if math.isfinite(v):
                        boot.append(v)
                perm = [auroc(rng.permutation(y), s) for _ in range(PERM)]
                perm = [v for v in perm if math.isfinite(v)]
                entry.update({
                    "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                    "perm_p_one_sided": float(np.mean([v >= a for v in perm])) if perm else float("nan"),
                })
            table[sig] = entry
        return table

    for stream in STREAMS:
        sub = [r for r in scored if r["stream"] == stream]
        out["per_stream"][stream] = {"summary": summary(sub), "predictors": predictor_table(sub, pooled=False)}
    out["pooled"]["summary"] = summary(scored)
    pooled = predictor_table(scored, pooled=True)
    for sig, entry in pooled.items():
        entry["both_streams_auroc_gt_0.5"] = all(
            (out["per_stream"][s]["predictors"][sig]["auroc"] or 0) > 0.5 for s in STREAMS)
        entry["predictable"] = bool(
            math.isfinite(entry["auroc"]) and entry["auroc"] >= PRED_AUROC
            and entry["ci95"][0] > 0.5 and entry["perm_p_one_sided"] < 0.05
            and entry["both_streams_auroc_gt_0.5"])
    out["pooled"]["predictors"] = pooled
    frequent = out["pooled"]["summary"]["harmful_fraction"] >= FREQUENT_FRACTION
    predictable = [s for s, e in pooled.items() if e["predictable"] and s != "random"]
    out["decision"] = {
        "frequent": bool(frequent), "predictable_signals": predictable,
        "verdict": "SPECIFY_ONE_MECHANISM" if (frequent and predictable) else "STOP",
    }
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    from octta_data import load_eval_with_ood  # noqa: E402

    all_rows, metas = [], []
    for stream in STREAMS:
        install_target_transform("P1")
        cfg, _ = load_native_config(stream, "P1", OUT / "runtime_config" / stream, DATA_ROOT, False)
        loader = load_eval_with_ood(cfg, 5, CORRUPTION)
        it = iter(loader)
        batches = [next(it) for _ in range(1 + 2 * STEPS)]
        del it, loader
        t0 = time.perf_counter()
        rows, meta = run_stream(stream, batches)
        meta["runtime_s"] = time.perf_counter() - t0
        all_rows.extend(rows)
        metas.append(meta)

    fields = sorted({k for r in all_rows for k in r}, key=lambda k: (k not in ("stream", "step", "status"), k))
    with open(OUT / "UPDATE_UTILITY.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    analysis = analyse(all_rows)
    (OUT / "UPDATE_UTILITY_ANALYSIS.json").write_text(
        json.dumps({"analysis": analysis, "streams": metas, "constants": {
            "steps_per_stream": STEPS, "bootstrap_inner": BOOT, "bootstrap_steps": BOOT_STEPS,
            "perm": PERM, "frequent_fraction": FREQUENT_FRACTION, "pred_auroc": PRED_AUROC,
            "signals": SIGNALS}}, indent=2, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else str(o)),
        encoding="utf-8")
    print(json.dumps(analysis["decision"], indent=2), flush=True)
    print(json.dumps(analysis["pooled"]["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

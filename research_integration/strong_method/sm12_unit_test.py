"""CPU unit test of the SM12 ML-late loss path (PROTOCOL_SM12_MLLATE.md, harness gates T1/T2) against the native DOCO loss.

Pinned ViT-B augreg2 weights, imagenet/method/vpt.PromptViT (8 prompts), native doco.forward_and_adapt, patched by
run_sm12.install exactly as in the harness. Real per-layer source statistics (E:/DOCO_SM/src_stats_ml.pt). Checks:
  M0 generation: run_sm12.py == make_run_sm12 output of the current run_sm11.py (no hand edits).
  M1 (T1) layer set {12}: 3 refine steps (persistent AdamW, lr x 6.5) bitwise equal to arm PO_LR with the native loss:
     outputs, losses, prompt gradients, prompts, AdamW state.
  M2 (T2) the per-layer loop's final features == PromptViT.forward_features (bitwise) and its CLS list == the native
     layers_cls_features_with_prompts (max abs diff reported, must be 0).
  M3 PO_LR_MLL3 loss == mean of the three hand-computed layer terms (10, 11, 12) + 0.5 L_reg, and the prompt gradient
     equals autograd of that hand loss; with NaN source stats on layers 1-9 and 11 (MLL2 check) the excluded layers
     cannot leak into the loss (finite loss / gradient).
  M4 learning rates: MLL arms bootstrap lr 0.1 (native), refine 0.1 x 6.5; bootstrap call == native (bitwise).
  M5 ML (all 12 layers) in run_sm12 == ML in run_sm11 (bitwise outputs and prompts after one refine step).
  CUDA_VISIBLE_DEVICES=-1 <doco python> -B -m research_integration.strong_method.sm12_unit_test
"""
from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import torch

torch.Tensor.cuda = lambda self, *a, **k: self   # CPU-only: the native loss creates one scalar with .cuda()

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "imagenet"))
CKPT = REPO / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
               "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")
SRC_ML = Path(__import__("os").environ.get("SM12_SRC_ML", "E:/DOCO_SM/src_stats_ml.pt"))   # 5080: $VRDD_WORK_ROOT/DOCO_SM/...
CKPT = Path(__import__("os").environ.get("SM12_CKPT", str(CKPT)))


class Fake:
    pass


def main():
    if torch.cuda.is_available():
        raise SystemExit("run with CUDA_VISIBLE_DEVICES=-1 (CPU-only test)")
    import timm
    from safetensors.torch import load_file
    import method.doco as doco
    from method.vpt import PromptViT
    from research_integration.strong_method import make_run_sm12 as GEN
    from research_integration.strong_method import run_sm11 as S11
    from research_integration.strong_method import run_sm12 as S

    Fake.__module__ = doco.__name__
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    vit = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    vit.load_state_dict(load_file(str(CKPT)))
    for p in vit.parameters():
        p.requires_grad_(False)
    base = PromptViT(vit, 8)
    src_ml = torch.load(SRC_ML, map_location="cpu", weights_only=False)
    src = (src_ml["std"][-1].clone() + 0.05, src_ml["mean"][-1].clone())   # layer-12 target (native role)
    xs = [torch.randn(6, 3, 224, 224) for _ in range(3)]
    native_fa = doco.forward_and_adapt
    res = {"src_stats_ml_sha256": hashlib.sha256(SRC_ML.read_bytes()).hexdigest()}

    def fresh():
        pv = copy.deepcopy(base)
        m = Fake(); m.model = pv; m.lr = 0.1; m.adapted_prompt_stats = None
        return pv, m

    def patched(S_, m, arm, po, sml):
        doco.forward_and_adapt = native_fa
        log = S_.install(m, arm, po, sml)
        fa = doco.forward_and_adapt
        doco.forward_and_adapt = native_fa
        return fa, log

    def step(fa, pv, m, po, x):
        """One harness-style call: DOCO re-creates the optimizer, the harness harvests the AdamW state afterwards."""
        with torch.no_grad():
            raw = pv.forward_raw_features(x)[:, 0]
        pv.prompts.requires_grad_(True)
        opt = m._build_prompt_optimizer()
        g = {}
        orig = opt.step

        def rec(*a, **k):
            g["g"] = pv.prompts.grad.detach().clone(); return orig(*a, **k)
        opt.step = rec
        out, loss, bm, bs = fa(x, pv, opt, src, raw, 0.5)
        po.harvest()
        return out.detach(), float(loss), g["g"], opt.param_groups[0]["lr"]

    try:
        # M0 generation
        old = S.__file__
        s = Path(S11.__file__).read_text(encoding="utf-8")
        for a, b in GEN.REPL:
            s = s.replace(a, b)
        res["M0"] = s == Path(old).read_text(encoding="utf-8")

        # M1 layer set {12} == PO_LR (native loss), 3 refine steps
        S.MLL["PO_LR_MLLT12"] = (12,)
        pa, ma = fresh(); pb, mb = fresh()
        for pv, m in ((pa, ma), (pb, mb)):
            m.adapted_prompt_stats = [None, None, pv.prompts.detach().clone()]   # refine mode
        poa, pob = S.PersistentAdamW(), S.PersistentAdamW()
        fa_t, log_t = patched(S, ma, "PO_LR_MLLT12", poa, src_ml)
        fa_r, _ = patched(S, mb, "PO_LR", pob, None)
        ok = True; det = []
        for x in xs:
            oa, la, ga, lra = step(fa_t, pa, ma, poa, x)
            ob, lb, gb, lrb = step(fa_r, pb, mb, pob, x)
            same = (torch.equal(oa, ob) and la == lb and torch.equal(ga, gb) and lra == lrb
                    and torch.equal(pa.prompts.detach(), pb.prompts.detach()))
            det.append({"loss": la, "max_out_diff": float((oa - ob).abs().max()), "max_grad_diff": float((ga - gb).abs().max())})
            ok &= same
        ok &= all(torch.equal(poa.state[k], pob.state[k]) if torch.is_tensor(poa.state[k]) else poa.state[k] == pob.state[k]
                  for k in poa.state)
        res["M1"] = bool(ok) and log_t["layers"] == (12,)
        res["M1_detail"] = det
        del S.MLL["PO_LR_MLLT12"]

        # M2 forward equivalence of the per-layer loop
        pv, _ = fresh()
        x = xs[0]
        with torch.no_grad():
            v = pv.vit
            h = v.norm_pre(pv.prompt_injection(v._pos_embed(v.patch_embed(x))))
            cls = []
            for i, blk in enumerate(v.blocks):
                h = blk(h)
                if i < len(v.blocks) - 1:
                    cls.append(v.blocks[i + 1].norm1(h[:, 0]))
            f = v.norm(h)
            cls.append(f[:, 0])
            ref = pv.forward_features(x)
            lc = pv.layers_cls_features_with_prompts(x)
        lcd = float((torch.cat(cls, 1) - lc.reshape(lc.shape[0], -1)).abs().max()) if lc.numel() == torch.cat(cls, 1).numel() else None
        res["M2"] = bool(torch.equal(f, ref)) and lcd == 0.0
        res["M2_detail"] = {"features_max_diff": float((f - ref).abs().max()), "layers_cls_max_diff": lcd,
                            "layers_cls_shape": list(lc.shape)}

        # M3 MLL3 loss / gradient vs hand computation; excluded layers cannot leak
        pv, m = fresh(); m.adapted_prompt_stats = [None, None, pv.prompts.detach().clone()]
        po = S.PersistentAdamW()
        fa, log = patched(S, m, "PO_LR_MLL3", po, src_ml)
        probe = copy.deepcopy(pv); probe.prompts.requires_grad_(True)
        with torch.no_grad():
            raw = pv.forward_raw_features(x)[:, 0]
        v = probe.vit
        h = v.norm_pre(probe.prompt_injection(v._pos_embed(v.patch_embed(x))))
        cl = []
        for i, blk in enumerate(v.blocks):
            h = blk(h)
            if i < 11:
                cl.append(v.blocks[i + 1].norm1(h[:, 0]))
        ff = v.norm(h); cl.append(ff[:, 0])
        terms = []
        for L in (10, 11, 12):
            sd, mu = torch.std_mean(cl[L - 1], dim=0)
            ss, ms = (src if L == 12 else (src_ml["std"][L - 1], src_ml["mean"][L - 1]))
            terms.append(torch.norm(sd - ss, p=2) + torch.norm(mu - ms, p=2))
        hand = torch.stack(terms).mean() + 0.5 * torch.norm(doco.pairwise_cosine_matrix(ff[:, 0]) - doco.pairwise_cosine_matrix(raw), p="fro")
        hand.backward()
        out, loss, gg, lr = step(fa, pv, m, po, x)
        res["M3_loss"] = abs(loss - float(hand)) < 1e-4 and torch.allclose(gg, probe.prompts.grad, atol=1e-6, rtol=1e-5) \
            and log["layers"] == (10, 11, 12) and len(log["loss_terms"].split(";")) == 3
        res["M3_detail"] = {"loss": loss, "hand": float(hand), "grad_max_diff": float((gg - probe.prompts.grad).abs().max()),
                            "terms": log["loss_terms"]}
        bad = {"mean": src_ml["mean"].clone(), "std": src_ml["std"].clone(), "n": src_ml["n"]}
        bad["mean"][:9] = float("nan"); bad["std"][:9] = float("nan")
        for arm, nan_rows in (("PO_LR_MLL3", ()), ("PO_LR_MLL2", (9,))):
            b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bad.items()}
            for r in nan_rows:
                b2["mean"][r] = float("nan"); b2["std"][r] = float("nan")
            pv, m = fresh(); m.adapted_prompt_stats = [None, None, pv.prompts.detach().clone()]
            po = S.PersistentAdamW()
            fa, _ = patched(S, m, arm, po, b2)
            _, lo, g2, _ = step(fa, pv, m, po, x)
            res[f"M3_noleak_{arm}"] = bool(torch.isfinite(torch.tensor(lo)) and torch.isfinite(g2).all())

        # M4 learning rates + bootstrap native
        for arm in ("PO_LR_MLL3", "PO_LR_MLL2"):
            pv, m = fresh(); pr, mr = fresh()
            po = S.PersistentAdamW()
            fa, _ = patched(S, m, arm, po, src_ml)
            o1, l1, g1, lr_boot = step(fa, pv, m, po, x)
            with torch.no_grad():
                raw = pr.forward_raw_features(x)[:, 0]
            pr.prompts.requires_grad_(True)
            o2, l2, _, _ = native_fa(x, pr, torch.optim.AdamW([pr.prompts], lr=0.1), src, raw, 0.5)
            boot_same = torch.equal(o1, o2.detach()) and torch.equal(pv.prompts.detach(), pr.prompts.detach())
            m.adapted_prompt_stats = [None, None, pv.prompts.detach().clone()]
            _, _, _, lr_ref = step(fa, pv, m, po, x)
            res[f"M4_{arm}"] = bool(boot_same) and lr_boot == 0.1 and abs(lr_ref - 0.1 * S.PO_LR_SCALE) < 1e-12

        # M5 ML unchanged between run_sm11 and run_sm12
        outs = []
        for S_ in (S11, S):
            pv, m = fresh(); m.adapted_prompt_stats = [None, None, pv.prompts.detach().clone()]
            po = S_.PersistentAdamW()
            fa, _ = patched(S_, m, "ML", po, src_ml)
            m._build_prompt_optimizer = lambda pv=pv: torch.optim.AdamW([pv.prompts], lr=0.1)
            o, l, g, _ = step(fa, pv, m, po, x)
            outs.append((o, l, pv.prompts.detach().clone()))
        res["M5"] = torch.equal(outs[0][0], outs[1][0]) and outs[0][1] == outs[1][1] and torch.equal(outs[0][2], outs[1][2])
    finally:
        doco.forward_and_adapt = native_fa
    ok = all(v for k, v in res.items() if k.startswith("M") and "detail" not in k)
    for k, v in res.items():
        print(k, v)
    print("ALL PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

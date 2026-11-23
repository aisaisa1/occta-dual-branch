"""CPU unit test of the SM11 LN machinery (PROTOCOL_SM11.md) against the native DOCO loss. No GPU.

Pinned ViT-B augreg2 weights, imagenet/method/vpt.PromptViT (8 prompts), native imagenet/method/doco.forward_and_adapt
patched by run_sm11.install (arm PO_LR_LN3) exactly as in the harness. Checks:
  U1 SAR LN set = 36 tensors, blocks 0-8 norm1/norm2 weight+bias, none of blocks 9-11 / final norm.
  U2 bootstrap call (adapted_prompt_stats None): LN unchanged bitwise, no LN grad left, prompts move.
  U3 bootstrap call output == native forward_and_adapt on an identical copy (bitwise).
  U4 refine call: LN moves (drift > 0) by exactly one SGD step of the joint-backward LN gradient; prompt grad equals
     the native prompt grad under the same (adapted-LN) forward.
  U5 forward_raw_features uses the original LN (== unadapted model, bitwise) and leaves adapted LN in place.
  U6 original() context: model state == initial inside, adapted values restored after (bitwise).
  U7 state round trip: a fresh LNAdapter loaded from state() reproduces values and momentum; next step identical.
  CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.strong_method.sm11_unit_test
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

torch.Tensor.cuda = lambda self, *a, **k: self   # CPU-only: the native loss creates one scalar with .cuda()

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "imagenet"))
CKPT = REPO / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
               "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")


def main():
    if torch.cuda.is_available():
        raise SystemExit("run with CUDA_VISIBLE_DEVICES=-1 (CPU-only test)")
    import timm
    from safetensors.torch import load_file
    import method.doco as doco
    from method.vpt import PromptViT
    from research_integration.strong_method import run_sm11 as S

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    vit = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    vit.load_state_dict(load_file(str(CKPT)))
    for p in vit.parameters():
        p.requires_grad_(False)
    pv = PromptViT(vit, 8)
    ref = copy.deepcopy(pv)
    x = torch.randn(4, 3, 224, 224)
    src = (torch.rand(768) + 0.5, torch.randn(768) * 0.1)
    res = {}

    class Fake:
        pass
    Fake.__module__ = doco.__name__
    m = Fake(); m.model = pv; m.lr = 0.1; m.adapted_prompt_stats = None
    native_fa = doco.forward_and_adapt
    po = S.PersistentAdamW()
    log = S.install(m, "PO_LR_LN3", po, None)
    ln = S.LNAdapter(pv.vit, S.LN_LR["PO_LR_LN3"])
    S.install_ln(m, ln)
    try:
        names = ln.names
        res["U1"] = (len(names) == 36 and all(n.split(".")[1] in {str(i) for i in range(9)} for n in names)
                     and {n.split(".")[2] for n in names} == {"norm1", "norm2"})
        # U2/U3 bootstrap
        with torch.no_grad():
            raw = pv.forward_raw_features(x)[:, 0]
        pv.prompts.requires_grad_(True)
        opt = m._build_prompt_optimizer()
        p0 = pv.prompts.detach().clone()
        out, loss, _, _ = doco.forward_and_adapt(x, pv, opt, src, raw, 0.5)
        ref.prompts.requires_grad_(True)
        opt_r = torch.optim.AdamW([ref.prompts], lr=0.1)
        with torch.no_grad():
            raw_r = ref.forward_raw_features(x)[:, 0]
        out_r, _, _, _ = native_fa(x, ref, opt_r, src, raw_r, 0.5)
        res["U2"] = ln.drift() == 0.0 and all(p.grad is None for p in ln.params) and not torch.equal(p0, pv.prompts.detach())
        res["U3"] = bool(torch.equal(out, out_r)) and bool(torch.equal(pv.prompts.detach(), ref.prompts.detach()))
        # U4 refine
        m.adapted_prompt_stats = [None, None, pv.prompts.detach().clone()]
        with torch.no_grad():
            raw = pv.forward_raw_features(x)[:, 0]
        probe = copy.deepcopy(pv)  # same state, compute expected grads by hand
        for p in probe.vit.parameters():
            p.requires_grad_(False)
        lnp, _ = S.sar_ln_params(probe.vit)
        for p in lnp:
            p.requires_grad_(True)
        probe.prompts.requires_grad_(True)
        f = probe.forward_features(x)[:, 0]
        sd, mu = torch.std_mean(f, dim=0)
        lo = torch.norm(sd - src[0]) + torch.norm(mu - src[1]) + 0.5 * torch.norm(
            doco.pairwise_cosine_matrix(f) - doco.pairwise_cosine_matrix(raw), p="fro")
        lo.backward()
        exp_ln = [p.detach() - 1e-3 * p.grad for p in lnp]  # first SGD step with momentum = plain step
        pv.prompts = torch.nn.Parameter(pv.prompts.detach().clone()); pv.prompts.requires_grad_(True)
        opt = m._build_prompt_optimizer()
        gp = {}
        orig_step = opt.step

        def rec_step(*a, **k):
            gp["g"] = pv.prompts.grad.detach().clone(); return orig_step(*a, **k)
        opt.step = rec_step
        doco.forward_and_adapt(x, pv, opt, src, raw, 0.5)
        res["U4"] = (ln.drift() > 0 and ln.steps == 1 and all(torch.allclose(p.detach(), e, atol=1e-7, rtol=0) for p, e in zip(ln.params, exp_ln))
                     and torch.allclose(gp["g"], probe.prompts.grad, atol=1e-6, rtol=1e-5) and log["calls"] == 2)
        res["U4_detail"] = {"ln_drift": ln.drift(), "max_ln_err": max(float((p.detach() - e).abs().max()) for p, e in zip(ln.params, exp_ln)),
                            "prompt_grad_err": float((gp["g"] - probe.prompts.grad).abs().max())}
        # U5 raw features with original LN
        cur = [p.detach().clone() for p in ln.params]
        with torch.no_grad():
            r1 = pv.forward_raw_features(x)
            r0 = ref.forward_raw_features(x)
        res["U5"] = bool(torch.equal(r1, r0)) and all(torch.equal(a, p.detach()) for a, p in zip(cur, ln.params))
        # U6 original() == initial state
        init_sd = ref.vit.state_dict()
        with ln.original():
            inside = all(torch.equal(v, init_sd[k]) for k, v in pv.vit.state_dict().items())
        res["U6"] = inside and all(torch.equal(a, p.detach()) for a, p in zip(cur, ln.params))
        # U7 round trip
        st = ln.state()
        pv2 = copy.deepcopy(ref)
        ln2 = S.LNAdapter(pv2.vit, ln.lr, st)
        same = all(torch.equal(a.detach(), b.detach()) for a, b in zip(ln.params, ln2.params))
        same_m = all(torch.equal(ln.opt.state[a]["momentum_buffer"], ln2.opt.state[b]["momentum_buffer"]) for a, b in zip(ln.params, ln2.params))
        g = [torch.randn_like(p) for p in ln.params]
        for L in (ln, ln2):
            L.set_trainable(True)
            for p, gg in zip(L.params, g):
                p.grad = gg.clone()
            L.step()
        res["U7"] = same and same_m and all(torch.equal(a.detach(), b.detach()) for a, b in zip(ln.params, ln2.params))
    finally:
        doco.forward_and_adapt = native_fa
    ok = all(v for k, v in res.items() if not k.endswith("detail"))
    for k, v in res.items():
        print(k, v)
    print("ALL PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

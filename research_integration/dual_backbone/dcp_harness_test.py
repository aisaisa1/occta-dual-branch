"""CPU tests of the DCP harness pieces (dcp.py) with the pinned ViT-B and the native DOCO loss. Run with CUDA_VISIBLE_DEVICES=-1.
  T5 per-sample forward: swapping two images together with their tokens swaps their outputs; changing the tokens of one image
     changes only that image's output (alignment / no cross-sample leakage through the read-out).
  T6 multi-parameter optimizer, step 1 (wo0): prompts updated exactly as a prompt-only AdamW; W_o moves; q/k/v/g unchanged.
     Step 2: q/k/v receive gradient once W_o != 0.
  T7 state round trip and domain switch: 2 steps, save prompts + prompt-AdamW state + read-out + read-out AdamW state to a
     file, rebuild everything from the file in a fresh model, step 3 == uninterrupted step 3 (bitwise).
  T8 token routing on a stand-in object that calls the DOCO method names in DOCO.forward's order: routing and bootstrap get
     no tokens; refine / id-inference get tokens[id_mask]; ood-inference tokens[~id_mask]; shuffled and cls modes.
  T9 frozen read-out: requires_grad False, no read-out state change over steps.
  python -B -m research_integration.dual_backbone.dcp_harness_test
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

import torch

torch.Tensor.cuda = lambda self, *a, **k: self   # CPU-only: the native loss creates one scalar with .cuda()
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "imagenet"))
from research_integration.dual_backbone import dcp as D  # noqa: E402

CKPT = REPO / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
               "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")


def main():
    if torch.cuda.is_available():
        raise SystemExit("run with CUDA_VISIBLE_DEVICES=-1")
    import timm
    from safetensors.torch import load_file
    import method.doco as doco
    from method.vpt import PromptViT
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    vit = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    vit.load_state_dict(load_file(str(CKPT)))
    base = PromptViT(vit, 8).eval()
    for p in base.vit.parameters():
        p.requires_grad_(False)                      # DOCO trains prompts only
    x = torch.randn(4, 3, 224, 224)
    tok = torch.randn(4, 256, 1024)
    src = (torch.rand(768) + 0.5, torch.randn(768) * 0.1)
    with torch.no_grad():
        raw = base.forward_raw_features(x)[:, 0]
    R = {}

    def fresh(init="wo0", seed=1):
        m = copy.deepcopy(base)
        torch.manual_seed(seed)
        ro = D.DCPReadout(init=init)
        D.install(m, ro)
        return m, ro

    # T5 per-sample alignment with a non-zero read-out
    m, ro = fresh()
    with torch.no_grad():
        torch.nn.init.normal_(ro.o.weight, std=0.02)
        m._dcp_tokens = tok
        y = m(x)
        perm = torch.tensor([1, 0, 2, 3])
        m._dcp_tokens = tok[perm]
        yp = m(x[perm])
        tok2 = tok.clone(); tok2[2] = torch.randn(256, 1024)
        m._dcp_tokens = tok2
        y2 = m(x)
    R["T5_swap_equivariant"] = bool(torch.allclose(yp, y[perm], atol=1e-5))
    R["T5_only_changed_sample_moves"] = bool(torch.allclose(y2[[0, 1, 3]], y[[0, 1, 3]], atol=1e-6) and not torch.allclose(y2[2], y[2], atol=1e-4))

    def make_opt(m, ro, frozen=False, lr_u=1e-4):
        dopt = D.DCPOptimizer(ro, lr_u, frozen)
        po = {"opt": None}

        def build(lr_p=0.65):
            po["opt"] = torch.optim.AdamW([m.prompts], lr=lr_p)
            return dopt.bind(po["opt"], bootstrap=False)
        return dopt, po, build

    def steps(m, ro, n, dopt, build, carry_state=None):
        outs = []
        for i in range(n):
            opt = build()
            if carry_state is not None and carry_state.get("p") is not None:
                opt.opt_p.state[m.prompts] = {k: v.clone() if torch.is_tensor(v) else v for k, v in carry_state["p"].items()}
            m._dcp_tokens = tok
            out, loss, _, _ = doco.forward_and_adapt(x, m, opt, src, raw, 0.5)
            m._dcp_tokens = None
            carry_state["p"] = {k: v.clone() if torch.is_tensor(v) else v for k, v in opt.opt_p.state[m.prompts].items()}
            outs.append(out.detach().clone())
        return outs

    # T6 step-1 behaviour vs a prompt-only AdamW (native forward, no read-out)
    nat = copy.deepcopy(base)
    p_opt = torch.optim.AdamW([nat.prompts], lr=0.65)
    doco.forward_and_adapt(x, nat, p_opt, src, raw, 0.5)
    m, ro = fresh()
    before = {k: v.clone() for k, v in ro.state_dict().items()}
    dopt, po, build = make_opt(m, ro)
    cs = {"p": None}
    steps(m, ro, 1, dopt, build, cs)
    after = ro.state_dict()
    R["T6_prompts_equal_prompt_only_adamw_step1"] = bool(torch.equal(m.prompts.detach(), nat.prompts.detach()))
    R["T6_step1_grads"] = {k: round(v, 6) for k, v in dopt.last_grads.items()}
    R["T6_Wo_moved"] = not torch.equal(before["o.weight"], after["o.weight"])
    R["T6_qkv_g_unchanged_step1"] = all(torch.equal(before[k], after[k]) for k in ("q.weight", "k.weight", "v.weight", "g"))
    steps(m, ro, 1, dopt, build, cs)
    R["T6_step2_grads"] = {k: round(v, 6) for k, v in dopt.last_grads.items()}

    # T7 state round trip through a file (domain switch)
    m1, ro1 = fresh(seed=3)
    d1, _, b1 = make_opt(m1, ro1)
    c1 = {"p": None}
    ref = steps(m1, ro1, 3, d1, b1, c1)
    m2, ro2 = fresh(seed=3)
    d2, _, b2 = make_opt(m2, ro2)
    c2 = {"p": None}
    steps(m2, ro2, 2, d2, b2, c2)
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "dcp_state.pt"
        torch.save({"prompts": m2.prompts.detach().cpu().clone(), "po": c2["p"], "dcp": d2.state()}, f)
        st = torch.load(f, weights_only=False)
    m3, ro3 = fresh(seed=99)                          # different init: everything must come from the file
    with torch.no_grad():
        m3.prompts.copy_(st["prompts"])
    d3, _, b3 = make_opt(m3, ro3)
    d3.load(st["dcp"], "cpu")
    c3 = {"p": st["po"]}
    out3 = steps(m3, ro3, 1, d3, b3, c3)
    R["T7_roundtrip_step3_bitwise"] = bool(torch.equal(out3[0], ref[2]))
    R["T7_readout_equal_after"] = all(torch.equal(a, b) for a, b in zip(ro1.state_dict().values(), ro3.state_dict().values()))

    # T8 token routing on a stand-in object (DOCO.forward call order)
    class Stand:
        def __init__(self, model):
            self.model, self.seen = model, {}

        def _split_batch(self, x_, admission_fn=None):
            self._compute_routing_features(x_)
            mask = torch.tensor([True, False, True, True])
            return {"id_mask": mask, "x_id": x_[mask], "x_ood": x_[~mask]}

        def _compute_routing_features(self, x_):
            self.seen["routing"] = self.model._dcp_tokens

        def _refine_existing_prompt(self, x_id, *a):
            self.seen["refine"] = self.model._dcp_tokens
            return self.model.forward_features(x_id)

        def _bootstrap_new_prompt(self, x_id, *a):
            self.seen["bootstrap"] = self.model._dcp_tokens

        def _infer_id_without_adaptation(self, x_id):
            self.seen["infer_id"] = self.model._dcp_tokens

        def _infer_ood(self, x_ood):
            self.seen["ood"] = self.model._dcp_tokens
            return self.model.forward_features(x_ood)

        def forward(self, x_):
            info = self._split_batch(x_)
            self._refine_existing_prompt(info["x_id"])
            self._bootstrap_new_prompt(info["x_id"])
            self._infer_id_without_adaptation(info["x_id"])
            self._infer_ood(info["x_ood"])
    m, ro = fresh()
    s = Stand(m)
    ctx = D.install_token_routing(s, {})
    ctx["tokens"] = tok
    with torch.no_grad():
        s.forward(x)
    mask = torch.tensor([True, False, True, True])
    R["T8_routing_none"] = s.seen["routing"] is None
    R["T8_bootstrap_none"] = s.seen["bootstrap"] is None
    R["T8_refine_tokens_idmask"] = bool(torch.equal(s.seen["refine"], tok[mask]))
    R["T8_infer_id_tokens_idmask"] = bool(torch.equal(s.seen["infer_id"], tok[mask]))
    R["T8_ood_tokens_complement"] = bool(torch.equal(s.seen["ood"], tok[~mask]))
    R["T8_tokens_cleared_after"] = m._dcp_tokens is None
    sh = D.select_tokens(tok, "shuffled")
    R["T8_shuffled_is_roll"] = bool(torch.equal(sh[1], tok[0]) and torch.equal(sh[0], tok[3]))
    R["T8_cls_shape"] = list(D.select_tokens(tok, "cls", tok[:, :1]).shape)

    # T9 frozen read-out
    m, ro = fresh()
    before = {k: v.clone() for k, v in ro.state_dict().items()}
    dopt, _, build = make_opt(m, ro, frozen=True)
    steps(m, ro, 2, dopt, build, {"p": None})
    R["T9_frozen_no_grad"] = all(not p.requires_grad for p in ro.parameters())
    R["T9_frozen_unchanged"] = all(torch.equal(before[k], v) for k, v in ro.state_dict().items())
    # T10 the read-out is not registered inside PromptViT (state_dict keys and strict reload unchanged)
    m, ro = fresh()
    R["T10_state_dict_keys_unchanged"] = list(m.state_dict().keys()) == list(base.state_dict().keys())
    m.load_state_dict(copy.deepcopy(base.state_dict()), strict=True)
    R["T10_strict_reload_ok"] = True
    # T11 optimizer interface used by DOCO / the runtime boundary state (S1 BLOCKED 2026-11-22: no state_dict)
    m, ro = fresh()
    dopt, po, build = make_opt(m, ro)
    cs = {"p": None}
    steps(m, ro, 2, dopt, build, cs)
    opt = dopt                                             # what model.optimizer is after _build_prompt_optimizer
    sd = copy.deepcopy(opt.state_dict())                   # doco.copy_model_and_optimizer / runtime save_boundary_state
    R["T11_state_dict_is_prompt_optimizer"] = (str(sd) == str(po["opt"].state_dict()))
    with tempfile.TemporaryDirectory() as td:
        torch.save({"optimizer": sd}, Path(td) / "b.pt")
        sd2 = torch.load(Path(td) / "b.pt", weights_only=False)["optimizer"]
    opt2 = build()
    opt2.load_state_dict(sd2)                              # runtime restore at the next domain
    R["T11_load_state_dict_roundtrip"] = (str(opt2.state_dict()) == str(sd))
    R["T11_defaults_param_groups"] = (opt.defaults["lr"] == po["opt"].defaults["lr"]
                                      and opt.param_groups is po["opt"].param_groups)
    print(json.dumps(R, indent=1))
    bad = [k for k, v in R.items() if v is False]
    if bad:
        raise SystemExit(f"FAILED: {bad}")


if __name__ == "__main__":
    main()

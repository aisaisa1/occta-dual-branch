"""S0 (CPU) unit test of the DCP module against the native DOCO code (AUDIT_DCP.md). No GPU, synthetic DINO tokens.

Uses the pinned ViT-B augreg2 weights, imagenet/method/vpt.PromptViT (8 prompts) and the native
imagenet/method/doco.forward_and_adapt loss (L_stat + beta L_reg, one AdamW step), with an optimizer wrapper that records
the gradients right before step(). Checks:
  T1 forward parity at init (both inits): DCP forward_features == native, bitwise.
  T2 prompt-gradient parity at init: dL/dP of DCP == native, bitwise.
  T3 gradient flow at steps 1-3 for each init: norms of dL/d{P, g, W_q, W_k, W_v, W_o}.
  T4 trajectory parity: DCP with the read-out frozen (no training of U, g) == native over 3 steps, bitwise (S1 analogue).
  python -B -m research_integration.dual_backbone.dcp_unit_test
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

torch.Tensor.cuda = lambda self, *a, **k: self   # CPU-only test: the native loss creates one scalar with .cuda()

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "imagenet"))
from research_integration.dual_backbone import dcp as D  # noqa: E402

CKPT = REPO / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
               "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")


class RecOpt:
    def __init__(self, params, named, lr):
        self.opt = torch.optim.AdamW(params, lr=lr)
        self.named, self.rec = named, []

    def step(self):
        self.rec.append({n: (float(p.grad.norm()) if p.grad is not None else 0.0) for n, p in self.named})
        self.opt.step()

    def zero_grad(self):
        self.opt.zero_grad()


def main():
    import timm
    from safetensors.torch import load_file
    import method.doco as doco
    from method.vpt import PromptViT

    if torch.cuda.is_available():
        raise SystemExit("run with CUDA_VISIBLE_DEVICES=-1 (CPU-only test)")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    vit = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    vit.load_state_dict(load_file(str(CKPT)))
    base = PromptViT(vit, 8).eval()
    x = torch.randn(4, 3, 224, 224)
    tok = torch.randn(4, 256, 1024)
    src = (torch.rand(768) + 0.5, torch.randn(768) * 0.1)
    with torch.no_grad():
        raw = base.forward_raw_features(x)[:, 0]
    res = {}
    dbg = {}

    def run(model, steps, train_readout, lr_p=0.1, lr_u=1e-4):
        named = [("P", model.prompts)]
        groups = [{"params": [model.prompts], "lr": lr_p}]
        ro = getattr(model, "_dcp_readout", None)
        if ro is not None:
            for n, p in ro.named_parameters():
                p.requires_grad_(train_readout)
                named.append((n, p))
            if train_readout:
                groups.append({"params": list(ro.parameters()), "lr": lr_u})
        opt = RecOpt(groups, named, lr_p)
        outs = []
        for _ in range(steps):
            out, loss, _, _ = doco.forward_and_adapt(x, model, opt, src, raw, 0.5)
            outs.append(out.detach().clone())
        return outs, opt.rec

    native = copy.deepcopy(base)
    n_out, n_rec = run(native, 3, False)
    res["native_grad_P"] = [round(r["P"], 6) for r in n_rec]
    def fresh(init):
        # install AFTER deepcopy: the patched prompt_injection is a closure over its own model (deepcopy would keep the old one)
        m = copy.deepcopy(base)
        torch.manual_seed(1)
        D.install(m, D.DCPReadout(init=init))
        m._dcp_tokens = tok
        return m

    for init in ("gate0", "wo0"):
        m = fresh(init)
        with torch.no_grad():
            f_n, f_d = base.forward_features(x), m.forward_features(x)
        r = {"T1_forward_bitwise": bool(torch.equal(f_n, f_d))}
        f_out, f_rec = run(fresh(init), 3, False)             # read-out frozen
        r["T2_prompt_grad_equal_step1"] = f_rec[0]["P"] == n_rec[0]["P"]
        r["T4_trajectory_bitwise_3_steps"] = all(torch.equal(a, b) for a, b in zip(n_out, f_out))
        mt = fresh(init)
        _, t_rec = run(mt, 3, True)                           # read-out trained
        r["T3_grad_norms"] = [{k: round(v, 6) for k, v in s_.items() if k in ("P", "g", "q.weight", "k.weight", "v.weight", "o.weight")}
                              for s_ in t_rec]
        r["offset_norm_after_3_steps"] = mt._dcp_last_offset_norm
        res[init] = r
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

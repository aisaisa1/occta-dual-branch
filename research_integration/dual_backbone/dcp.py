"""DCP (DINO-conditioned prompts) module and prompt-injection patch (DESIGN_INTERACTIVE_DB.md, AUDIT_DCP.md). No upstream change.

PromptViT (imagenet/method/vpt.py) injects ONE shared prompt tensor [1, P, 768] for the whole batch in `prompt_injection`
(the only injection point; used by forward_features and layers_cls_features_with_prompts). DCP replaces it, per call,
by P.expand(B) + U(P, D) with D = the DINOv2 last-block patch tokens of exactly the images in that call ([B, 256, 1024]).
U = gated multi-head cross-attention read-out: queries from the prompts, keys / values from D.
Two parity-safe initialisations:
  "gate0": g (P x 768) = 0, W_* xavier -> offset exactly 0; dL/dg != 0 at step 1, dL/dW = 0 at step 1, then scaled by g.
  "wo0"  : W_o = 0 (weight and bias), g = 1 -> offset exactly 0; dL/dW_o != 0 at step 1 (LoRA / zero-conv style).
When no tokens are set (`_dcp_tokens is None`) the native expand is used unchanged (e.g. routing, if so configured).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DCPReadout(nn.Module):
    def __init__(self, n_prompts=8, d_vit=768, d_dino=1024, d_attn=256, heads=4, init="wo0"):
        super().__init__()
        self.h, self.dh = heads, d_attn // heads
        self.q = nn.Linear(d_vit, d_attn)
        self.k = nn.Linear(d_dino, d_attn)
        self.v = nn.Linear(d_dino, d_attn)
        self.o = nn.Linear(d_attn, d_vit)
        for m in (self.q, self.k, self.v, self.o):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        if init == "gate0":
            self.g = nn.Parameter(torch.zeros(n_prompts, d_vit))
        elif init == "wo0":
            nn.init.zeros_(self.o.weight)
            nn.init.zeros_(self.o.bias)
            self.g = nn.Parameter(torch.ones(n_prompts, d_vit))
        else:
            raise ValueError(init)
        self.init_mode = init

    def forward(self, prompts, tokens):
        """prompts [1, P, dv] (the adapting VRDD prompts), tokens [B, N, dd] -> offsets [B, P, dv]."""
        B, N, _ = tokens.shape
        P = prompts.shape[1]
        q = self.q(prompts).view(1, P, self.h, self.dh).transpose(1, 2).expand(B, -1, -1, -1)   # [B, h, P, dh]
        k = self.k(tokens).view(B, N, self.h, self.dh).transpose(1, 2)                          # [B, h, N, dh]
        v = self.v(tokens).view(B, N, self.h, self.dh).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / self.dh ** 0.5, dim=-1)                    # [B, h, P, N]
        out = (att @ v).transpose(1, 2).reshape(B, P, self.h * self.dh)
        return self.g * self.o(out)


def install(prompt_vit, readout):
    """Patch prompt_vit.prompt_injection; set prompt_vit._dcp_tokens to [B, N, dd] (or None) before each forward."""
    prompt_vit._dcp_tokens = None
    prompt_vit._dcp_readout = readout
    prompt_vit._dcp_last_offset_norm = None

    def prompt_injection(x):
        if prompt_vit.num_prompts <= 0:
            return x
        tok = prompt_vit._dcp_tokens
        base = prompt_vit.prompts.expand(x.shape[0], -1, -1)
        if tok is None:
            p = base
        else:
            if tok.shape[0] != x.shape[0]:
                raise RuntimeError(f"DCP tokens for {tok.shape[0]} images, forward has {x.shape[0]}")
            off = readout(prompt_vit.prompts, tok.to(device=x.device, dtype=x.dtype))
            prompt_vit._dcp_last_offset_norm = float(off.detach().norm(dim=(1, 2)).mean())
            p = base + off
        return torch.cat((x[:, :1, :], p, x[:, 1:, :]), dim=1)

    prompt_vit.prompt_injection = prompt_injection
    return prompt_vit

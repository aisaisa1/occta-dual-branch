"""Official (non-register) DINOv2-B/14 + frozen 1-layer ImageNet head.

The singleton feature token is a classifier-input vector, NOT a CLS token.
This intentionally satisfies the unmodified DOCO feature/head interface.
"""
import math

import torch
from torch import nn


class HeadInterface(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward_head(self, features):
        if features.ndim != 3 or features.shape[1:] != (1, 1536):
            raise ValueError("DOCO head requires [B, 1, 1536] classifier-input features")
        return self.head(features[:, 0])


class PromptDINOv2(nn.Module):
    """Only prompts train; frozen blocks still participate in autograd.

    backbone must implement the OFFICIAL prepare_tokens_with_masks API.
    timm backbones, registers and four-layer heads are deliberately rejected.
    """
    def __init__(self, backbone, head, num_prompts=8):
        super().__init__()
        if backbone.embed_dim != 768 or backbone.patch_size != 14:
            raise ValueError("D0 requires DINOv2-B/14 (embed_dim=768, patch_size=14)")
        if getattr(backbone, "num_register_tokens", 0) != 0:
            raise ValueError("D0 supports the non-register checkpoint only")
        if not callable(getattr(backbone, "prepare_tokens_with_masks", None)):
            raise ValueError("An official DINOv2 backbone is required, not a timm port")
        if not isinstance(head, nn.Linear) or (head.in_features, head.out_features) != (1536, 1000):
            raise ValueError("Expected official 1-layer Linear(1536, 1000) head")
        if head.bias is None or num_prompts != 8:
            raise ValueError("D0 requires the biased official head and exactly 8 prompts")
        self.vit = HeadInterface(backbone, head)
        self.prompt_dim = 768
        self.num_prompts = num_prompts
        self.vit.requires_grad_(False)
        self.prompts = nn.Parameter(head.weight.new_empty(1, num_prompts, 768))
        bound = math.sqrt(6.0 / (3 * 14 * 14 + 768))
        nn.init.uniform_(self.prompts, -bound, bound)

    @property
    def backbone(self):
        return self.vit.backbone

    @staticmethod
    def pool_head_input(tokens, prompt_count, patch_count):
        """Pool real patches only, excluding inserted prompts and the CLS."""
        if tokens.ndim != 3 or tokens.shape[1:] != (1 + prompt_count + patch_count, 768):
            raise ValueError("Unexpected token layout; cannot identify real patch tokens")
        if patch_count < 1:
            raise ValueError("At least one real patch is required")
        patches = tokens[:, 1 + prompt_count:]
        return torch.cat((tokens[:, 0], patches.mean(dim=1)), dim=1).unsqueeze(1)

    def _features(self, x, prompted):
        if x.ndim != 4 or x.shape[1:] != (3, 224, 224):
            raise ValueError("D0 requires normalized RGB [B, 3, 224, 224]")
        # Official preparation adds interpolated CLS/patch positional embeddings.
        tokens = self.backbone.prepare_tokens_with_masks(x)
        if tokens.shape[1:] != (257, 768):
            raise ValueError("Expected 1 CLS + 256 real patches, with no registers")
        if prompted:
            tokens = torch.cat((tokens[:, :1], self.prompts.expand(x.shape[0], -1, -1),
                                tokens[:, 1:]), dim=1)
        # Do not use no_grad here: gradients must pass through frozen blocks.
        for block in self.backbone.blocks:
            tokens = block(tokens)
        tokens = self.backbone.norm(tokens)
        return self.pool_head_input(tokens, self.num_prompts if prompted else 0, 256)

    def forward_raw_features(self, x):
        return self._features(x, prompted=False)

    def forward_features(self, x):
        return self._features(x, prompted=True)

    def forward(self, x):
        return self.vit.forward_head(self.forward_features(x))

    def forward_source_only(self, x):
        return self.vit.forward_head(self.forward_raw_features(x))

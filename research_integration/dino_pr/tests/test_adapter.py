"""CPU-only contract tests, no real backbone/weights/dataset or network needed."""
import unittest

import torch
from torch import nn

from research_integration.dino_pr.adapter import PromptDINOv2


class MixTokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.01, 0.03, 768))

    def forward(self, x):
        return x + x.mean(dim=1, keepdim=True) * self.scale


class TinyOfficialBackbone(nn.Module):
    """Test double with real B/14 tensor dimensions, cheap token interaction.

    Tests adapter wiring, not pretrained transformer accuracy or sensitivity.
    """
    embed_dim = 768
    patch_size = 14
    num_register_tokens = 0

    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, 768))
        self.blocks = nn.ModuleList([MixTokens()])
        self.norm = nn.LayerNorm(768)

    def prepare_tokens_with_masks(self, x):
        patches = torch.nn.functional.avg_pool2d(x, 14).flatten(2).transpose(1, 2)
        patches = patches.repeat(1, 1, 256)
        return torch.cat((self.cls_token.expand(x.shape[0], -1, -1), patches), dim=1)

    def forward_features(self, x):
        tokens = self.prepare_tokens_with_masks(x)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return {"x_norm_clstoken": tokens[:, 0], "x_norm_patchtokens": tokens[:, 1:]}


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = PromptDINOv2(TinyOfficialBackbone(), nn.Linear(1536, 1000))
        self.x = torch.randn(2, 3, 224, 224, device="cpu")

    def test_head_contract_and_independent_official_raw_reference(self):
        features = self.model.forward_raw_features(self.x)
        self.assertEqual(tuple(features.shape), (2, 1, 1536))
        ref = self.model.backbone.forward_features(self.x)
        vector = torch.cat((ref["x_norm_clstoken"], ref["x_norm_patchtokens"].mean(1)), 1)
        torch.testing.assert_close(features[:, 0], vector, rtol=0, atol=0)
        torch.testing.assert_close(self.model.forward_source_only(self.x),
                                   self.model.vit.head(vector), rtol=0, atol=0)
        self.assertEqual(tuple(self.model(self.x).shape), (2, 1000))
        with self.assertRaises(ValueError):
            self.model.vit.forward_head(features[:, 0])

    def test_prompt_pooling_does_not_average_prompt_or_cls(self):
        tokens = torch.full((2, 265, 768), 3.0)
        tokens[:, 0] = 7
        tokens[:, 1:9] = 1e6  # poison prompt tokens to expose accidental pooling
        pooled = self.model.pool_head_input(tokens, 8, 256)
        torch.testing.assert_close(pooled[:, 0, :768], torch.full((2, 768), 7.0))
        torch.testing.assert_close(pooled[:, 0, 768:], torch.full((2, 768), 3.0))
        with self.assertRaises(ValueError):
            self.model.pool_head_input(tokens[:, :-1], 8, 256)

    def test_prompt_perturbation_changes_prompted_not_raw(self):
        raw = self.model.forward_raw_features(self.x)
        prompted = self.model.forward_features(self.x)
        with torch.no_grad():
            self.model.prompts.add_(torch.linspace(-2, 2, 768))
        torch.testing.assert_close(self.model.forward_raw_features(self.x), raw, rtol=0, atol=0)
        self.assertFalse(torch.equal(self.model.forward_features(self.x), prompted))

    def test_compensation_loss_backpropagates_only_to_prompt(self):
        before = {k: v.clone() for k, v in self.model.vit.state_dict().items()}
        raw = self.model.forward_raw_features(self.x).detach()[:, 0]
        f = self.model.forward_features(self.x)[:, 0]
        std, mean = torch.std_mean(f, dim=0)
        # Same mean/std + pairwise structural objective as native DOCO.
        loss_stat = (std - 0.5).norm() + (mean + 0.3).norm()
        sim = lambda a: torch.nn.functional.cosine_similarity(a[:, None], a[None, :], dim=2)
        loss = loss_stat + 0.5 * (sim(f) - sim(raw)).norm(p="fro")
        old_prompt = self.model.prompts.detach().clone()
        optimizer = torch.optim.AdamW([self.model.prompts], lr=0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.prompts.grad).all())
        self.assertGreater(self.model.prompts.grad.norm().item(), 0)
        self.assertEqual([n for n, p in self.model.named_parameters() if p.requires_grad], ["prompts"])
        self.assertTrue(all(p.grad is None for p in self.model.vit.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(self.model.prompts, old_prompt))
        for name, value in self.model.vit.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_reject_wrong_head_registers_and_resolution(self):
        with self.assertRaises(ValueError):
            PromptDINOv2(TinyOfficialBackbone(), nn.Linear(768, 1000))
        backbone = TinyOfficialBackbone()
        backbone.num_register_tokens = 4
        with self.assertRaises(ValueError):
            PromptDINOv2(backbone, nn.Linear(1536, 1000))
        with self.assertRaises(ValueError):
            self.model(torch.zeros(2, 3, 518, 518))


if __name__ == "__main__":
    unittest.main()

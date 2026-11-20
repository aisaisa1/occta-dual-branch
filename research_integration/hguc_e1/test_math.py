import unittest

import numpy as np
import torch
import torch.nn.functional as F

from .anchors import CLASSES, margin_diagnostic, margin_risk, pair_distance, rivals, source_margin, verify_source_assets


class MarginMathTests(unittest.TestCase):
    def test_gradient_reaches_trainable_prompt(self):
        prompt = torch.tensor([[.03, -.11], [.2, .08]], dtype=torch.float64, requires_grad=True)
        features = torch.tensor([[1., .3, .4], [.2, .7, .1]], dtype=torch.float64)
        matrix = torch.tensor([[.4, .2, .1], [-.2, .1, .5]], dtype=torch.float64)
        correct = F.normalize(torch.tensor([[1., 0., .2], [.2, 1., 0.]], dtype=torch.float64), dim=1)
        rival = F.normalize(torch.tensor([[.3, 1., 0.], [1., 0., 0.]], dtype=torch.float64), dim=1)
        reference = torch.tensor([.3, .2], dtype=torch.float64)

        def objective(p):
            return margin_risk(features + p.mean(0) @ matrix, correct, rival, reference)

        self.assertTrue(torch.autograd.gradcheck(objective, (prompt,), eps=1e-6, atol=1e-5, rtol=1e-4))
        gradient = torch.autograd.grad(objective(prompt), prompt)[0]
        self.assertTrue(torch.isfinite(gradient).all().item())
        self.assertGreater(float(gradient.norm()), 1e-8)

    def test_reference_margin_violation_direction(self):
        correct = torch.tensor([[1., 0.]], dtype=torch.float64)
        rival = torch.tensor([[0., 1.]], dtype=torch.float64)
        source = torch.tensor([[.7, .3]], dtype=torch.float64)
        reference = source_margin(source, correct, rival).detach()
        worse = torch.tensor([[.3, .7]], dtype=torch.float64)
        self.assertGreater(float(margin_risk(worse, correct, rival, reference)),
                           float(margin_risk(source, correct, rival, reference)))
        self.assertEqual(margin_diagnostic(worse, correct, rival, reference)["violations"], 1)

    def test_hook_matches_explicit_stop_gradient_combination(self):
        prompt = torch.tensor([.2, -.4, .5], dtype=torch.float64, requires_grad=True)
        source = (prompt.square()).sum()
        source_grad = torch.autograd.grad(source, prompt)[0].detach()
        native = (prompt * torch.tensor([.3, -.7, .2], dtype=torch.float64)).sum()
        native_grad = torch.autograd.grad(native, prompt, retain_graph=True)[0].detach()
        scale = .25 * native_grad.norm() / source_grad.norm()
        expected = native_grad + scale * source_grad
        prompt.register_hook(lambda gradient: gradient + scale * source_grad)
        native.backward()
        self.assertTrue(torch.allclose(prompt.grad, expected, atol=1e-12))
        self.assertGreater(float(F.cosine_similarity(prompt.grad, native_grad, dim=0)), -1.)

    def test_verified_source_mapping_and_shuffled_negative_control(self):
        assets = verify_source_assets()
        self.assertEqual(assets["raw_features"].shape, (12, 768))
        self.assertEqual(len(set(assets["class_indices"])), 12)
        for arm in ("flat", "hier", "shuffled"):
            self.assertEqual(len(assets["rivals"][arm]), 12)
            self.assertTrue(all(c != j for c, j in zip(CLASSES, assets["rivals"][arm])))
        self.assertTrue(any(a != b for a, b in zip(assets["rivals"]["flat"], assets["rivals"]["hier"])))
        self.assertTrue(any(a != b for a, b in zip(assets["rivals"]["hier"], assets["rivals"]["shuffled"])))


if __name__ == "__main__":
    unittest.main()

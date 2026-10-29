import unittest

import torch

from usac_core import (
    USACConfig,
    adamw_first_step_apply,
    adamw_first_step_direction,
    apply_trust_region,
    build_membership_sets,
    decide,
)


class USACCoreTests(unittest.TestCase):
    def test_nested_sets_and_native_authority_with_duplicates(self):
        scores = torch.tensor([0.0, 1.0, 1.0, 2.0, 3.0, 4.0])
        native = torch.tensor([True, True, True, False, False, False])
        sets = build_membership_sets(scores, 1.0, 3.0, native)
        self.assertTrue(torch.equal(sets.native, native))
        self.assertTrue(torch.all(~sets.strict | sets.native))
        self.assertTrue(torch.all(~sets.native | sets.expanded))
        self.assertTrue(torch.equal(sets.strict, torch.tensor([True, True, True, False, False, False])))
        self.assertTrue(torch.equal(sets.expanded, torch.tensor([True, True, True, True, False, False])))

    def test_degenerate_centers_fall_back_to_native(self):
        scores = torch.tensor([1.0, 1.0, 1.0])
        native = torch.tensor([True, False, True])
        sets = build_membership_sets(scores, 1.0, 1.0, native)
        self.assertTrue(sets.degenerate)
        self.assertTrue(torch.equal(sets.strict, native))
        self.assertTrue(torch.equal(sets.expanded, native))

    def test_exact_fresh_adamw_first_step(self):
        torch.manual_seed(7)
        p = torch.randn(1, 8, 4)
        g = torch.randn_like(p)
        cfg = USACConfig()
        expected = adamw_first_step_apply(p, g, cfg)

        live = torch.nn.Parameter(p.clone())
        opt = torch.optim.AdamW([live], lr=cfg.adam_lr,
                                weight_decay=cfg.adam_weight_decay,
                                eps=cfg.adam_eps)
        live.grad = g.clone()
        opt.step()
        self.assertTrue(torch.allclose(live.detach(), expected, atol=2e-7, rtol=2e-6))
        self.assertTrue(torch.allclose(
            adamw_first_step_direction(g, p, cfg),
            (expected - p) / cfg.adam_lr,
            atol=1e-8, rtol=1e-6))

    def test_decision_requires_transfer_not_agreement(self):
        sizes = {"strict": 3, "native": 5, "expanded": 6}
        transfers = {
            ("native", "native"): 1.0,
            ("native", "strict"): 0.0,
            ("native", "expanded"): -1.0,
            ("strict", "strict"): 1.0,
            ("strict", "native"): 0.1,
        }
        self.assertEqual(decide(0.9, transfers, sizes).action, "ABSTAIN")
        transfers[("native", "expanded")] = 0.0
        self.assertEqual(decide(0.9, transfers, sizes).action, "NATIVE_STEP")

    def test_disagreement_uses_strict_only_when_strict_transfers(self):
        sizes = {"strict": 3, "native": 5, "expanded": 6}
        transfers = {
            ("native", "native"): 1.0,
            ("native", "strict"): -1.0,
            ("native", "expanded"): -1.0,
            ("strict", "strict"): 1.0,
            ("strict", "native"): 0.1,
        }
        self.assertEqual(decide(-0.2, transfers, sizes).action, "STRICT_STEP")
        transfers[("strict", "native")] = -0.1
        self.assertEqual(decide(-0.2, transfers, sizes).action, "ABSTAIN")

    def test_trust_region(self):
        cfg = USACConfig(trust_radius=0.1)
        p = torch.ones(2, 2)
        step, clipped = apply_trust_region(p, torch.full_like(p, 10.0), cfg)
        self.assertTrue(clipped)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(step)), 0.1 * float(torch.linalg.vector_norm(p)), places=6)


if __name__ == "__main__":
    unittest.main()

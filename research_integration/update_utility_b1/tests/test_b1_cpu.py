import csv
import random
import tempfile
import unittest
from collections import deque
from pathlib import Path

import numpy as np
import torch

from research_integration.update_utility_b1.analyze_b1 import (
    bootstrap_mean_ci,
    index_b1,
    index_u1,
    paired_metric_rows,
)
from research_integration.update_utility_b1.run_b1 import (
    capture_runtime_state,
    continuation,
    domain_metrics,
    effective_mask,
    load_checkpoint,
    make_checkpoint,
    prompt_geometry,
    restore_runtime_state,
    save_checkpoint,
)


class TinyDOCO(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
        self.model.prompts = torch.nn.Parameter(torch.tensor([[1.0, 2.0]]))
        self.optimizer = torch.optim.AdamW([self.model.prompts], lr=0.2)
        self.model_state = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        self.optimizer_state = self.optimizer.state_dict()
        self.adapted_prompt_stats = [torch.tensor([1.0]), torch.tensor([2.0]), self.model.prompts.detach().clone()]
        self.train_info = (torch.tensor([3.0]), torch.tensor([4.0]))
        self.ood_scores_pool = deque([3.5, 1.5], maxlen=4)
        self.ema_alpha = 0.9
        self.refine_step = 1
        self.warmup_step = 2
        self.lr = 0.2
        self.reg_beta = 0.5
        self.min_samples_for_adapt = 1
        self.gmm_pool_size = 4


class B1CpuTests(unittest.TestCase):
    def test_masks(self):
        native = torch.tensor([True, False, True, False])
        labels = torch.tensor([5, 8, -1, -1])
        self.assertTrue(torch.equal(effective_mask("B0", native, labels), native))
        self.assertTrue(torch.equal(effective_mask("B2", native, labels), torch.tensor([True, True, True, False])))
        self.assertTrue(torch.equal(effective_mask("B3", native, labels), torch.tensor([True, True, False, False])))
        with self.assertRaises(ValueError):
            effective_mask("bad", native, labels)

    def test_state_checkpoint_round_trip(self):
        random.seed(7); np.random.seed(7); torch.manual_seed(7)
        model = TinyDOCO()
        model.eval(); model.model[0].train()
        state = capture_runtime_state(model)
        checkpoint = make_checkpoint(model, "synthetic", np.arange(12).reshape(3, 4), 1,
                                     {"labels": torch.tensor([1]), "paths": np.asarray(["x"])})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            save_checkpoint(path, checkpoint)
            loaded = load_checkpoint(path)
        model.model.prompts.data.zero_()
        model.ood_scores_pool.clear()
        model.train()
        restore_runtime_state(model, loaded["runtime"])
        self.assertTrue(torch.equal(model.model.prompts, state["current_prompt"]))
        self.assertEqual(list(model.ood_scores_pool), [3.5, 1.5])
        self.assertEqual(model.ood_scores_pool.maxlen, 4)
        self.assertEqual({name: item.training for name, item in model.named_modules()}, state["module_modes"])
        self.assertTrue(torch.equal(torch.get_rng_state(), state["rng"]["torch_cpu"]))
        self.assertTrue(np.array_equal(loaded["loader"]["plan"], np.arange(12).reshape(3, 4)))

    def test_fixed_order_continuation(self):
        plan = np.arange(24).reshape(3, 8)
        self.assertTrue(np.array_equal(continuation(plan, 1), plan[1:]))
        with self.assertRaises(ValueError):
            continuation(plan, 4)

    def test_metrics(self):
        logits = np.asarray([[4.0, 0.0], [0.0, 4.0], [-2.0, -2.0], [-3.0, -3.0]], dtype=np.float32)
        labels = np.asarray([0, 1, -1, -1])
        result = domain_metrics(logits, labels)
        self.assertEqual(result["known_acc"], 1.0)
        self.assertEqual(result["energy_auroc"], 1.0)
        self.assertEqual(result["H_E"], 1.0)

    def test_prompt_geometry(self):
        same = prompt_geometry([1, 0], [1, 0])
        orthogonal = prompt_geometry([1, 0], [0, 1])
        zero = prompt_geometry([0, 0], [0, 0])
        self.assertAlmostEqual(same["distance"], 0.0)
        self.assertAlmostEqual(same["cosine"], 1.0)
        self.assertAlmostEqual(orthogonal["distance"], np.sqrt(2))
        self.assertAlmostEqual(orthogonal["cosine"], 0.0)
        self.assertIsNone(zero["cosine"])

    def test_bootstrap_mean_ci(self):
        low, high = bootstrap_mean_ci([2.0, 2.0, 2.0], seed=3, replicates=100)
        self.assertEqual((low, high), (2.0, 2.0))
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([], replicates=10)

    def test_metric_join(self):
        domains = {"imagenet_c": 15, "laion_c": 6}
        names = {
            "imagenet_c": ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"),
            "laion_c": ("mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"),
        }
        b1, u1 = [], []
        for stream, count in domains.items():
            for domain in names[stream][:count]:
                for arm, value in (("B0", 0.5), ("B2", 0.6), ("B3", 0.4)):
                    b1.append({"stream": stream, "domain": domain, "arm": arm,
                               "known_acc": value, "energy_auroc": value, "H_E": value})
                for arm, value in (("U0", 0.5), ("U1", 0.5), ("U2", 0.55), ("U3", 0.45)):
                    u1.append({"domain": domain, "arm": arm,
                               "known_acc": value, "energy_auroc": value, "H_E": value})
        paired = paired_metric_rows(index_b1(b1), index_u1(u1))
        self.assertEqual(len(paired), 42)
        first = paired[0]
        self.assertAlmostEqual(first["delta_vs_b0_H_E"], 0.1)
        self.assertAlmostEqual(first["prior_delta_vs_u0_H_E"], 0.05)
        self.assertAlmostEqual(first["change_from_prior_deficit_H_E"], 0.05)


if __name__ == "__main__":
    unittest.main()

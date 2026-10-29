import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch import nn

from research_integration.dino_pr.adapter import PromptDINOv2
from research_integration.dino_pr.loading import build_native_doco, load_local_model
from research_integration.dino_pr.source import compute_source_statistics
from .test_adapter import TinyOfficialBackbone
from .test_artifacts_preprocessing import TEMP_ROOT


class NativeContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.model = PromptDINOv2(TinyOfficialBackbone(), nn.Linear(1536, 1000))

    def test_unmodified_native_cosine_kmeans_fifo_and_reset_on_cpu(self):
        doco = build_native_doco(self.model, (torch.ones(1536), torch.zeros(1536)))
        x = torch.randn(4, 3, 224, 224)
        raw, score = doco._compute_routing_features(x)
        expected = torch.nn.functional.cosine_similarity(raw[:, None], self.model.vit.head.weight, dim=2).max(1).values
        torch.testing.assert_close(score, expected, rtol=0, atol=0)
        for step in range(10):
            q = torch.linspace(0, 100, 64) + step / 100
            mask = doco._predict_id_mask(q, torch.device("cpu"))
        self.assertEqual(len(doco.ood_scores_pool), 512)
        km = KMeans(2, random_state=0, n_init=10).fit(np.array(doco.ood_scores_pool).reshape(-1, 1))
        low = km.cluster_centers_[:, 0].argmin()
        np.testing.assert_array_equal(mask.numpy(), km.predict(q.numpy()[:, None]) == low)
        self.assertEqual((doco.warmup_step, doco.refine_step, doco.reg_beta, doco.ema_alpha), (50, 1, 0.5, 0.999))
        doco.reset()
        self.assertEqual(len(doco.ood_scores_pool), 0)
        self.assertIsNone(doco.adapted_prompt_stats)

    def test_source_moments_filter_raw_and_restore_state(self):
        # Make entropy pass without training a head; this is a unit fixture only.
        with torch.no_grad():
            self.model.vit.head.weight.zero_()
            self.model.vit.head.bias.zero_()
            self.model.vit.head.bias[0] = 30
        x = torch.randn(4, 3, 224, 224)
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.model.train()
        moments, meta = compute_source_statistics(self.model, [(x, ["a", "b", "c", "d"])], count=3)
        ref = torch.std_mean(self.model.forward_raw_features(x[:3])[:, 0], dim=0)
        for actual, expected in zip(moments, ref):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(meta["selected_ids"], ["a", "b", "c"])
        self.assertTrue(self.model.training)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        with torch.no_grad():
            self.model.vit.head.bias.zero_()  # uniform: all source examples rejected
        with self.assertRaisesRegex(ValueError, "Only 0/3"):
            compute_source_statistics(self.model, [(x, ["a", "b", "c", "d"])], count=3)

    def test_unverified_artifacts_cannot_reach_hub_loader(self):
        template = Path(__file__).parents[1] / "weights_manifest.template.json"
        with patch("torch.hub.load", side_effect=AssertionError("must not load/download")):
            with self.assertRaises(ValueError):
                load_local_model(template)

    def test_local_builder_never_requests_pretrained_or_remote_hub(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            root = Path(tmp)
            backbone = TinyOfficialBackbone()
            backbone.blocks = nn.ModuleList([backbone.blocks[0]] + [nn.Identity() for _ in range(11)])
            backbone.chunked_blocks = False
            bp, hp = root / "backbone.pth", root / "head.pth"
            torch.save(backbone.state_dict(), bp)
            torch.save(self.model.vit.head.state_dict(), hp)
            # Artifact validation is tested separately; this exercises the construction boundary.
            with patch("research_integration.dino_pr.loading.verify_manifest",
                       return_value=({"source_repository": {"commit": "a" * 40}},
                                     {"backbone": bp, "head": hp}, root, {})), \
                 patch("torch.hub.load", return_value=backbone) as load, \
                 patch("research_integration.dino_pr.loading.inspect.getfile",
                       return_value=str(root / "dinov2/models/vision_transformer.py")):
                model, _ = load_local_model(root / "manifest.json")
            load.assert_called_once_with(str(root), "dinov2_vitb14", source="local", pretrained=False, block_chunks=0)
            torch.testing.assert_close(model.vit.head.weight, self.model.vit.head.weight, rtol=0, atol=0)
            self.assertFalse(any(p.requires_grad for p in model.vit.parameters()))


if __name__ == "__main__":
    unittest.main()

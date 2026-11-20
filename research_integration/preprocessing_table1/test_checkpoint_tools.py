import tempfile
import unittest
from pathlib import Path

import torch

from .checkpoint_tools import compact_legacy_payload, verify_compact_equivalence
from .protocol import PROTOCOL_VERSION


def legacy_payload():
    prompt = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    return {
        "schema": "doco-table1-boundary-v1", "protocol_version": PROTOCOL_VERSION,
        "completed_domain_index": 2,
        "meta": {"initial_state_sha256": "initial", "protocol_hash": "protocol"},
        "model": {"model.prompts": prompt + 1, "model.backbone": torch.tensor([4.0])},
        "initial_model_state": {"prompts": prompt, "backbone": torch.tensor([4.0])},
        "initial_optimizer_state": {}, "optimizer": {"state": {0: {"step": torch.tensor(1)}}},
        "adapted_prompt_stats": [torch.tensor([1.0]), torch.tensor([2.0]), prompt],
        "ood_scores_pool": [0.1, 0.2], "ood_scores_pool_maxlen": 512,
        "train_info": [torch.tensor([3.0]), torch.tensor([4.0])],
        "rng": {"python": (1,), "numpy": (2,), "torch": torch.tensor([3], dtype=torch.uint8), "cuda": []},
    }


class CompactConversionTests(unittest.TestCase):
    def test_conversion_preserves_all_mutable_state(self):
        legacy = legacy_payload()
        compact = compact_legacy_payload(legacy, "checkpoint", "initial", "legacy")
        self.assertEqual(compact["schema"], "doco-table1-boundary-v2")
        self.assertEqual(compact["mutable_state_audit"]["immutable_model_tensors_verified_equal"], 1)
        self.assertTrue(verify_compact_equivalence(legacy, compact)["pass"])

    def test_conversion_rejects_changed_backbone(self):
        legacy = legacy_payload()
        legacy["model"]["model.backbone"].add_(1)
        with self.assertRaisesRegex(RuntimeError, "Non-prompt"):
            compact_legacy_payload(legacy, "checkpoint", "initial", "legacy")


if __name__ == "__main__":
    unittest.main()

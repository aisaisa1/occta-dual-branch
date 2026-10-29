import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from research_integration.dino_pr.prepare_artifacts import native_index_prefix, path_order_digest, write_new_json
from .test_artifacts_preprocessing import TEMP_ROOT


class PreparationTests(unittest.TestCase):
    def test_native_prefix_accounts_for_loader_seed_draw_and_does_not_use_global_rng(self):
        state = torch.random.get_rng_state().clone()
        indices = native_index_prefix()
        self.assertEqual(len(indices), 192)
        self.assertEqual(len(set(indices)), 192)
        self.assertEqual(indices, native_index_prefix())
        torch.testing.assert_close(state, torch.random.get_rng_state(), rtol=0, atol=0)
        wrong = torch.randperm(10000, generator=torch.Generator().manual_seed(1))[:192].tolist()
        self.assertNotEqual(indices, wrong)

    def test_inventory_digest_preserves_order_and_normalizes_separators(self):
        self.assertEqual(path_order_digest([r"a\b", "c"]), path_order_digest(["a/b", "c"]))
        self.assertNotEqual(path_order_digest(["a", "b"]), path_order_digest(["b", "a"]))

    def test_preparation_does_not_overwrite_prior_evidence(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            with patch("research_integration.dino_pr.prepare_artifacts.HERE", Path(tmp)):
                path = write_new_json("one.json", {"fixture": 1})
                with self.assertRaises(FileExistsError):
                    write_new_json("one.json", {"fixture": 2})
                self.assertIn('"fixture": 1', path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

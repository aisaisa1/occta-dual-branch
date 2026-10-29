import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch
from torch import nn

from research_integration.dino_pr.adapter import PromptDINOv2
from research_integration.dino_pr.diagnostics import check_raw_head_parity, prompt_response
from research_integration.dino_pr.inputs import ManifestImages, check_smoke_size, check_source_disjoint
from .test_adapter import TinyOfficialBackbone
from .test_artifacts_preprocessing import TEMP_ROOT


class DiagnosticTests(unittest.TestCase):
    def test_prompt_probe_and_parity_leave_parameters_and_rng_intact(self):
        model = PromptDINOv2(TinyOfficialBackbone(), nn.Linear(1536, 1000))
        x = torch.randn(2, 3, 224, 224)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.random.get_rng_state().clone()
        self.assertTrue(check_raw_head_parity(model, x)["passed"])
        result = prompt_response(model, x)
        self.assertGreater(result["prompt_gradient_norm"], 0)
        self.assertGreater(result["response_rms_per_unit_prompt"], 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_manifest_loading_size_duplicates_and_source_disjoint(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            root = Path(tmp)
            Image.new("RGB", (224, 224)).save(root / "image.png")
            path = root / "samples.json"
            row = {"sample_id": "source-a", "path": "image.png", "label": 0}
            path.write_text(json.dumps({"samples": [row]}), encoding="utf-8")
            ds = ManifestImages(path, source=True)
            image, identity = ds[0]
            self.assertEqual(tuple(image.shape), (3, 224, 224))
            self.assertEqual(identity, "source-a")
            with self.assertRaisesRegex(ValueError, "192"):
                check_smoke_size(ds)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                check_source_disjoint(ds, ds)
            path.write_text(json.dumps({"samples": [row, row]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ManifestImages(path)
            row["label"] = -1
            path.write_text(json.dumps({"samples": [row]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ManifestImages(path, source=True)


if __name__ == "__main__":
    unittest.main()

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from research_integration.dino_pr.artifacts import (
    NATIVE_CLASS_MAP, check_class_mapping, class_order, read_json, sha256_file, verify_file,
    verify_manifest,
)
from research_integration.dino_pr.preprocessing import IMAGENET_MEAN, IMAGENET_STD, build_preprocess

TEMP_ROOT = Path(r"C:\Users\s2\AppData\Local\Temp\opencode")


class PreprocessTests(unittest.TestCase):
    def test_normalization_and_no_resize_geometry(self):
        # Horizontal ramp exposes resize-to-256/518 instead of native center crop.
        pixels = np.broadcast_to(np.arange(240, dtype=np.uint8)[None, :, None], (224, 240, 3)).copy()
        image = Image.fromarray(pixels)
        raw = build_preprocess(normalize=False)(image)
        expected = torch.from_numpy(pixels[:, 8:232].copy()).permute(2, 0, 1).float() / 255
        torch.testing.assert_close(raw, expected, rtol=0, atol=0)
        mean, std = torch.tensor(IMAGENET_MEAN)[:, None, None], torch.tensor(IMAGENET_STD)[:, None, None]
        torch.testing.assert_close(build_preprocess()(image), (expected - mean) / std)
        self.assertEqual(tuple(raw.shape), (3, 224, 224))

    def test_grayscale_is_explicitly_converted_to_rgb(self):
        image = Image.new("L", (224, 224), 128)
        raw = build_preprocess(False)(image)
        self.assertEqual(tuple(raw.shape), (3, 224, 224))
        torch.testing.assert_close(raw[0], raw[2])


class ArtifactTests(unittest.TestCase):
    def test_real_native_map_is_a_valid_1000_class_order(self):
        native = read_json(NATIVE_CLASS_MAP)
        order = class_order(native)
        self.assertEqual(order[0], "n01440764")
        self.assertEqual(check_class_mapping(order, native)["classes"], 1000)
        order[0], order[1] = order[1], order[0]
        with self.assertRaisesRegex(ValueError, "mismatch at output 0"):
            check_class_mapping(order, native)

    def test_missing_duplicate_and_non_synset_mapping_rejected(self):
        order = class_order(read_json(NATIVE_CLASS_MAP))
        for bad in (order[:-1], order[:-1] + [order[0]], ["tench"] + order[1:]):
            with self.assertRaises(ValueError):
                class_order(bad)
        bad_map = copy.deepcopy(read_json(NATIVE_CLASS_MAP))
        bad_map["n01440764"] = True
        with self.assertRaises(ValueError):
            class_order(bad_map)

    def test_hash_verification_and_unresolved_template_fail_closed(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            p = Path(tmp) / "artifact.json"
            p.write_text(json.dumps({"test": 1}), encoding="utf-8")
            self.assertEqual(verify_file({"path": p.name, "sha256": sha256_file(p)}, p.parent), p)
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                verify_file({"path": p.name, "sha256": "0" * 64}, p.parent)
        template = Path(__file__).parents[1] / "weights_manifest.template.json"
        with self.assertRaisesRegex(ValueError, "trusted lowercase SHA256"):
            verify_manifest(template)

    def test_complete_manifest_checks_provenance_order_and_source_pin(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            root = Path(tmp)
            template = Path(__file__).parents[1] / "weights_manifest.template.json"
            spec = read_json(template)
            (root / "hubconf.py").write_text("# unit-test fixture, never imported", encoding="utf-8")
            order = class_order(read_json(NATIVE_CLASS_MAP))
            for key, content in (("backbone", b"fixture backbone"), ("head", b"fixture head"),
                                 ("head_class_order", json.dumps(order).encode())):
                p = root / (key + ".json")
                p.write_bytes(content)
                spec[key].update(path=p.name, sha256=sha256_file(p))
            spec["source_repository"].update(path=".", commit="a" * 40)
            path = root / "manifest.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance"):
                verify_manifest(path)
            spec["head_class_order"]["provenance"] = "unit-test fixture; not head semantic evidence"
            path.write_text(json.dumps(spec), encoding="utf-8")
            with patch("research_integration.dino_pr.artifacts.subprocess.check_output",
                       side_effect=["a" * 40 + "\n", ""]):
                _, _, _, evidence = verify_manifest(path)
            self.assertTrue(evidence["order_matches_native"])
            with patch("research_integration.dino_pr.artifacts.subprocess.check_output",
                       side_effect=["b" * 40 + "\n", ""]):
                with self.assertRaisesRegex(ValueError, "pin and be clean"):
                    verify_manifest(path)


if __name__ == "__main__":
    unittest.main()

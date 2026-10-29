import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research_integration.dino_pr.preflight import native_metadata_check


class PreflightTests(unittest.TestCase):
    def test_native_metadata_checks_exact_order_and_masks_cuda_in_child(self):
        rows = [{"combined_index": i, "path": f"fixture/{i}.jpg", "label": -1} for i in range(192)]
        payload = "native diagnostic output\nD0_NATIVE_METADATA=" + json.dumps({"torch": "fixture", "rows": rows})
        with patch("research_integration.dino_pr.preflight.subprocess.check_output", return_value=payload) as run:
            evidence = native_metadata_check(Path("python.exe"), Path("data"), SimpleNamespace(samples=rows))
        self.assertTrue(evidence["all_192_rows_exact"])
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(run.call_args.kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1")
        changed = copy.deepcopy(rows)
        changed[0]["path"] = "wrong-image.jpg"
        with patch("research_integration.dino_pr.preflight.subprocess.check_output", return_value=payload):
            with self.assertRaisesRegex(ValueError, "differs from native"):
                native_metadata_check(Path("python.exe"), Path("data"), SimpleNamespace(samples=changed))

    def test_missing_native_reference_marker_is_a_clear_failure(self):
        with patch("research_integration.dino_pr.preflight.subprocess.check_output", return_value="bad output"):
            with self.assertRaisesRegex(ValueError, "one reference result"):
                native_metadata_check(Path("python.exe"), Path("data"), SimpleNamespace(samples=[]))


if __name__ == "__main__":
    unittest.main()

"""Only CLI/output guards are tested here; the GPU smoke is NEVER executed."""
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

from research_integration.dino_pr.smoke import HERE, main, output_path


class SmokeGuardTests(unittest.TestCase):
    def test_missing_after_s3_ack_stops_before_cuda_or_model_io(self):
        with patch("torch.cuda.is_available", side_effect=AssertionError("CUDA must not be queried")), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            main(["--manifest", "not-opened.json", "--source-candidates", "not-opened.json",
                  "--smoke-batches", "not-opened.json", "--output-dir", "not-created"])
        self.assertEqual(raised.exception.code, 2)

    def test_output_cannot_escape_experiment_or_overwrite_files(self):
        for path in (HERE, HERE.parent / "reports", Path(r"D:\DOCO_CONTINUAL_ROUTING_AUDIT")):
            with self.assertRaises(ValueError):
                output_path(path)
        proposed = HERE / "results/not_created_by_unit_test"
        self.assertEqual(output_path(proposed), proposed.resolve())
        self.assertFalse(proposed.exists())


if __name__ == "__main__":
    unittest.main()

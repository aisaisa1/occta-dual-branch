import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .serialization import json_value, report, report_failure


class SerializationTests(unittest.TestCase):
    def test_nested_numpy_and_path_preserve_types(self):
        source = {"counts": {"G1": np.int64(2)}, "items": [np.float32(0.25),
                  np.bool_(True), np.array([1, 2], dtype=np.int64),
                  {"path": Path("a/b"), "array": np.array([False, True])}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            report(output, source)
            value = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(value["counts"], {"G1": 2})
        self.assertIs(type(value["counts"]["G1"]), int)
        self.assertEqual(value["items"][:3], [0.25, True, [1, 2]])
        self.assertIs(type(value["items"][1]), bool)
        self.assertEqual(value["items"][3], {"path": str(Path("a/b")), "array": [False, True]})

    def test_nonfinite_rejected_without_overwriting_prior_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            report(output, {"status": "PASS", "value": 1})
            for invalid in (float("nan"), float("inf"), -float("inf"),
                            np.float32("nan"), np.array([1., float("inf")])):
                with self.subTest(value=str(invalid)), self.assertRaises(ValueError):
                    report(output, {"nested": [invalid]})
                self.assertEqual(json.loads(output.read_text())["status"], "PASS")
            self.assertFalse(output.with_name("report.json.tmp").exists())

    def test_unknown_values_not_stringified(self):
        with self.assertRaises(TypeError):
            json_value({"bad": object()})
        with self.assertRaises(TypeError):
            json_value({np.int64(1): "invalid key"})

    def test_exception_path_survives_invalid_prior_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            previous = {"phase": "selection", "completed_arms": np.int64(1),
                        "invalid": np.float32("nan")}
            report_failure(output, previous, ValueError("bad score"))
            value = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(value["status"], "BLOCKED")
        self.assertEqual(value["completed_arms"], 1)
        self.assertIn("bad score", value["blocker"])
        self.assertIn("omitted", value["last_valid_report"])


if __name__ == "__main__":
    unittest.main()

import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from .aggregate import (
    build_markdown, build_paired_delta_rows, build_per_corruption_rows,
    build_table_rows, aggregate,
)
from .protocol import (
    CORRUPTIONS, INCOMPLETE, PUBLISHED, STREAMS, TABLE_COLUMNS,
    aggregate_streams, h_score,
)


def _metrics(corruption, acc, auc, sample_hash="same"):
    return {
        "corruption": corruption, "acc": acc, "auc": auc, "h": h_score(acc, auc),
        "sample_id_sha256": sample_hash,
        "auc_mls": 0.5, "auc_energy": 0.5, "auc_msp": 0.5,
        "known_total": 4992, "unknown_total": 4992, "n_samples": 9984,
        "batches": 156, "native_route_count": 0, "runtime_s": 1.0,
        "peak_vram_mib": 100.0,
    }


def _collection(arm, acc_base, auc_base, complete=True, hash_override=None):
    collection = {}
    for stream_index, (public, _, _) in enumerate(STREAMS):
        domains = []
        for index, corruption in enumerate(CORRUPTIONS):
            sample_hash = hash_override or f"{arm}-{public}-{index}"
            status = "COMPLETE" if complete or stream_index < 5 else "INCOMPLETE"
            if status == "COMPLETE":
                acc = acc_base + stream_index * 0.01 + index * 0.001
                auc = auc_base + stream_index * 0.01 + index * 0.001
                domains.append({
                    "status": "COMPLETE",
                    "metrics": _metrics(corruption, acc, auc, sample_hash),
                })
            else:
                domains.append({"status": "INCOMPLETE", "reason": "synthetic"})
        stream_complete = all(d["status"] == "COMPLETE" for d in domains)
        record = {"status": "COMPLETE" if stream_complete else "INCOMPLETE", "domains": domains}
        if stream_complete:
            metrics = [d["metrics"] for d in domains]
            record["aggregate"] = {
                "acc": sum(m["acc"] for m in metrics) / 15,
                "auc": sum(m["auc"] for m in metrics) / 15,
                "h": sum(m["h"] for m in metrics) / 15,
            }
        collection[public] = record
    if all(collection[name]["status"] == "COMPLETE" for name, _, _ in STREAMS):
        collection["_overall"] = {
            "status": "COMPLETE",
            "aggregate": aggregate_streams({
                name: collection[name]["aggregate"] for name, _, _ in STREAMS
            }),
        }
    else:
        collection["_overall"] = {"status": "INCOMPLETE", "reason": "synthetic incomplete"}
    return collection


class TableRowsTests(unittest.TestCase):
    def test_complete_table_has_four_exact_rows(self):
        collections = {"A0": _collection("A0", 0.60, 0.80), "P1": _collection("P1", 0.62, 0.82)}
        rows = build_table_rows(collections)
        self.assertEqual(len(rows), 4)
        self.assertEqual(tuple(rows[0]), TABLE_COLUMNS)
        self.assertEqual(rows[0]["Method"], "DOCO paper CVPR 2026")
        self.assertEqual(rows[0]["Places ACC"], PUBLISHED["places365"]["acc"])
        self.assertEqual(rows[0]["H-score"], PUBLISHED["h_score"])
        a0 = collections["A0"]
        expected_places_acc = a0["places365"]["aggregate"]["acc"] * 100.0
        self.assertAlmostEqual(rows[1]["Places ACC"], expected_places_acc, places=12)
        p1 = collections["P1"]
        self.assertAlmostEqual(
            rows[3]["Places ACC"],
            (p1["places365"]["aggregate"]["acc"] - a0["places365"]["aggregate"]["acc"]) * 100.0,
            places=12,
        )
        self.assertAlmostEqual(
            rows[3]["H-score"],
            (p1["_overall"]["aggregate"]["overall_h"] - a0["_overall"]["aggregate"]["overall_h"]) * 100.0,
            places=12,
        )

    def test_partial_arm_marks_na_incomplete(self):
        collections = {"A0": _collection("A0", 0.60, 0.80, complete=False), "P1": _collection("P1", 0.62, 0.82)}
        rows = build_table_rows(collections)
        self.assertEqual(rows[1]["NINCO ACC"], INCOMPLETE)
        self.assertEqual(rows[1]["Avg ACC"], INCOMPLETE)
        self.assertEqual(rows[3]["Avg ACC"], INCOMPLETE)
        self.assertNotEqual(rows[1]["Places ACC"], INCOMPLETE)

    def test_markdown_lists_partial_status(self):
        collections = {"A0": _collection("A0", 0.60, 0.80, complete=False), "P1": _collection("P1", 0.62, 0.82)}
        markdown = build_markdown(build_table_rows(collections), collections)
        self.assertIn("A0: 5/6 complete streams", markdown)
        self.assertIn("P1: 6/6 complete streams", markdown)
        self.assertIn("NA/INCOMPLETE", markdown)


class DeltaTests(unittest.TestCase):
    def test_per_corruption_rows_cover_all_arms_and_streams(self):
        collections = {"A0": _collection("A0", 0.60, 0.80), "P1": _collection("P1", 0.62, 0.82)}
        rows = build_per_corruption_rows(collections)
        self.assertEqual(len(rows), 2 * 6 * 15)
        self.assertEqual(rows[0]["Corruption"], "gaussian_noise")
        self.assertEqual(rows[-1]["Corruption"], "jpeg_compression")
        self.assertEqual(rows[-1]["Status"], "COMPLETE")
        self.assertAlmostEqual(rows[-1]["H"], h_score(rows[-1]["ACC"], rows[-1]["AUC"]), places=12)

    def test_paired_domain_requires_matching_sample_hash(self):
        collections = {
            "A0": _collection("A0", 0.60, 0.80, hash_override="alpha"),
            "P1": _collection("P1", 0.62, 0.82, hash_override="beta"),
        }
        rows = build_paired_delta_rows(collections)
        domain_rows = [row for row in rows if row["Scope"] == "domain"]
        self.assertEqual(len(domain_rows), 90)
        self.assertTrue(all(row["Comparable"] == "NO" for row in domain_rows))
        self.assertTrue(all(row["Reason"] == "sample ID/order mismatch" for row in domain_rows))
        self.assertTrue(all(row["Delta_ACC_pct"] == INCOMPLETE for row in domain_rows))

    def test_paired_streams_and_overall_when_hashes_match(self):
        collections = {
            "A0": _collection("A0", 0.60, 0.80, hash_override="alpha"),
            "P1": _collection("P1", 0.62, 0.82, hash_override="alpha"),
        }
        rows = build_paired_delta_rows(collections)
        stream_rows = [row for row in rows if row["Scope"] == "stream_mean"]
        self.assertEqual(len(stream_rows), 6)
        self.assertTrue(all(row["Comparable"] == "YES" for row in stream_rows))
        overall = [row for row in rows if row["Scope"] == "overall"][0]
        self.assertEqual(overall["Comparable"], "YES")
        a0_h = collections["A0"]["_overall"]["aggregate"]["overall_h"]
        p1_h = collections["P1"]["_overall"]["aggregate"]["overall_h"]
        self.assertAlmostEqual(overall["Delta_H_pct"], (p1_h - a0_h) * 100.0, places=12)


class EndToEndExportTests(unittest.TestCase):
    def test_aggregate_writes_all_required_exports(self):
        collections = {"A0": _collection("A0", 0.60, 0.80), "P1": _collection("P1", 0.62, 0.82)}
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "preflight").mkdir()
            for arm in ("A0", "P1"):
                (root / "preflight" / f"{arm}_preflight.json").write_text(
                    '{"status": "PASS", "mode": "static", "blockers": [], "a0_reuse": {"eligible": false}}',
                    encoding="utf-8",
                )
            with mock.patch("research_integration.preprocessing_table1.aggregate.collect_arm",
                            side_effect=lambda output_root, arm, protocol_hash: collections[arm]), \
                 mock.patch("research_integration.preprocessing_table1.aggregate._load_preflight",
                            return_value={
                                arm: {"status": "PASS", "mode": "static", "blockers": [],
                                      "a0_reuse": {"eligible": False, "comparability": "rerun"}}
                                for arm in ("A0", "P1")
                            }):
                summary = aggregate(root)
            expected = [
                "TABLE1_RESULTS.csv", "TABLE1_RESULTS.md", "TABLE1_RESULTS.xlsx",
                "PER_CORRUPTION.csv", "PAIRED_DELTAS.csv", "DOMAIN_CURVES.png",
                "PROTOCOL_AUDIT.md", "AGGREGATION_SUMMARY.json",
            ]
            for name in expected:
                self.assertTrue((root / name).is_file(), name)
            self.assertTrue(summary["paper_parity_claimed"])
            with (root / "TABLE1_RESULTS.csv").open(newline="", encoding="utf-8") as handle:
                table = list(csv.DictReader(handle))
            self.assertEqual(len(table), 4)
            self.assertEqual(tuple(table[0].keys()), TABLE_COLUMNS)
            self.assertEqual(table[0]["Method"], "DOCO paper CVPR 2026")
            with (root / "PER_CORRUPTION.csv").open(newline="", encoding="utf-8") as handle:
                per = list(csv.DictReader(handle))
            self.assertEqual(len(per), 180)
            with (root / "PAIRED_DELTAS.csv").open(newline="", encoding="utf-8") as handle:
                deltas = list(csv.DictReader(handle))
            self.assertEqual(len(deltas), 90 + 6 + 1)
            audit = (root / "PROTOCOL_AUDIT.md").read_text(encoding="utf-8")
            self.assertIn("Paper parity: NOT CLAIMED", audit) if not summary["paper_parity_claimed"] else self.assertIn("all 90 paired domain", audit)
            self.assertIn("published H constant", audit)

    def test_partial_export_does_not_claim_parity(self):
        collections = {"A0": _collection("A0", 0.60, 0.80, complete=False), "P1": _collection("P1", 0.62, 0.82)}
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            with mock.patch("research_integration.preprocessing_table1.aggregate.collect_arm",
                            side_effect=lambda output_root, arm, protocol_hash: collections[arm]), \
                 mock.patch("research_integration.preprocessing_table1.aggregate._load_preflight",
                            return_value={}):
                summary = aggregate(root)
            self.assertFalse(summary["paper_parity_claimed"])
            audit = (root / "PROTOCOL_AUDIT.md").read_text(encoding="utf-8")
            self.assertIn("Paper parity: NOT CLAIMED", audit)
            table = (root / "TABLE1_RESULTS.csv").read_text(encoding="utf-8")
            self.assertIn("NA/INCOMPLETE", table)


if __name__ == "__main__":
    unittest.main()

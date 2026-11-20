import math
import unittest

from .protocol import (
    CORRUPTIONS, STREAMS, aggregate_domains, aggregate_streams, canonical_stream,
    h_score, paths_hash,
)


class MetricTests(unittest.TestCase):
    def test_harmonic_and_zero_denominator(self):
        self.assertAlmostEqual(h_score(0.6, 0.8), 2 * 0.6 * 0.8 / 1.4)
        self.assertEqual(h_score(0.0, 0.0), 0.0)

    def test_domain_and_stream_formulas(self):
        domains = []
        for index, corruption in enumerate(CORRUPTIONS):
            acc = 0.5 + index / 100
            auc = 0.6 + index / 200
            domains.append({"corruption": corruption, "acc": acc, "auc": auc, "h": h_score(acc, auc)})
        stream = aggregate_domains(domains)
        self.assertAlmostEqual(stream["acc"], sum(d["acc"] for d in domains) / 15)
        self.assertAlmostEqual(stream["auc"], sum(d["auc"] for d in domains) / 15)
        self.assertAlmostEqual(stream["h"], sum(d["h"] for d in domains) / 15)
        self.assertNotAlmostEqual(stream["h"], h_score(stream["acc"], stream["auc"]))

        all_streams = {}
        for stream_index, (name, _, _) in enumerate(STREAMS):
            shifted = []
            for row in domains:
                acc = row["acc"] + stream_index / 1000
                auc = row["auc"] + stream_index / 2000
                shifted.append({**row, "acc": acc, "auc": auc, "h": h_score(acc, auc)})
            all_streams[name] = aggregate_domains(shifted)
        overall = aggregate_streams(all_streams)
        expected_h = sum(all_streams[name]["h"] for name, _, _ in STREAMS) / 6
        self.assertAlmostEqual(overall["overall_h"], expected_h)
        self.assertNotAlmostEqual(overall["overall_h"], h_score(overall["avg_acc"], overall["avg_auc"]))

    def test_rejects_missing_reordered_and_bad_h(self):
        rows = [{"corruption": c, "acc": 0.5, "auc": 0.5, "h": h_score(0.5, 0.5)} for c in CORRUPTIONS]
        with self.assertRaisesRegex(ValueError, "Expected 15"):
            aggregate_domains(rows[:-1])
        with self.assertRaisesRegex(ValueError, "order"):
            aggregate_domains([rows[1], rows[0]] + rows[2:])
        bad = [dict(row) for row in rows]
        bad[0]["h"] = 0.4
        with self.assertRaisesRegex(ValueError, "Invalid H"):
            aggregate_domains(bad)
        with self.assertRaisesRegex(ValueError, "Streams"):
            aggregate_streams({"places365": aggregate_domains(rows)})

    def test_aliases_and_path_hash(self):
        self.assertEqual(canonical_stream("ssb-hard"), "ssb_hard")
        self.assertEqual(canonical_stream("ninco_ood_classes"), "ninco")
        self.assertEqual(paths_hash(["a", "b"]), paths_hash(("a", "b")))
        self.assertNotEqual(paths_hash(["a", "b"]), paths_hash(["b", "a"]))


if __name__ == "__main__":
    unittest.main()

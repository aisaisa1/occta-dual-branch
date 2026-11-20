import math
import unittest

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .update_e0 import candidate_selection, hierarchy_pairs, probe_metrics


class UpdateContractTests(unittest.TestCase):
    def test_hierarchy_export_matches_known_wordnet_pair(self):
        groups, distance = hierarchy_pairs(np.array([0, 0, -1]), np.array([1, 500, 3]))
        self.assertEqual(groups[0], "G1")
        self.assertEqual(distance[0], 2)
        self.assertEqual(groups[-1], "G4")
        self.assertIsNone(distance[-1])

    def test_selection_has_equal_non_native_budget_and_no_unknown(self):
        groups = np.array(["G1", "G1", "G3", "G3", "G2", "G4"])
        info = {"groups": groups, "native": np.array([1, 1, 1, 1, 1, 0], bool),
                "confidence": np.array([.4, .5, .41, .51, .2, .1]),
                "entropy": np.array([2., 2., 2., 2., 3., 4.]),
                "scores": np.array([20., 21., 20., 21., 30., 40.]),
                "feature_distance": np.array([1., 2., 3., 4., 5., 6.])}
        detail, arms = candidate_selection(info)
        self.assertEqual(detail["candidate_budget"], 2)
        self.assertEqual(detail["conf_matched"], 2)
        for name in ("RANDOM", "CONF", "FAR", "HIER-ORACLE", "HIER-NORM"):
            self.assertEqual(len(arms[name]), 2)
            self.assertTrue(np.all(groups[arms[name]] != "G4"))
        self.assertFalse(detail["feature_distance_matched"])

    def test_probe_metrics_use_p1_entropy_and_label_independent_routing(self):
        logits = np.zeros((4, 1000), np.float32)
        logits[0, 2] = 7
        logits[1, 2] = 7
        logits[2, 5] = 1
        logits[3, 6] = 1
        labels = np.array([-1, 2, -1, 3])  # deliberately mixed, not ID first
        mask = np.array([True, True, False, False])
        result = probe_metrics(logits, labels, mask)
        score = -(torch.softmax(torch.from_numpy(logits), 1) *
                  torch.log_softmax(torch.from_numpy(logits), 1)).sum(1).numpy()
        expected_auc = roc_auc_score(labels >= 0, -score)
        self.assertEqual(result["acc"], .5)
        self.assertAlmostEqual(result["auroc_entropy"], expected_auc)
        self.assertAlmostEqual(result["h_score_entropy"],
                               2 * .5 * expected_auc / (.5 + expected_auc))
        self.assertEqual(result["fr_s"], .5)
        self.assertEqual(result["fa_u"], .5)

    def test_nonfinite_probe_rejected(self):
        logits = np.zeros((2, 1000), np.float32)
        logits[0, 0] = np.nan
        with self.assertRaises(ValueError):
            probe_metrics(logits, np.array([0, -1]), np.array([True, False]))


if __name__ == "__main__":
    unittest.main()

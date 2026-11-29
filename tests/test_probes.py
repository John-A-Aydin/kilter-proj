"""Checks for the hold-label probe scores in experiments/hold_label_probes.py."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from hold_label_probes import balanced_accuracy, f1_scores, macro_f1  # noqa: E402


class ScoreTest(unittest.TestCase):
    def test_f1_is_the_harmonic_mean_of_precision_and_recall_per_class(self):
        labels = np.array([0, 0, 1, 1, 2])
        predicted = np.array([0, 1, 1, 1, 0])
        # Class 0: precision 1/2, recall 1/2; class 1: precision 2/3, recall 1; class 2 never found; class 3 absent.
        np.testing.assert_allclose(f1_scores(labels, predicted, 4), [0.5, 0.8, 0.0, np.nan])
        self.assertAlmostEqual(macro_f1(labels, predicted, 4), (0.5 + 0.8 + 0.0) / 3)

    def test_false_alarms_lower_f1_but_not_balanced_accuracy(self):
        labels = np.array([0] * 8 + [1] * 2)
        careful = labels.copy()
        alarmist = np.array([0] * 4 + [1] * 6)
        self.assertEqual(balanced_accuracy(labels, careful, 2), 1.0)
        self.assertEqual(macro_f1(labels, careful, 2), 1.0)
        self.assertAlmostEqual(balanced_accuracy(labels, alarmist, 2), 0.75)
        self.assertLess(macro_f1(labels, alarmist, 2), 0.75)


if __name__ == "__main__":
    unittest.main()

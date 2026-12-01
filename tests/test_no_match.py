"""Checks for the no-match experiment: the labels, their alignment with rows, and the flag model."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from kilter.data import BOS, HAND, SEP, START, Board  # noqa: E402
from conv_transformer_model import BoardGrid, ConvTransformerConfig  # noqa: E402
from no_match_model import NoMatchClimbTransformer, read_labels, with_no_match  # noqa: E402

BOARD = Board.from_csv(ROOT / "data" / "training" / "hold_vocabulary.csv")


class LabelTest(unittest.TestCase):
    def test_labels_are_flags_for_every_training_climb(self):
        labels = read_labels()
        self.assertEqual(len(labels), 207175)
        self.assertEqual(set(labels.values()), {0, 1})
        self.assertEqual(sum(labels.values()), 47670)

    def test_flags_follow_each_row_uuid(self):
        data = {"arrays": {"uuids": np.array(["b", "a", "b"]), "conditions": np.array([[5, 0.4], [3, 0.2], [7, 0.5]], np.float32)}}
        out = with_no_match(data, {"a": 0, "b": 1})["arrays"]["conditions"]
        np.testing.assert_allclose(out, [[5, 0.4, 1], [3, 0.2, 0], [7, 0.5, 1]], rtol=1e-6)
        with self.assertRaises(ValueError):
            with_no_match(data, {"a": 0})


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        config = ConvTransformerConfig("test", conv_channels=0, d_model=32, n_layers=2, n_heads=2, dropout=0.0)
        self.model = NoMatchClimbTransformer(config, BOARD.features(6), 42, BoardGrid(BOARD)).eval()
        self.tokens = torch.tensor([[BOS, Board.token(3, START), SEP, Board.token(40, HAND)]])

    def test_the_flag_changes_the_prediction(self):
        with torch.no_grad():
            allowed = self.model(self.tokens, torch.tensor([[5.0, 40 / 90, 0.0]]))
            no_match = self.model(self.tokens, torch.tensor([[5.0, 40 / 90, 1.0]]))
        self.assertFalse(torch.allclose(allowed, no_match))

    def test_conditions_without_the_flag_are_refused(self):
        with self.assertRaises(ValueError):
            self.model(self.tokens, torch.tensor([[5.0, 40 / 90]]))


if __name__ == "__main__":
    unittest.main()

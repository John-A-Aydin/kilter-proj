"""Checks for experiments/attention_climb.py: the attention weights are the ones the model uses."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from attention_climb import attention_weights  # noqa: E402
from kilter.config import ModelConfig  # noqa: E402
from kilter.data import BOS, FINISH, HAND, SEP, START, Board  # noqa: E402
from kilter.model import ClimbTransformer  # noqa: E402

BOARD = Board.from_csv(ROOT / "data" / "training" / "hold_vocabulary.csv")


class AttentionTest(unittest.TestCase):
    def test_weights_are_causal_distributions_that_rebuild_every_layer(self):
        torch.manual_seed(0)
        model = ClimbTransformer(ModelConfig(d_model=32, n_layers=3, n_heads=4, null_grade=True), BOARD.features(6), 42).eval()
        tokens = torch.tensor([[BOS, Board.token(3, START), SEP, Board.token(40, HAND), Board.token(200, FINISH)]])
        # attention_weights raises if the weights do not reproduce a layer's real output.
        layers, logits = attention_weights(model, tokens, torch.tensor([[5.0, 40 / 90]]))
        self.assertEqual(len(layers), 3)
        self.assertEqual(logits.shape, (5, BOARD.vocab_size))
        for weights in layers:
            self.assertEqual(weights.shape, (4, 5, 5))
            torch.testing.assert_close(torch.from_numpy(weights.sum(-1)), torch.ones(4, 5))
            self.assertTrue((torch.from_numpy(weights).triu(1) == 0).all())


if __name__ == "__main__":
    unittest.main()

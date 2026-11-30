"""Checks for experiments/attention_climb.py: the attention weights are the ones the model uses."""
from pathlib import Path
import sys
import hashlib
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from attention_climb import attention_weights, encode_new_climb  # noqa: E402
from kilter.climb_tags import TAGS  # noqa: E402
from kilter.config import Config, ModelConfig  # noqa: E402
from kilter.data import BOS, FINISH, FOOT, HAND, SEP, START, Board  # noqa: E402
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

    def test_a_new_climb_is_encoded_like_the_dataset_and_must_not_already_be_in_it(self):
        config = Config()
        config.model.climb_tags = "tags"
        holds = [(BOARD.holds[i], role) for i, role in [(3, START), (40, HAND), (60, FOOT), (200, FINISH)]]
        climb = {"climb_uuid": "abcd-ef01", "name": "Crimp test", "description": "", "angle": 45,
                 "grade_hueco": "V6", "grade_status": "reported",
                 "frames": [[{"hold_token": h, "hold_use_type": r} for h, r in holds]]}
        tokens = BOARD.encode(holds)
        arrays = {"uuids": np.array(["OTHER"]), "splits": np.array([0], dtype=np.uint8),
                  "signatures": np.array([hashlib.sha1(np.asarray(sorted(tokens), dtype=np.int32).tobytes()).hexdigest()[:16]])}
        encoded, conditions, tags, duplicates = encode_new_climb(climb, BOARD, config, arrays)
        self.assertEqual(encoded.tolist(), tokens)
        self.assertEqual(conditions.shape, (1, 2 + len(TAGS)))
        self.assertEqual(conditions[0, :2].tolist(), [6.0, 0.5])
        self.assertIn("crimp", tags)
        self.assertEqual(conditions[0, 2 + TAGS.index("crimp")].item(), 1.0)
        # The same holds as a training climb are reported, so the write-up can say so.
        self.assertEqual(duplicates, ["train"])
        # Already in the data, whatever the uuid's case and dashes.
        with self.assertRaises(SystemExit):
            encode_new_climb(climb, BOARD, config, {**arrays, "uuids": np.array(["ABCDEF01"])})


if __name__ == "__main__":
    unittest.main()

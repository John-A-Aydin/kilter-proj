"""Checks for the generation baselines in experiments/: the LSTM, the tree features, and the tree model."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from kilter.data import BOS, EOS, FINISH, FOOT, HAND, PAD, SEP, START, Board  # noqa: E402
from kilter.quality import climb_checks  # noqa: E402
from kilter.sampling import generate  # noqa: E402
from lstm_model import ClimbLSTM, LSTMConfig  # noqa: E402
try:  # XGBoost is in the optional "experiments" extra.
    import xgboost
    from xgboost_model import DENSE, TreeGenerator, features, with_role
except ImportError:
    xgboost = None

BOARD = Board.from_csv(ROOT / "data" / "training" / "hold_vocabulary.csv")
Y_OF = {h: float(BOARD.y[i]) for i, h in enumerate(BOARD.holds)}


def token(dense, role):
    return Board.token(dense, role)


class LSTMTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ClimbLSTM(LSTMConfig("test", d_model=32, n_layers=2, dropout=0.0), BOARD.features(6), 42).eval()
        self.tokens = torch.tensor([[BOS, token(3, START), SEP, token(40, HAND), token(100, HAND)]])
        self.conditions = torch.tensor([[5.0, 40 / 90]])

    def test_padding_and_later_tokens_do_not_change_earlier_logits(self):
        longer = torch.cat([self.tokens, torch.tensor([[token(200, FINISH), PAD, PAD]])], dim=1)
        with torch.no_grad():
            torch.testing.assert_close(self.model(longer, self.conditions)[:, :5], self.model(self.tokens, self.conditions))

    def test_null_grade_and_given_holds_change_the_prediction(self):
        with torch.no_grad():
            real = self.model(self.tokens, self.conditions)
            null = self.model(self.tokens, torch.tensor([[-1.0, 40 / 90]]))
            no_given = self.model(torch.tensor([[BOS, SEP, token(40, HAND), token(100, HAND)]]), self.conditions)
        self.assertFalse(torch.allclose(real, null))
        self.assertFalse(torch.allclose(real[:, -1], no_given[:, -1]))

    def test_kilter_sampler_with_rules_gives_schema_valid_climbs(self):
        generator = torch.Generator().manual_seed(0)
        for grade in (None, 3):
            climb = generate(self.model, BOARD, grade, 40, given=[(BOARD.holds[3], START)], generator=generator)
            self.assertTrue(climb["ended_with_eos"])
            checks, _ = climb_checks(climb["holds"], Y_OF, [(BOARD.holds[3], START)], 40)
            self.assertTrue(checks["schema_valid"] and checks["constraint_satisfied"])


@unittest.skipIf(xgboost is None, "xgboost is not installed (uv pip install --python .venv/bin/python -e '.[experiments]')")
class TreeFeatureTest(unittest.TestCase):
    def setUp(self):
        self.tokens = np.array([[BOS, token(3, START), SEP, token(40, HAND), token(100, HAND), token(7, FOOT), token(7, FOOT)],
                                [BOS, SEP, token(5, START), token(300, FINISH), PAD, PAD, PAD]])
        self.conditions = np.array([[0.0, 40 / 90], [-1.0, 25 / 90]])
        self.matrix, self.width = features(self.tokens, self.conditions, self.tokens != PAD, BOARD)
        self.dense = self.matrix[:, :self.width].toarray()

    def column(self, name):
        return self.dense[:, DENSE.index(name)]

    def test_every_dense_value_is_stored_so_v0_and_zero_counts_are_not_missing(self):
        bag = (self.matrix[:, self.width:] != 0).sum(1).A1
        np.testing.assert_array_equal(np.diff(self.matrix.indptr) - bag, self.width)
        np.testing.assert_array_equal(self.column("grade")[:7], 0.0)
        self.assertTrue(np.isnan(self.column("grade")[7:]).all())

    def test_each_row_sees_only_the_tokens_up_to_its_position(self):
        np.testing.assert_array_equal(self.column("holds"), [0, 1, 1, 2, 3, 4, 5, 0, 0, 1, 2])
        bag = self.matrix[:, self.width:].toarray()
        self.assertEqual(bag[2, token(3, START) - 4], 1)
        self.assertEqual(bag[2, token(40, HAND) - 4], 0)
        # A hold repeated with its role (possible without the decoding rules) is one bag entry.
        self.assertEqual(bag[6].sum(), 4)
        self.assertEqual(self.column("given_start")[3], 1)
        self.assertEqual(self.column("placed_hand")[4], 2)
        self.assertEqual(self.column("last_role")[4], HAND)
        self.assertTrue(np.isnan(self.column("last_role")[2]))

    def test_the_hold_head_gets_the_role_as_a_stored_column(self):
        rows, width = with_role(self.matrix, self.width, np.zeros(self.matrix.shape[0]))
        self.assertEqual(width, self.width + 1)
        np.testing.assert_array_equal(np.diff(rows.indptr), np.diff(self.matrix.indptr) + 1)
        np.testing.assert_array_equal(rows[:, 0].toarray().ravel(), 0.0)


@unittest.skipIf(xgboost is None, "xgboost is not installed")
class TreeGeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        matrix, _ = features(np.array([[BOS, SEP, token(5, START)]]), np.array([[3.0, 0.5]]), np.ones((1, 3), bool), BOARD)
        role_x = np.repeat(matrix.toarray(), 20, 0) + rng.normal(0, 0.1, (60, matrix.shape[1]))
        role = xgboost.train({"objective": "multi:softprob", "num_class": 5, "device": "cpu"},
                             xgboost.DMatrix(role_x, label=rng.integers(0, 5, 60)), 3)
        hold_x = np.hstack([rng.integers(0, 4, (60, 1)), role_x])
        hold = xgboost.train({"objective": "multi:softprob", "num_class": len(BOARD.holds), "device": "cpu",
                              "multi_strategy": "multi_output_tree", "tree_method": "hist"},
                             xgboost.DMatrix(hold_x, label=rng.integers(0, len(BOARD.holds), 60)), 2)
        cls.model = TreeGenerator(role, hold, BOARD, 42)

    def test_log_probabilities_are_a_distribution_over_the_vocabulary(self):
        tokens = torch.tensor([[BOS, token(3, START), SEP, token(40, HAND)], [BOS, SEP, PAD, PAD]])
        log_p = self.model(tokens, torch.tensor([[5.0, 40 / 90], [-1.0, 0.3]]))
        self.assertEqual(log_p.shape, (2, 4, BOARD.vocab_size))
        torch.testing.assert_close(torch.logsumexp(log_p, -1), torch.zeros(2, 4), atol=1e-4, rtol=0)
        self.assertTrue(torch.isinf(log_p[..., [PAD, BOS, SEP]]).all())
        self.assertTrue(torch.isfinite(log_p[..., EOS]).all())

    def test_cached_prefixes_and_masked_positions_agree(self):
        tokens = torch.tensor([[BOS, token(3, START), SEP, token(40, HAND)]])
        conditions = torch.tensor([[5.0, 40 / 90]])
        whole = self.model(tokens, conditions)
        torch.testing.assert_close(self.model(tokens[:, :3], conditions), whole[:, :3])
        mask = torch.tensor([[False, False, True, True]])
        torch.testing.assert_close(self.model(tokens, conditions, output_mask=mask), whole[mask])

    def test_kilter_sampler_with_rules_gives_schema_valid_climbs(self):
        generator = torch.Generator().manual_seed(0)
        climb = generate(self.model, BOARD, 5, 40, generator=generator)
        checks, _ = climb_checks(climb["holds"], Y_OF, max_holds=40)
        self.assertTrue(climb["ended_with_eos"] and checks["schema_valid"])


if __name__ == "__main__":
    unittest.main()

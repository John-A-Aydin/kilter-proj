"""Checks for experiments/conv_transformer_model.py: the board lattice, the exact convolution, and the model."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from kilter.data import BOS, FINISH, FOOT, HAND, PAD, SEP, START, Board  # noqa: E402
from kilter.model import ClimbTransformer  # noqa: E402
from kilter.sampling import generate  # noqa: E402
from conv_transformer_model import BoardGrid, ConvClimbTransformer, ConvTransformerConfig  # noqa: E402

BOARD = Board.from_csv(ROOT / "data" / "training" / "hold_vocabulary.csv")
GRID = BoardGrid(BOARD)


def token(dense, role):
    return Board.token(dense, role)


def small(**overrides):
    return ConvTransformerConfig("test", **{"d_model": 32, "n_layers": 2, "n_heads": 2, "dropout": 0.0,
                                            "conv_channels": 3, "kernel": 23, **overrides})


class GridTest(unittest.TestCase):
    def test_lattice_is_35_columns_by_38_rows(self):
        self.assertEqual((GRID.rows, GRID.columns), (38, 35))
        cells = set(zip(GRID.row.tolist(), GRID.column.tolist()))
        self.assertEqual(len(cells), len(BOARD.holds))
        # raw_y 12, 140 and 148 have no holds.
        self.assertEqual(sorted(set(range(38)) - set(GRID.row.tolist())), [2, 34, 36])
        self.assertEqual(sorted(set(GRID.column.tolist())), list(range(35)))


class ConvolutionTest(unittest.TestCase):
    def check_against_conv2d(self, kernel):
        torch.manual_seed(0)
        model = ConvClimbTransformer(small(kernel=kernel), BOARD.features(6), 42, GRID).eval()
        body = model.body
        rng = np.random.default_rng(kernel)
        holds = rng.choice(len(BOARD.holds), 12, replace=False)
        roles = [START, START, HAND, HAND, HAND, HAND, FINISH, FOOT, FOOT, FOOT, FOOT, FOOT]
        tokens = [BOS, token(holds[0], START), SEP] + [token(h, r) for h, r in zip(holds[1:], roles[1:])]
        with torch.no_grad():
            responses = body.responses(torch.tensor([tokens]))[0]
            weight = body.weight.view(body.channels, 4, kernel, kernel)
            for t in (0, 1, 2, 6, len(tokens) - 1):
                picture = torch.from_numpy(GRID.picture(tokens[:t + 1]))[None]
                image = F.conv2d(picture, weight, body.bias, padding=kernel // 2)[0]
                expected = image[:, torch.from_numpy(GRID.row), torch.from_numpy(GRID.column)].T
                torch.testing.assert_close(responses[t], expected, rtol=1e-5, atol=1e-5)

    def test_cumulative_stamps_equal_conv2d_on_the_board_picture(self):
        self.check_against_conv2d(23)

    def test_small_kernel_orientation(self):
        self.check_against_conv2d(5)

    def test_even_kernel_is_refused(self):
        with self.assertRaises(ValueError):
            ConvClimbTransformer(small(kernel=22), BOARD.features(6), 42, GRID)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ConvClimbTransformer(small(), BOARD.features(6), 42, GRID).eval()
        with torch.no_grad():
            self.model.body.readout.weight.normal_(std=0.5)
        self.tokens = torch.tensor([[BOS, token(3, START), SEP, token(40, HAND), token(100, HAND), token(200, FINISH)]])
        self.conditions = torch.tensor([[5.0, 40 / 90]])

    def test_no_channels_is_the_transformer(self):
        torch.manual_seed(1)
        plain = ClimbTransformer(small(), BOARD.features(6), 42).eval()
        control = ConvClimbTransformer(small(conv_channels=0), BOARD.features(6), 42, GRID).eval()
        control.load_state_dict(plain.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(control(self.tokens, self.conditions), plain(self.tokens, self.conditions))

    def test_convolution_changes_the_logits(self):
        with torch.no_grad():
            body = self.model.body.responses(self.tokens)
        self.assertGreater(float(body[0, -1].abs().max()), 0.0)

    def test_padding_and_later_tokens_do_not_change_earlier_logits(self):
        longer = torch.cat([self.tokens, torch.tensor([[token(300, FOOT), PAD, PAD]])], dim=1)
        with torch.no_grad():
            torch.testing.assert_close(self.model(longer, self.conditions)[:, :6], self.model(self.tokens, self.conditions))

    def test_output_mask_selects_the_same_logits(self):
        mask = torch.tensor([[False, False, True, True, False, True]])
        with torch.no_grad():
            full = self.model(self.tokens, self.conditions)
            torch.testing.assert_close(self.model(self.tokens, self.conditions, output_mask=mask), full[mask])

    def test_specials_get_no_convolution_logit(self):
        with torch.no_grad():
            hidden, _ = self.model.hidden(self.tokens, self.conditions)
            extra = self.model.body(self.tokens, hidden)
        self.assertTrue(bool((extra[..., :4] == 0).all()))

    def test_cached_stamps_follow_weight_updates(self):
        with torch.no_grad():
            before = self.model(self.tokens, self.conditions)
            self.model.body.weight.add_(0.5)
            after = self.model(self.tokens, self.conditions)
        self.assertFalse(torch.allclose(before, after))
        self.model.train()
        fresh = self.model(self.tokens, self.conditions)
        torch.testing.assert_close(fresh.detach(), after)

    def test_gradients_reach_the_kernel(self):
        self.model.train()
        logits = self.model(self.tokens, self.conditions, output_mask=self.tokens != PAD)
        logits.logsumexp(-1).sum().backward()
        self.assertGreater(float(self.model.body.weight.grad.abs().sum()), 0.0)

    def test_fine_tuning_board_read_equals_the_responses_after_the_last_hold(self):
        from graders import FineTuneConfig
        from conv_finetune_grader import ConvFineTunedGenerator
        grader = ConvFineTunedGenerator(FineTuneConfig("test", loss="ce"), self.model).eval()
        holds = torch.tensor([[token(3, START), token(40, HAND), token(200, FINISH)],
                              [token(5, START), token(90, FINISH), PAD]])
        tokens = torch.cat([torch.tensor([[BOS, SEP]] * 2), holds], dim=1)
        with torch.no_grad():
            responses = self.model.body.responses(tokens)
            last = responses[torch.arange(2), (tokens != PAD).sum(1) - 1]
            detectors = F.gelu(last)
            torch.testing.assert_close(grader.board(tokens), torch.cat([detectors.mean(1), detectors.amax(1)], 1))
            self.assertEqual(grader(holds, torch.tensor([0.4, 0.5])).shape, (2, 17))

    def test_cached_stamps_follow_in_place_averaging(self):
        # graders.EMA updates its copy with torch._foreach_lerp_; the stamp cache must see it.
        with torch.no_grad():
            before = self.model.body.stamps().clone()
            torch._foreach_lerp_([self.model.body.weight], [torch.zeros_like(self.model.body.weight)], 0.5)
            torch.testing.assert_close(self.model.body.stamps(), before * 0.5)

    def test_generates_with_the_decoding_rules(self):
        generator = torch.Generator().manual_seed(0)
        climb = generate(self.model, BOARD, 5, 40, given=[(BOARD.holds[3], START)], generator=generator)
        self.assertEqual(climb["holds"][0]["given"], True)
        self.assertGreaterEqual(len(climb["holds"]), 1)


if __name__ == "__main__":
    unittest.main()

"""Checks for experiments/conv_transformer_model.py: the lattice, metric basis, feedback, ONNX path, and pooling."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from kilter.data import BOS, EOS, FINISH, FOOT, HAND, PAD, SEP, START, Board  # noqa: E402
from kilter.export_web import NextToken  # noqa: E402
from kilter.model import ClimbTransformer  # noqa: E402
from kilter.sampling import generate  # noqa: E402
from conv_transformer_model import (ROLES, SPECIALS, BoardGrid, ConvClimbTransformer,  # noqa: E402
                                    ConvTransformerConfig, evaluate_spatial_basis, optimizer_for)

BOARD = Board.from_csv(ROOT / "data" / "training" / "hold_vocabulary.csv")
GRID = BoardGrid(BOARD)


def token(dense, role):
    return Board.token(dense, role)


def small(**overrides):
    return ConvTransformerConfig("test", **{"d_model": 32, "n_layers": 2, "n_heads": 2, "dropout": 0.0,
                                            "conv_channels": 4, "kernel": 23, **overrides})


class GridTest(unittest.TestCase):
    def test_lattice_is_35_columns_by_38_rows(self):
        self.assertEqual((GRID.rows, GRID.columns), (38, 35))
        cells = set(zip(GRID.row.tolist(), GRID.column.tolist()))
        self.assertEqual(len(cells), len(BOARD.holds))
        # raw_y 12, 140 and 148 have no holds.
        self.assertEqual(sorted(set(range(38)) - set(GRID.row.tolist())), [2, 34, 36])
        self.assertEqual(sorted(set(GRID.column.tolist())), list(range(35)))


class ConvolutionTest(unittest.TestCase):
    def check_against_explicit_metric_basis(self, kernel):
        torch.manual_seed(0)
        model = ConvClimbTransformer(small(kernel=kernel), BOARD.features(6), 42, GRID).eval()
        body = model.body
        rng = np.random.default_rng(kernel)
        holds = rng.choice(len(BOARD.holds), 12, replace=False)
        roles = [START, START, HAND, HAND, HAND, HAND, FINISH, FOOT, FOOT, FOOT, FOOT, FOOT]
        tokens = [BOS, token(holds[0], START), SEP] + [token(h, r) for h, r in zip(holds[1:], roles[1:])]
        half_span = ((kernel - 1) // 2 + 0.5) * 4.0

        with torch.no_grad():
            responses = body.responses(torch.tensor([tokens]))[0]
            kt = body.kernel_table()
            base_bias = body.meta_proj(body.slot_meta[0])
            dx_all = GRID.x_in[:, None] - GRID.x_in[None, :]
            dy_all = GRID.y_in[:, None] - GRID.y_in[None, :]
            bs, ba = evaluate_spatial_basis(dx_all.ravel(), dy_all.ravel(), half_span)
            bs = torch.from_numpy(bs).view(body.n_holds, body.n_holds, -1)
            ba = torch.from_numpy(ba).view(body.n_holds, body.n_holds, -1)
            for t in (0, 1, 2, 6, len(tokens) - 1):
                expected = base_bias.clone()
                for tok in tokens[:t + 1]:
                    if tok >= SPECIALS:
                        p, role = divmod(int(tok) - SPECIALS, ROLES)
                        inside = (np.abs(dx_all[p]) <= half_span + 1e-4) & (np.abs(dy_all[p]) <= half_span + 1e-4)
                        inside[p] = False
                        sym = (bs[p] @ body.weight_sym[:, role * body.n_sym:(role + 1) * body.n_sym])
                        anti = (ba[p] @ body.weight_anti[:, role * body.n_anti:(role + 1) * body.n_anti])
                        step = torch.cat([sym, anti], dim=-1)
                        expected[torch.from_numpy(inside)] += step[torch.from_numpy(inside)]
                torch.testing.assert_close(responses[t], expected, rtol=1e-4, atol=1e-4)
            self.assertEqual(kt.shape, (ROLES * body.n_unique + 1, body.channels))
            torch.testing.assert_close(kt[-1], torch.zeros(body.channels))

    def test_cumulative_stamps_equal_explicit_metric_basis_23(self):
        self.check_against_explicit_metric_basis(23)

    def test_small_kernel_metric_basis_5(self):
        self.check_against_explicit_metric_basis(5)

    def test_no_dead_offsets_and_zero_self_interaction(self):
        model = ConvClimbTransformer(small(), BOARD.features(6), 42, GRID).eval()
        body = model.body
        self.assertEqual(body.n_unique, 264)
        p = torch.arange(body.n_holds)
        for role in range(ROLES):
            self.assertTrue(bool((body.index[SPECIALS + ROLES * p + role, p] == ROLES * body.n_unique).all()))
        self.assertTrue(bool((body.index[:SPECIALS] == ROLES * body.n_unique).all()))

    def test_lr_symmetry_sector_factorization(self):
        model = ConvClimbTransformer(small(conv_channels=8), BOARD.features(6), 42, GRID).eval()
        body = model.body
        offs = body.unique_offsets.numpy()
        lookup = {(round(float(x), 3), round(float(y), 3)): i for i, (x, y) in enumerate(offs)}
        with torch.no_grad():
            kt = body.kernel_table()[:ROLES * body.n_unique].view(ROLES, body.n_unique, body.channels)
            checked = 0
            for (x, y), i in lookup.items():
                if x > 0 and (-x, y) in lookup:
                    j = lookup[(-x, y)]
                    torch.testing.assert_close(kt[:, i, :body.n_sym], kt[:, j, :body.n_sym], rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(kt[:, i, body.n_sym:], -kt[:, j, body.n_sym:], rtol=1e-5, atol=1e-5)
                    checked += 1
            self.assertGreater(checked, 100)

    def test_even_kernel_is_refused(self):
        with self.assertRaises(ValueError):
            ConvClimbTransformer(small(kernel=22), BOARD.features(6), 42, GRID)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ConvClimbTransformer(small(), BOARD.features(6), 42, GRID).eval()
        with torch.no_grad():
            for p in self.model.body.parameters():
                if p.dim() >= 2:
                    p.normal_(std=0.2)
                else:
                    p.uniform_(-0.1, 0.1)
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
            torch.testing.assert_close(self.model(longer, self.conditions)[:, :6], self.model(self.tokens, self.conditions),
                                       rtol=1e-4, atol=1e-4)

    def test_output_mask_selects_the_same_logits_and_handles_empty_mask(self):
        mask = torch.tensor([[False, False, True, True, False, True]])
        with torch.no_grad():
            full = self.model(self.tokens, self.conditions)
            torch.testing.assert_close(self.model(self.tokens, self.conditions, output_mask=mask), full[mask],
                                       rtol=1e-4, atol=1e-4)
            empty = self.model(self.tokens, self.conditions, output_mask=torch.zeros_like(mask))
            self.assertEqual(empty.shape, (0, self.model.vocab_size))

    def test_non_eos_specials_get_no_convolution_logit_and_eos_responds(self):
        with torch.no_grad():
            hidden, _ = self.model.hidden(self.tokens, self.conditions)
            extra = self.model.body(self.tokens, hidden, conditions=self.conditions)
            empty_extra = self.model.body(torch.tensor([[BOS, SEP]]), hidden[:, :2], conditions=self.conditions)
        for special in (PAD, BOS, SEP):
            self.assertTrue(bool((extra[..., special] == 0).all()))
        self.assertFalse(torch.allclose(extra[0, -1, EOS], empty_extra[0, -1, EOS]))

    def test_wall_angle_and_boundary_metadata_affect_body(self):
        edge_hold = int(np.argmin(GRID.x_in + GRID.y_in))
        interior_hold = int(np.argmin((GRID.x_in - 68.0) ** 2 + (GRID.y_in - 74.0) ** 2))
        with torch.no_grad():
            empty_resp = self.model.body.responses(torch.tensor([[BOS, SEP]]))[0, -1]
            self.assertFalse(torch.allclose(empty_resp[edge_hold], empty_resp[interior_hold]))
            shallow = self.model.body(self.tokens, *self.model.hidden(self.tokens, torch.tensor([[5.0, 0.0]]))[:1],
                                      conditions=torch.tensor([[5.0, 0.0]]))
            steep = self.model.body(self.tokens, *self.model.hidden(self.tokens, torch.tensor([[5.0, 60 / 90]]))[:1],
                                    conditions=torch.tensor([[5.0, 60 / 90]]))
            self.assertFalse(torch.allclose(shallow, steep))

    def test_cached_tables_follow_weight_updates(self):
        with torch.no_grad():
            before = self.model(self.tokens, self.conditions)
            self.model.body.weight_sym.add_(0.5)
            after_sym = self.model(self.tokens, self.conditions)
            self.model.body.weight_anti.add_(0.5)
            after_anti = self.model(self.tokens, self.conditions)
        self.assertFalse(torch.allclose(before, after_sym))
        self.assertFalse(torch.allclose(after_sym, after_anti))
        self.model.train()
        fresh = self.model(self.tokens, self.conditions)
        torch.testing.assert_close(fresh.detach(), after_anti, rtol=1e-5, atol=1e-5)

    def test_gradients_reach_all_convolution_parameters(self):
        self.model.train()
        logits = self.model(self.tokens, self.conditions, output_mask=self.tokens != PAD)
        logits.logsumexp(-1).sum().backward()
        for name, param in self.model.body.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(float(param.grad.abs().sum()), 0.0, name)

    def test_next_token_logits_and_onnx_export_parity_without_extra_cumsum(self):
        import onnx
        import onnxruntime as ort

        with torch.no_grad():
            expected = self.model(self.tokens, self.conditions)[:, -1, :]
            fast = self.model.next_token_logits(self.tokens, self.conditions)
            torch.testing.assert_close(fast, expected, rtol=1e-5, atol=1e-5)

        control = ConvClimbTransformer(small(conv_channels=0), BOARD.features(6), 42, GRID).eval()
        with tempfile.TemporaryDirectory() as tmp:
            ctrl_onnx = Path(tmp) / "ctrl.onnx"
            conv_onnx = Path(tmp) / "conv.onnx"
            torch.onnx.export(NextToken(control), (self.tokens[:, :4], self.conditions), str(ctrl_onnx), dynamo=False,
                              input_names=["tokens", "conditions"], output_names=["logits"],
                              dynamic_axes={"tokens": {1: "sequence"}}, opset_version=17, external_data=False)
            torch.onnx.export(NextToken(self.model), (self.tokens[:, :4], self.conditions), str(conv_onnx), dynamo=False,
                              input_names=["tokens", "conditions"], output_names=["logits"],
                              dynamic_axes={"tokens": {1: "sequence"}}, opset_version=17, external_data=False)
            onnx.checker.check_model(str(conv_onnx))
            ctrl_cumsums = sum(1 for n in onnx.load(str(ctrl_onnx)).graph.node if n.op_type == "CumSum")
            conv_cumsums = sum(1 for n in onnx.load(str(conv_onnx)).graph.node if n.op_type == "CumSum")
            self.assertEqual(conv_cumsums, ctrl_cumsums)

            sess = ort.InferenceSession(str(conv_onnx), providers=["CPUExecutionProvider"])
            for seq in (self.tokens[:, :4], self.tokens):
                out = sess.run(None, {"tokens": seq.numpy(), "conditions": self.conditions.numpy()})[0]
                with torch.no_grad():
                    ref = self.model(seq, self.conditions)[:, -1, :].numpy()
                np.testing.assert_allclose(out, ref, atol=1e-4, rtol=1e-4)

    def test_fine_tuning_board_read_uses_role_grouped_occupied_pooling(self):
        from graders import FineTuneConfig
        from conv_finetune_grader import ConvFineTunedGenerator
        grader = ConvFineTunedGenerator(FineTuneConfig("test", loss="ce"), self.model).eval()
        holds = torch.tensor([[token(0, START), token(40, HAND), token(200, FINISH)],
                              [token(5, START), token(90, FINISH), PAD]])
        tokens = torch.cat([torch.tensor([[BOS, SEP]] * 2), holds], dim=1)
        conds = torch.stack([torch.tensor([-1.0, -1.0]), torch.tensor([0.4, 0.5])], dim=1)
        with torch.no_grad():
            bf = self.model.body.board_features(tokens, conditions=conds)
            self.assertEqual(bf.shape, (2, 8 * self.model.body.channels))
            torch.testing.assert_close(grader.board(tokens, conds), bf)
            self.assertEqual(grader(holds, torch.tensor([0.4, 0.5])).shape, (2, 17))
            # Regression check: special tokens (slot 0) must not erase a real hold at hold index 0.
            self.assertGreater(float(bf[0, 2 * self.model.body.channels:3 * self.model.body.channels].abs().max()), 0.0)

    def test_cached_stamps_follow_in_place_averaging(self):
        with torch.no_grad():
            before_sym = self.model.body.stamps().clone()
            torch._foreach_lerp_([self.model.body.weight_sym, self.model.body.weight_anti],
                                 [torch.zeros_like(self.model.body.weight_sym),
                                  torch.zeros_like(self.model.body.weight_anti)], 0.5)
            after = self.model.body.stamps()
            self.assertFalse(torch.allclose(before_sym, after))
            torch.testing.assert_close(after, before_sym * 0.5, rtol=1e-5, atol=1e-5)

    def test_optimizer_exempts_1d_biases_from_weight_decay(self):
        opt = optimizer_for(self.model, 1e-3, (0.9, 0.98), 0.01)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        self.assertTrue(all(p.dim() >= 2 for p in opt.param_groups[0]["params"]))
        self.assertTrue(all(p.dim() < 2 for p in opt.param_groups[1]["params"]))

    def test_generates_with_the_decoding_rules(self):
        generator = torch.Generator().manual_seed(0)
        climb = generate(self.model, BOARD, 5, 40, given=[(BOARD.holds[3], START)], generator=generator)
        self.assertEqual(climb["holds"][0]["given"], True)
        self.assertGreaterEqual(len(climb["holds"]), 1)


if __name__ == "__main__":
    unittest.main()

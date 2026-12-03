"""Checks for the multi-board data and decoding rules (experiments/multiboard_model.py)."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from kilter.data import EXCLUDED, FOOT, Board, ClimbDataset, Collator  # noqa: E402
from kilter.sampling import LegalTokens  # noqa: E402
from conv_transformer import generation_data  # noqa: E402
from conv_transformer_model import (ROLES, SPECIALS, BoardGrid, BodyConvolution,  # noqa: E402
                                    ConvTransformerConfig, evaluate_spatial_basis)
from multiboard_kilter import KilterMultiBoardModel  # noqa: E402
from multiboard_model import (LAYOUTS, MultiBoardConvTransformer, MultiBodyConvolution, MultiGrid,  # noqa: E402
                              MultiLegal, load_data)


class MultiBoardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kilter = generation_data()
        cls.data = load_data(cls.kilter)

    def test_kilter_rows_are_unchanged(self):
        k, a = self.kilter["arrays"], self.data["arrays"]
        n = len(k["splits"])
        np.testing.assert_array_equal(a["tokens"][:len(k["tokens"])], k["tokens"])
        np.testing.assert_array_equal(a["offsets"][:n + 1], k["offsets"])
        np.testing.assert_array_equal(a["splits"][:n], k["splits"])
        np.testing.assert_array_equal(a["conditions"][:n, :2], k["conditions"])
        self.assertTrue((a["layouts"][:n] == 0).all() and (a["layouts"][n:] > 0).all())
        self.assertEqual(self.data["board"].holds[:len(self.kilter["board"].holds)], list(self.kilter["board"].holds))

    def test_every_layout_has_rows_in_every_split(self):
        for key, counts in self.data["multiboard"]["rows"].items():
            for split in ("train", "validation", "test"):
                self.assertGreater(counts[split], 1000, (key, split))

    def test_offsets_cover_the_tokens(self):
        a = self.data["arrays"]
        self.assertEqual(a["offsets"][-1], len(a["tokens"]))
        self.assertEqual(len(a["offsets"]), len(a["splits"]) + 1)

    def test_kilter_rules_match_the_kilter_only_rules_on_kilter_climbs(self):
        legal = MultiLegal(self.data["board"], self.data["hold_layouts"], 40, "cpu")
        kilter_legal = LegalTokens(self.kilter["board"], 40, "cpu")
        rows = ClimbDataset(self.kilter["arrays"], 1)
        x, _, _, _ = Collator(mode="starts")([rows[i] for i in range(64)])
        kilter_vocab = self.kilter["board"].vocab_size
        mine = legal.fixed(0)(x)
        np.testing.assert_array_equal(mine[..., :kilter_vocab].numpy(), kilter_legal(x).numpy())
        self.assertFalse(mine[..., kilter_vocab:].any())

    def test_each_layout_allows_only_its_holds_and_moonboard_no_feet(self):
        legal = MultiLegal(self.data["board"], self.data["hold_layouts"], 40, "cpu")
        layouts = np.repeat(self.data["hold_layouts"], 4)
        roles = np.tile(np.arange(4), len(self.data["hold_layouts"]))
        for i, (board, _) in enumerate(LAYOUTS):
            allowed = legal.allowed[i, 4:].numpy()
            self.assertTrue((layouts[allowed] == i).all())
            if board == "moonboard":
                self.assertFalse(allowed[roles == FOOT].any())

    def test_new_rows_satisfy_their_own_rules(self):
        a = self.data["arrays"]
        legal = MultiLegal(self.data["board"], self.data["hold_layouts"], 40, "cpu")
        n = len(self.kilter["arrays"]["splits"])
        for start in (n, n + 100_000, n + 300_000):
            rows = [(a["tokens"][a["offsets"][i]:a["offsets"][i + 1]], a["conditions"][i], 1) for i in range(start, start + 32)
                    if a["splits"][i] != EXCLUDED]
            x, y, conditions, _ = Collator(mode="scratch")(rows)
            allowed = legal(x, conditions[:, 2:].argmax(1))
            targets = y.clamp(min=0)
            picked = allowed.gather(2, targets.unsqueeze(2)).squeeze(2)
            self.assertTrue(bool(picked[y != 0].all()), start)


    def conv_pair(self):
        torch.manual_seed(0)
        grid = MultiGrid(self.data["board"], self.data["hold_layouts"])
        multi = MultiBodyConvolution(grid, 4, 23, 8, 0.0).eval()
        return grid, multi

    def rows_of(self, layout, count=16):
        a = self.data["arrays"]
        rows = np.flatnonzero((a["layouts"] == layout) & (a["splits"] != EXCLUDED))[:count]
        x, _, conditions, _ = Collator(mode="scratch")([(a["tokens"][a["offsets"][i]:a["offsets"][i + 1]], a["conditions"][i], 1)
                                                         for i in rows])
        return x, conditions

    def test_kilter_convolution_matches_the_kilter_only_convolution(self):
        grid, multi = self.conv_pair()
        kilter = BodyConvolution(BoardGrid(self.kilter["board"]), 4, 23, 8, 0.0).eval()
        kilter.load_state_dict(multi.state_dict())
        x, _ = self.rows_of(0)
        hidden = torch.randn(*x.shape, 8)
        cond = torch.tensor([[5.0, 40 / 90]] * len(x))
        layouts = torch.zeros(len(x), dtype=torch.long)
        with torch.no_grad():
            mine = multi(x, hidden, layouts, conditions=cond)
            theirs = kilter(x, hidden, conditions=cond)
            torch.testing.assert_close(multi.token_feedback(x), kilter.token_feedback(x), rtol=1e-4, atol=1e-4)
        n = kilter.n_holds * ROLES + SPECIALS
        torch.testing.assert_close(mine[..., :n], theirs, rtol=1e-4, atol=1e-4)
        self.assertFalse(mine[..., n:].any())

    def test_other_layouts_match_continuous_metric_kernel_sum(self):
        grid, multi = self.conv_pair()
        half_span = 46.0
        with torch.no_grad():
            for layout in (2, 5):                                    # Tension 2 Mirror, MoonBoard 2024
                holds = grid.holds[layout]
                x, _ = self.rows_of(layout, 4)
                layouts = torch.full((len(x),), layout, dtype=torch.long)
                responses = multi.responses(x, layouts=layouts)      # [batch, length, slots, channels]
                hx, hy = grid.x_in[holds], grid.y_in[holds]
                dx = hx[:, None] - hx[None, :]
                dy = hy[:, None] - hy[None, :]
                bs, ba = evaluate_spatial_basis(dx.ravel(), dy.ravel(), half_span)
                bs = torch.from_numpy(bs).view(len(holds), len(holds), -1)
                ba = torch.from_numpy(ba).view(len(holds), len(holds), -1)
                bias = multi.meta_proj(multi.slot_meta[layout, :len(holds)])
                pos_of = {int(h): idx for idx, h in enumerate(holds)}
                for b in range(len(x)):
                    expected = bias.clone()
                    for tok in x[b].tolist():
                        if tok >= SPECIALS:
                            h, role = divmod(tok - SPECIALS, ROLES)
                            p = pos_of[h]
                            inside = (np.abs(dx[p]) <= half_span + 1e-4) & (np.abs(dy[p]) <= half_span + 1e-4)
                            inside[p] = False
                            sym = bs[p] @ multi.weight_sym[:, role * multi.n_sym:(role + 1) * multi.n_sym]
                            anti = ba[p] @ multi.weight_anti[:, role * multi.n_anti:(role + 1) * multi.n_anti]
                            expected[torch.from_numpy(inside)] += torch.cat([sym, anti], dim=-1)[torch.from_numpy(inside)]
                    torch.testing.assert_close(responses[b, -1, :len(holds)], expected, rtol=1e-4, atol=1e-4)

    def test_moonboard_preserves_sub_inch_spacing_without_quantization(self):
        grid, multi = self.conv_pair()
        # MoonBoard 2016+ has 7.874in typical row spacing and 8.661in seam spacing (both snapped to 2 cells = 8in before).
        self.assertEqual(multi.n_unique, 494)
        mb_holds = grid.holds[5]
        mb_dx = grid.x_in[mb_holds][:, None] - grid.x_in[mb_holds][None, :]
        mb_dy = grid.y_in[mb_holds][:, None] - grid.y_in[mb_holds][None, :]
        small_dy = sorted({round(float(v), 2) for v in np.abs(mb_dy[(np.abs(mb_dx) < 1.0) & (np.abs(mb_dy) > 1.0) & (np.abs(mb_dy) < 10.0)])})
        self.assertEqual(len(small_dy), 2)
        self.assertAlmostEqual(small_dy[0], 7.87, delta=0.05)
        self.assertAlmostEqual(small_dy[1], 8.66, delta=0.05)
        # Ensure MoonBoard (layout 5) and Kilter (layout 0) assign distinct metric offset IDs in `index`.
        p787, q787 = np.argwhere((np.abs(mb_dx) < 0.1) & (np.abs(mb_dy - small_dy[0]) < 0.1))[0]
        p866, q866 = np.argwhere((np.abs(mb_dx) < 0.1) & (np.abs(mb_dy - small_dy[1]) < 0.1))[0]
        idx787 = int(multi.index[SPECIALS + ROLES * mb_holds[p787], grid.slot[mb_holds[q787]]])
        idx866 = int(multi.index[SPECIALS + ROLES * mb_holds[p866], grid.slot[mb_holds[q866]]])
        self.assertNotEqual(idx787, idx866)

    def test_kilter_multiboard_wrapper_matches_full_model_exactly(self):
        torch.manual_seed(0)
        cfg = ConvTransformerConfig("test", d_model=32, n_layers=2, n_heads=2, dropout=0.0, conv_channels=4, kernel=23)
        grid = MultiGrid(self.data["board"], self.data["hold_layouts"])
        features = self.data["board"].features(6)
        full = MultiBoardConvTransformer(cfg, features, 42, grid).eval()
        kilter_only = KilterMultiBoardModel(full, self.kilter["board"]).eval()
        x, _ = self.rows_of(0, 4)
        cond = torch.tensor([[5.0, 40 / 90]] * len(x))
        onehot = torch.zeros(len(x), len(LAYOUTS))
        onehot[:, 0] = 1.0
        full_cond = torch.cat([cond, onehot], dim=1)
        with torch.no_grad():
            expected = full(x, full_cond)[..., :kilter_only.vocab_size]
            actual = kilter_only(x, cond)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(kilter_only.next_token_logits(x, cond), expected[:, -1, :], rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()

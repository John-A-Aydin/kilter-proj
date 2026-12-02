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
from conv_transformer_model import ROLES, SPECIALS, BoardGrid, BodyConvolution  # noqa: E402
from multiboard_model import LAYOUTS, MultiBodyConvolution, MultiGrid, MultiLegal, load_data  # noqa: E402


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
        with torch.no_grad():
            mine = multi(x, hidden, torch.zeros(len(x), dtype=torch.long))
            theirs = kilter(x, hidden)
        n = kilter.n_holds * ROLES + SPECIALS
        torch.testing.assert_close(mine[..., :n], theirs, rtol=1e-4, atol=1e-4)
        self.assertFalse(mine[..., n:].any())

    def test_other_layouts_match_a_2d_convolution_of_their_picture(self):
        grid, multi = self.conv_pair()
        for layout in (2, 5):                                        # Tension 2 Mirror, MoonBoard 2024
            holds = grid.holds[layout]
            x, _ = self.rows_of(layout, 4)
            with torch.no_grad():
                responses = multi.responses(x)                       # [batch, length, slots, channels]
            rows, columns = grid.row[holds].max() + 1, grid.column[holds].max() + 1
            weight = multi.weight.detach().view(4, ROLES, 23, 23)
            for b in range(len(x)):
                picture = torch.zeros(1, ROLES, rows, columns)
                for t in x[b].tolist():
                    if t >= SPECIALS:
                        hold, role = divmod(t - SPECIALS, ROLES)
                        picture[0, role, grid.row[hold], grid.column[hold]] = 1.0
                full = torch.nn.functional.conv2d(picture, weight, multi.bias.detach(), padding=11)[0]
                expected = full[:, grid.row[holds], grid.column[holds]].T
                torch.testing.assert_close(responses[b, -1, :len(holds)], expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()

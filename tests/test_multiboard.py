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
from multiboard_model import LAYOUTS, MultiLegal, load_data  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()

"""Checks for the GenClimb baseline in experiments/: its token layout, sequences, decoding rules and sampler."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from genclimb_baseline import parse, sample  # noqa: E402
from genclimb_model import (EOS, PAD, SOS, GenClimb, GenClimbConfig, LegalTokens, Vocabulary,  # noqa: E402
                            collate)
from kilter.data import FINISH, FOOT, HAND, START, Board  # noqa: E402
from kilter.quality import climb_checks  # noqa: E402

BOARD = Board.from_csv(ROOT / "data" / "training" / "hold_vocabulary.csv")
VOCAB = Vocabulary(BOARD, [0, 40, 70])
# A climb as (dense hold, role) pairs in GenClimb's order, increasing placement id.
CLIMB = [(3, START), (7, FOOT), (40, HAND), (41, START), (200, FINISH)]


class VocabularyTest(unittest.TestCase):
    def test_layout_follows_genclimb(self):
        self.assertEqual(VOCAB.tokens[:3], ["<SOS>", "<EOS>", "<PAD>"])
        self.assertEqual((SOS, EOS, PAD), (0, 1, 2))
        self.assertEqual(VOCAB.tokens[VOCAB.first_hold], f"p{BOARD.holds[0]}")
        self.assertEqual([VOCAB.tokens[VOCAB.token_of_role[r]] for r in (START, HAND, FINISH, FOOT)], ["r12", "r13", "r14", "r15"])
        self.assertEqual(len(VOCAB), 3 + 476 + 4 + 17 + 1 + 3)

    def test_source_has_the_angle_only_when_asked(self):
        self.assertEqual([VOCAB.tokens[t] for t in VOCAB.source(5, 40, False)], ["12 x 12 with kickboard Square", "V5"])
        self.assertEqual([VOCAB.tokens[t] for t in VOCAB.source(5, 40, True)], ["12 x 12 with kickboard Square", "V5", "a40"])

    def test_decoder_input_and_label_are_shifted_and_padded(self):
        short, long = VOCAB.target(CLIMB[:2]), VOCAB.target(CLIMB)
        src, tgt, label = collate([(VOCAB.source(3, 40, True), short), (VOCAB.source(3, 40, True), long)], "cpu")
        self.assertEqual(tgt[1].tolist(), [SOS, *long])
        self.assertEqual(label[1].tolist(), [*long, EOS])
        self.assertEqual(tgt[0].tolist(), [SOS, *short] + [PAD] * (len(long) - len(short)))
        self.assertEqual(label[0].tolist(), [*short, EOS] + [PAD] * (len(long) - len(short)))

    def test_parse_reads_pairs_and_flags_broken_sequences(self):
        self.assertEqual(parse(VOCAB, [*VOCAB.target(CLIMB), EOS]), (CLIMB, True))
        role_first = [VOCAB.token_of_role[HAND], *VOCAB.target(CLIMB)]
        self.assertEqual(parse(VOCAB, role_first), (CLIMB, False))
        self.assertFalse(parse(VOCAB, VOCAB.target(CLIMB)[:-1])[1])  # a hold with no role
        self.assertFalse(parse(VOCAB, [*VOCAB.target(CLIMB), VOCAB.board])[1])  # a source token in the climb


class LegalTokensTest(unittest.TestCase):
    def setUp(self):
        self.legal = LegalTokens(VOCAB, 40, "cpu")
        _, self.tgt, self.label = collate([(VOCAB.source(3, 40, True), VOCAB.target(CLIMB))], "cpu")
        self.allowed = self.legal(self.tgt)[0]

    def test_every_token_of_a_real_climb_is_legal(self):
        for position, token in enumerate(self.label[0].tolist()):
            self.assertTrue(self.allowed[position, token], f"position {position}")

    def test_rules_bar_what_no_training_climb_does(self):
        hold = lambda dense: VOCAB.first_hold + dense
        # Before any hold: a hold, never a role or EOS.
        self.assertFalse(self.allowed[0, VOCAB.token_of_role[HAND]] or self.allowed[0, EOS])
        # After a hold: only its role.
        self.assertFalse(self.allowed[1, hold(50)] or self.allowed[1, EOS])
        # After hold 40 (position 5 reads its role): no lower id and no repeat.
        self.assertFalse(self.allowed[6, hold(7)] or self.allowed[6, hold(40)])
        self.assertTrue(self.allowed[6, hold(150)])
        # Hold 41 may be a second start; hold 200, after two starts, may not be a third.
        self.assertTrue(self.allowed[7, VOCAB.token_of_role[START]])
        self.assertFalse(self.allowed[9, VOCAB.token_of_role[START]])
        # EOS only once a finish is placed.
        self.assertFalse(self.allowed[8, EOS])
        self.assertTrue(self.allowed[10, EOS])

    def test_a_missing_finish_is_never_left_unplaceable(self):
        last = VOCAB.holds - 1
        _, tgt, _ = collate([(VOCAB.source(3, 40, False), VOCAB.target([(0, START), (last - 1, HAND)]))], "cpu")
        allowed = self.legal(tgt)[0]
        # Only the last hold is above hold last - 1, so the role of hold last - 1 cannot use up the finish's place;
        # and on the last hold, the only role left is finish.
        self.assertTrue(allowed[3, VOCAB.token_of_role[HAND]])
        _, tgt, _ = collate([(VOCAB.source(3, 40, False), VOCAB.target([(0, START), (last, FINISH)]))], "cpu")
        self.assertTrue(self.legal(tgt)[0][-1, EOS])
        _, tgt, _ = collate([(VOCAB.source(3, 40, False), [VOCAB.first_hold, VOCAB.token_of_role[START], VOCAB.first_hold + last])], "cpu")
        roles = self.legal(tgt)[0][-1]
        self.assertTrue(roles[VOCAB.token_of_role[FINISH]])
        self.assertFalse(roles[VOCAB.token_of_role[HAND]] or roles[VOCAB.token_of_role[FOOT]])


class SamplerTest(unittest.TestCase):
    def test_sampling_with_the_rules_always_ends_with_a_schema_valid_climb(self):
        torch.manual_seed(0)
        config = GenClimbConfig("test", angle=True, dim=32, num_heads=4, num_layers=1, ff_dim=32)
        model = GenClimb(config, len(VOCAB)).eval()
        sources = [VOCAB.source(5, 40, True)] * 8
        tokens, ended = sample(model, VOCAB, sources, LegalTokens(VOCAB, 40, "cpu"), torch.Generator().manual_seed(0), 40)
        y_of = {h: float(BOARD.y[i]) for i, h in enumerate(BOARD.holds)}
        self.assertTrue(all(ended))
        for row in tokens:
            pairs, well_formed = parse(VOCAB, row)
            holds = [{"hold_token": BOARD.holds[d], "hold_use_type": r} for d, r in pairs]
            self.assertTrue(well_formed)
            self.assertTrue(climb_checks(holds, y_of, max_holds=40)[0]["schema_valid"])
            self.assertEqual([d for d, _ in pairs], sorted({d for d, _ in pairs}))


if __name__ == "__main__":
    unittest.main()

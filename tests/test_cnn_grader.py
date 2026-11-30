"""Checks for experiments/cnn_grader.py: the board image and the network of Heijari (2026)."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from cnn_grader import GRADES, CNNConfig, HeijariCNN, Images  # noqa: E402
from kilter.data import FINISH, FOOT, HAND, START, Board  # noqa: E402

BOARD = Board.from_csv(ROOT / "data" / "training" / "hold_vocabulary.csv")


class ImageTest(unittest.TestCase):
    def setUp(self):
        self.images = Images(BOARD, "cpu")

    def test_every_hold_has_its_own_pixel(self):
        self.assertEqual((self.images.rows, self.images.columns), (38, 35))
        self.assertEqual(len(set(self.images.pixel.tolist())), len(BOARD.holds))

    def test_roles_go_to_the_thesis_channels_and_padding_is_empty(self):
        climb = [Board.token(3, START), Board.token(200, FINISH), Board.token(40, HAND), Board.token(7, FOOT)]
        image = self.images(torch.tensor([climb + [0, 0]]))[0]
        self.assertEqual(image.sum().item(), 4)
        self.assertEqual(image.sum((1, 2)).tolist(), [2.0, 1.0, 1.0])  # start and finish together, hands, feet
        pixel = self.images.pixel[200].item()
        self.assertEqual(image[0].flatten()[pixel].item(), 1.0)

    def test_the_top_of_the_board_is_the_first_row(self):
        top, bottom = int(BOARD.y.argmax()), int(BOARD.y.argmin())
        self.assertLess(self.images.pixel[top].item() // self.images.columns,
                        self.images.pixel[bottom].item() // self.images.columns)


class NetworkTest(unittest.TestCase):
    def test_output_is_one_score_per_grade_and_the_penalty_is_keras_l2(self):
        torch.manual_seed(0)
        model = HeijariCNN(CNNConfig(), 38, 35).eval()
        logits = model(torch.zeros(2, 3, 38, 35), torch.tensor([40 / 90, 0.5]))
        self.assertEqual(logits.shape, (2, GRADES))
        self.assertEqual(GRADES, 14)  # V0 to V13, as in the thesis
        self.assertAlmostEqual(model.penalty(0.005).item(), 0.005 * model.dense.weight.pow(2).sum().item(), places=4)


if __name__ == "__main__":
    unittest.main()

"""The full model with the hand-labelled hold types and grip directions as input features, for experiments/ablations.py.

``LabelledBoard`` wraps the combined board so ``features()`` appends, to every hold's fixed features,
kilter.hold_labels.label_features (type one-hot and grip multi-hot, 23 columns) and a column that is 1
for a labelled hold. Only Kilter holds are labelled (data/hold_labels.csv); every other board's holds
get zeros and a 0 flag. The features feed the transformer's geometry MLP, as in the single-board
``null_rule_16_labels`` model. Everything else, training and loading included, is
experiments/multiboard_model.py's, unchanged.

Run identities hash this file, multiboard_model.py and the labels file, so editing ablations.py (the
script) never invalidates a finished run.
"""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from generators import ROOT, run_identity
from kilter.identity import file_sha256
from kilter.hold_labels import FEATURE_NAMES, label_features, read_hold_labels
import multiboard_model
from multiboard_model import LAYOUTS, TRAINER as MULTIBOARD, layout_key, recipe

LABELS = ROOT / "data" / "hold_labels.csv"


class LabelledBoard:
    """The combined board with each hold's label features appended; every other attribute is the real board's."""

    def __init__(self, board, labels):
        self._board = board
        self._labels = labels

    def __getattr__(self, name):
        return getattr(self._board, name)

    def features(self, frequencies):
        base = self._board.features(frequencies)
        labels = np.zeros((len(base), self._labels.shape[1] + 1), dtype=np.float32)
        labels[:len(self._labels), :-1] = self._labels
        labels[:len(self._labels), -1] = 1.0
        return np.concatenate([base, labels], axis=1)


def with_labels(data, kilter_board):
    """``data`` whose board adds the Kilter hold labels. The combined board lists Kilter's holds first, in Kilter's order."""
    features = label_features(read_hold_labels(LABELS, kilter_board), kilter_board)
    combined = data["board"]
    if list(combined.holds[:len(kilter_board.holds)]) != list(kilter_board.holds):
        raise ValueError("The combined board does not start with Kilter's holds in Kilter's order")
    return {**data, "board": LabelledBoard(combined, features)}


def identity(config, seed, data, device):
    train = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("multiboard_hold_labels", {
        "model": asdict(config), "train": train, "multiboard_data_sha256": data["multiboard"]["sha256"],
        "layouts": [layout_key(*k) for k in LAYOUTS], "coordinate_frequencies": data["config"].model.coordinate_frequencies,
        "hold_labels": {"file": str(LABELS.relative_to(ROOT)), "sha256": file_sha256(LABELS), "columns": FEATURE_NAMES + ["labelled"]}},
        seed, data, device, [multiboard_model.__file__, __file__], {"torch": torch.__version__})


class WITH_LABELS:
    """generators.train_run's trainer; give it ``with_labels(data, kilter_board)``."""
    sources = (multiboard_model.__file__, __file__)
    identity = staticmethod(identity)
    train = staticmethod(MULTIBOARD.train)
    load = staticmethod(MULTIBOARD.load)
    config_dict = staticmethod(MULTIBOARD.config_dict)

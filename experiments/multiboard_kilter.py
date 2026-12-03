"""The multi-board convolution model on the Kilter board alone, for the website and the Kilter experiments.

experiments/multiboard.py trains ``body23_c32`` on Kilter, Tension and MoonBoard climbs together, with the
board layout as a condition. ``KilterMultiBoardModel`` is that model restricted to Kilter: Kilter's 1,908
tokens (the first tokens of the combined vocabulary), conditions (grade, angle / 90) with the Kilter
layout's one-hot appended inside the model, and the convolution on the Kilter board picture. Its inputs,
outputs and attributes are ``ConvClimbTransformer``'s, so every script written for experiments/
conv_transformer.py's models reads it unchanged. Other boards' holds are dropped: the decoding rules
forbid them on a Kilter climb, so dropping them before the softmax changes no score with the rules.

``KilterBodyConvolution`` gathers each token's stamp from the weight at run time instead of building
BodyConvolution's 1,908 x 15,232 stamp table on every call (``stamps()`` still builds it when asked).
experiments/export_multiboard_web.py checks that the Kilter model gives the multi-board model's logits
and its recorded Kilter validation score.
"""
import copy
from dataclasses import replace
import json

import torch

from conv_transformer_model import BoardGrid, BodyConvolution, ConvClimbTransformer
from generators import ROOT
from multiboard_model import LAYOUTS, TRAINER, load_data

SUMMARY = ROOT / "results" / "multiboard" / "summary_conv_nostop.json"
NAME = "multiboard_conv"


class KilterBodyConvolution(BodyConvolution):
    """Single-board Kilter BodyConvolution preserving dynamic-batch ONNX tracing and ``forward_last``."""


class KilterMultiBoardModel(ConvClimbTransformer):
    """The multi-board convolution model on Kilter alone: Kilter tokens, (grade, angle) conditions."""

    def __init__(self, full, kilter_board):
        n_holds = len(kilter_board.holds)
        config = full.config
        super().__init__(replace(config, conv_channels=0), full.hold_features[:n_holds].cpu().numpy(), full.max_len, None)
        self.config = config
        self.condition = copy.deepcopy(full.condition)
        self.body = KilterBodyConvolution(BoardGrid(kilter_board), config.conv_channels, config.kernel,
                                          config.d_model, config.dropout)
        layout = torch.zeros(1, len(LAYOUTS))
        layout[0, LAYOUTS.index(("kilter", 1))] = 1.0
        self.register_buffer("layout", layout, persistent=False)
        mine, theirs = self.state_dict(), full.state_dict()
        self.load_state_dict({key: theirs[key][:value.shape[0]] if theirs[key].shape != value.shape else theirs[key]
                              for key, value in mine.items()})

    def _full_conditions(self, conditions):
        return torch.cat([conditions, self.layout.expand(conditions.shape[0], -1)], dim=1)



def chosen_runs():
    """Seed -> run folder of the 16-epoch multi-board convolution runs, from results/multiboard/."""
    return {run["seed"]: ROOT / run["run"] for run in json.loads(SUMMARY.read_text())["runs"]}


class Loader:
    """Loads seeds of the Kilter model; the combined data (slow to build) is built once."""

    def __init__(self, kilter_data):
        self.kilter = kilter_data
        self._data = None

    def __call__(self, seed_or_run, device):
        run = chosen_runs()[seed_or_run] if isinstance(seed_or_run, int) else seed_or_run
        if self._data is None:
            self._data = load_data(self.kilter)
        full = TRAINER.load(run, self._data, device)
        model = KilterMultiBoardModel(full, self.kilter["board"]).to(device).eval()
        del full
        return model

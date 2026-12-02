"""Export the multi-board convolution model for the website, fixed to the Kilter board.

The website serves Kilter Original only. This takes the chosen multi-board run (experiments/multiboard.py,
``body23_c32`` on every board, 16 epochs, the seed with the lowest Kilter validation score) and builds the
same model restricted to Kilter:

- **Tokens** are Kilter's 1,908, which are the first tokens of the combined vocabulary, so the browser,
  its decoding rules and the real-climb catalogue are unchanged. Other boards' holds are dropped: the
  decoding rules forbid them on a Kilter climb, so dropping them before the softmax changes nothing.
- **Conditions** stay (grade, angle / 90); the model appends the Kilter layout's one-hot itself.
- **The convolution** gathers each token's stamp from the weight at run time (``KilterBodyConvolution``)
  instead of building BodyConvolution's 1,908 x 15,232 stamp table on every call.

Before exporting, the Kilter model is checked against the multi-board model: the same logits on Kilter
validation climbs, and the same Kilter validation ``selection_nll_rules`` as the run recorded. Then
kilter.export_web checks the ONNX file against PyTorch and writes the manifest, fixtures and real climbs.

    .venv/bin/python experiments/export_multiboard_web.py            # -> web/public/model/
"""
import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from conv_transformer import generation_data
from conv_transformer_model import ROLES, SPECIALS, BoardGrid, BodyConvolution, ConvClimbTransformer
from generators import ROOT
from kilter.data import ClimbDataset, Collator
from kilter.experiment import SPLIT_IDS, evaluate_grades
from kilter.export_web import export_model
from kilter.sampling import LegalTokens
from multiboard_model import LAYOUTS, TRAINER, load_data

SUMMARY = ROOT / "results" / "multiboard" / "summary_conv_nostop.json"


class KilterBodyConvolution(BodyConvolution):
    """BodyConvolution with each token's stamp gathered from the weight, not from a precomputed table."""

    def __init__(self, grid, channels, kernel, d_model, dropout):
        super().__init__(grid, channels, kernel, d_model, dropout)
        offsets = grid.offsets(kernel)                                   # [p, q], kernel**2 outside
        n_holds = offsets.shape[0]
        index = np.full((SPECIALS + ROLES * n_holds, n_holds), kernel * kernel, dtype=np.int32)
        for role in range(ROLES):
            index[SPECIALS + role::ROLES] = role * (kernel * kernel + 1) + offsets
        self.register_buffer("index", torch.as_tensor(index), persistent=False)

    def responses(self, tokens):
        padded = torch.cat([self.weight, self.weight.new_zeros(self.channels, ROLES, 1)], dim=2)
        table = padded.reshape(self.channels, -1).T                      # [roles * (kernel**2 + 1), channels]
        return F.embedding(self.index[tokens].long(), table).cumsum(1) + self.bias

    def forward(self, tokens, hidden, output_mask=None):
        """BodyConvolution.forward, without flattening the batch: ONNX tracing would fix its size."""
        if output_mask is not None:
            return super().forward(tokens, hidden, output_mask)
        features = self.dropout(F.gelu(self.responses(tokens)))       # [batch, length, holds, channels]
        readout = self.readout(hidden).unflatten(-1, (ROLES, self.channels))
        logits = torch.einsum("blqc,blrc->blqr", features, readout).flatten(2)
        return F.pad(logits, (SPECIALS, 0))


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

    def forward(self, tokens, conditions, output_mask=None):
        conditions = torch.cat([conditions, self.layout.expand(len(conditions), -1)], dim=1)
        return super().forward(tokens, conditions, output_mask)


@torch.no_grad()
def check(kilter_model, full, kilter, device, recorded):
    """Same logits as the multi-board model on Kilter validation climbs, and the recorded validation score."""
    arrays = kilter["arrays"]
    rows = ClimbDataset(arrays, SPLIT_IDS["validation"])
    x, _, conditions, _ = Collator(mode="starts")([rows[i] for i in range(256)])
    x, conditions = x.to(device), conditions.to(device)
    layout = torch.zeros(len(x), len(LAYOUTS), device=device)
    layout[:, 0] = 1.0
    expected = full(x, torch.cat([conditions, layout], dim=1))[..., :kilter_model.vocab_size]
    error = float((kilter_model(x, conditions) - expected).abs().max())
    if error > 1e-3:
        raise ValueError(f"The Kilter model's logits differ from the multi-board model's by {error}")
    legal = LegalTokens(kilter["board"], kilter["max_holds"], device)
    score = evaluate_grades(kilter_model, arrays, SPLIT_IDS["validation"], device, kilter["p_null_grade"],
                            legal=legal)["selection_nll_rules"]
    if abs(score - recorded) > 1e-3:
        raise ValueError(f"Kilter validation {score} does not match the run's {recorded}")
    return error, score


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "web" / "public" / "model")
    parser.add_argument("--vocabulary", type=Path, default=ROOT / "data" / "training" / "hold_vocabulary.csv")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    summary = json.loads(SUMMARY.read_text())
    chosen = min(summary["runs"], key=lambda r: r["validation"]["kilter_1"]["selection_nll_rules"])
    run_dir = ROOT / chosen["run"]
    kilter = generation_data()
    data = load_data(kilter)
    full = TRAINER.load(run_dir, data, args.device)
    kilter_model = KilterMultiBoardModel(full, kilter["board"]).to(args.device).eval()
    recorded = chosen["validation"]["kilter_1"]["selection_nll_rules"]
    error, score = check(kilter_model, full, kilter, args.device, recorded)
    print(json.dumps({"run": chosen["run"], "seed": chosen["seed"], "logit_error": error, "kilter_validation": score}), flush=True)
    name = f"{summary['config']['name']} (seed {chosen['seed']}, Kilter)"
    extra = {"source_run": chosen["run"], "seed": chosen["seed"], "best_epoch": chosen["training"]["best_epoch"],
             "trained_parameters": chosen["training"]["parameters"], "trained_on": summary["layouts"],
             "kilter_validation_selection_nll_rules": score,
             "kilter_test_selection_nll_rules": chosen["test"]["kilter_1"]["selection_nll_rules"]}
    export_model(kilter_model.cpu(), kilter["board"], kilter["config"], kilter["metadata"], run_dir / "best.pt",
                 args.output, args.vocabulary, name=name, extra=extra)


if __name__ == "__main__":
    main()

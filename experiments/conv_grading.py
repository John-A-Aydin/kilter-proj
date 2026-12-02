"""Does the transformer with body-sized convolutions grade climbs better than the same transformer without them?

experiments/grade_climbs.py reads each frozen generator for a climb's grade. This script does the
same for experiments/conv_transformer.py's chosen model, ``body23_c32``, against that experiment's
control: the same transformer trained on the same rows by the same loop, with no convolution. Both
have seeds 42, 43 and 44, so every difference is the convolution's. Everything else is
grade_climbs.py's, imported unchanged: the rows and split, the heads (ridge and a small MLP) with
their settings chosen on validation MSE, the Bayes grader, the test subsets by ascents, and the
climb-level bootstrap and sign-flip tests with Holm's adjustment.

Methods:

- ``mean_at_angle`` and ``bag_linear``/``bag_mlp`` (which hold in which role, plus the angle), the
  reference points of grade_climbs.py, recomputed here.
- ``control_*`` and ``conv_*``: heads on each frozen model's final hidden state (mean over the
  climb and at its last hold, plus the angle), read with a null grade, as grade_climbs.py reads
  ``null_rule_16`` (``model_*``); and the Bayes grader on each model's likelihood with the
  decoding rules (``*_bayes``). The hidden state comes before the convolution, which only adds to
  the logits, so the heads see the convolution only through what the transformer learned
  alongside it; the Bayes grader uses the whole model.
- ``conv_board_*``: the same read plus the convolution's own view of the finished climb: its 32
  detectors after the last hold, through the GELU, averaged and maxed over the 476 hold cells.
  The convolution never sees the grade.
- ``bert``, ``finetuned``, ``lightgbm`` and ``cnn``: the graders trained by their own scripts,
  read from results/<script>/test_predictions.npz (grade_climbs.external_predictions).
- ``conv_finetuned`` and ``control_finetuned``: ``body23_c32`` (with the board read) and the control
  fine-tuned end to end with ``finetuned``'s recipe, by experiments/conv_finetune_grader.py, read
  the same way when they exist.
- ``mbconv_*``: everything ``conv_*`` and ``conv_board_*`` do, for ``body23_c32`` trained on Kilter,
  Tension and MoonBoard climbs together (experiments/multiboard.py, 16 epochs, seeds 42 to 44), run on
  the Kilter board (experiments/multiboard_kilter.py). ``mbconv_finetuned`` is that model fine-tuned
  end to end by experiments/multiboard_finetune_grader.py.

The comparisons (``COMPARISONS``) were fixed before any test score was read. ``null_rule_16`` and
the LSTM generator are not rerun: their checkpoints are not needed, and their scores are in
results/grade_climbs/. The control is ``null_rule_16``'s recipe, so its scores should be close.

Outputs in results/conv_grading/: summary.json, confusion.json and by_grade.csv as grade_climbs.py
writes them, and predictions.npz: every method's test predictions per seed, with the choices made
on validation and a hash of the test rows. A run reads predictions.npz when it exists, so scores,
subsets and tests can be recomputed on any machine without the checkpoints; delete it (or pass
another ``--predictions`` path) to retrain the heads. Models whose predictions it lacks
(``mbconv`` when it was written before the multi-board model) are read and added to it.

    .venv/bin/python experiments/conv_grading.py
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from grade_climbs import (EXTERNAL, GRADES, SEEDS, SUBSETS, TEST, TRAIN, VALIDATION, angle_prior, bag_of_holds,  # noqa: E402
                          batches, confusion, external_predictions, fit_mlp, fit_ridge, grade_likelihoods, holm, posterior_mean,
                          mae, representations, rmse, rows_of, score, significance_in, subset_mask)
from conv_transformer import chosen_runs, generation_data  # noqa: E402
from graders import rows_sha256  # noqa: E402
from conv_transformer_model import load  # noqa: E402
from multiboard_kilter import Loader, chosen_runs as multiboard_runs  # noqa: E402
from kilter.data import PAD  # noqa: E402
from kilter.sampling import LegalTokens  # noqa: E402

OUTPUT = ROOT / "results" / "conv_grading"
COMPARISONS = (
    # What the convolution changes, read every way.
    ("conv_mlp", "control_mlp"), ("conv_linear", "control_linear"), ("conv_bayes", "control_bayes"),
    ("conv_board_mlp", "conv_mlp"), ("conv_board_mlp", "control_mlp"),
    # Against the main baseline of grade_climbs.py.
    ("conv_mlp", "bag_mlp"), ("control_mlp", "bag_mlp"), ("conv_board_mlp", "bag_mlp"),
    # Against the graders trained for grading.
    ("conv_board_mlp", "finetuned"), ("conv_board_mlp", "bert"), ("conv_board_mlp", "lightgbm"),
    ("conv_board_mlp", "cnn"),
    # Fine-tuned end to end (conv_finetune_grader.py): the convolution's effect, against null_rule_16
    # fine-tuned the same way, against freezing, and against the encoder trained for grading.
    ("conv_finetuned", "control_finetuned"), ("conv_finetuned", "finetuned"), ("control_finetuned", "finetuned"),
    ("conv_finetuned", "conv_board_mlp"), ("conv_finetuned", "bert"),
    # The multi-board model (experiments/multiboard.py) against the Kilter-only one, read every way.
    ("mbconv_mlp", "conv_mlp"), ("mbconv_bayes", "conv_bayes"), ("mbconv_board_mlp", "conv_board_mlp"),
    ("mbconv_board_mlp", "bag_mlp"), ("mbconv_finetuned", "conv_finetuned"), ("mbconv_finetuned", "bert"))
# Fine-tuned graders written by conv_finetune_grader.py: name -> results folder.
FINETUNED = {"conv_finetuned": "conv_finetune_grader", "control_finetuned": "conv_finetune_grader/control",
             "mbconv_finetuned": "conv_finetune_grader/multiboard"}
# The frozen models read by train_and_predict, besides the reference methods.
MODELS = ("control", "conv", "mbconv")


@torch.no_grad()
def board_reads(model, arrays, split, device):
    """The convolution's detectors after each climb's last hold, through the GELU: mean and max over the hold cells."""
    pooled = []
    for x, _, _, _ in batches(arrays, split, 256):
        x = x.to(device)
        last = model.body.responses(x)[torch.arange(len(x), device=device), (x != PAD).sum(1) - 1]
        detectors = F.gelu(last)
        pooled.append(torch.cat([detectors.mean(1), detectors.amax(1)], 1).cpu())
    return torch.cat(pooled)


def model_runs(name):
    """Seed -> run folder of one of MODELS."""
    return multiboard_runs() if name == "mbconv" else chosen_runs(control=name == "control")


def train_and_predict(data, y, angles, train_angles, device, models=MODELS, reference=True):
    """Test predictions of ``models`` (and of the reference methods when ``reference``), per seed."""
    arrays, board = data["arrays"], data["board"]
    by_angle = np.array([y[TRAIN].numpy()[train_angles == a].mean() if (train_angles == a).any() else y[TRAIN].mean().item()
                         for a in range(91)])
    bag, bag_angle = zip(*(bag_of_holds(arrays, split, board.vocab_size) for split in (TRAIN, VALIDATION, TEST)))
    joined = [torch.cat([b.to(torch.uint8), (a * 255).to(torch.uint8)], dim=1) for b, a in zip(bag, bag_angle)]
    prior = angle_prior(arrays)
    legal = LegalTokens(board, data["max_holds"], device)
    multiboard = Loader(data)
    loaders = {name: (lambda run: multiboard(run, device)) if name == "mbconv" else (lambda run: load(run, data, device))
               for name in models}
    predictions, choices = {}, {}
    truth = y[TEST].numpy()

    def record(name, predicted, choice=None):
        predictions.setdefault(name, []).append(predicted)
        if choice:
            choices.setdefault(name, []).append(choice)

    def heads(name, x, seed):
        record(f"{name}_linear", *fit_ridge(x[0], y[TRAIN], x[1], y[VALIDATION], x[2], device))
        record(f"{name}_mlp", *fit_mlp(x[0], y[TRAIN], x[1], y[VALIDATION], x[2], device, seed))

    def bayes(model):
        validation_likelihood = grade_likelihoods(model, legal, arrays, VALIDATION, device)
        temperature = min((1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0), key=lambda t: np.mean(
            (posterior_mean(validation_likelihood, prior, angles[VALIDATION], t) - y[VALIDATION].numpy()) ** 2))
        test_likelihood = grade_likelihoods(model, legal, arrays, TEST, device)
        return posterior_mean(test_likelihood, prior, angles[TEST], temperature), {"temperature": temperature}

    if reference:
        record("mean_at_angle", by_angle[angles[TEST]])
    for seed in SEEDS:
        if reference:
            heads("bag", joined, seed)
        for name, read in loaders.items():
            model = read(model_runs(name)[seed])
            states = [representations(model, arrays, split, device) for split in (TRAIN, VALIDATION, TEST)]
            heads(name, states, seed)
            record(f"{name}_bayes", *bayes(model))
            if name in ("conv", "mbconv"):
                boards = [board_reads(model, arrays, split, device) for split in (TRAIN, VALIDATION, TEST)]
                heads(f"{name}_board", [torch.cat([s, b], 1) for s, b in zip(states, boards)], seed)
            del model
            torch.cuda.empty_cache()
        print(json.dumps({"seed": seed, **{n: round(rmse(v[-1], truth), 4) for n, v in predictions.items()}}), flush=True)
    return predictions, choices


def significance(predictions, truth, ascents, climbs):
    """grade_climbs.significance with this script's comparisons."""
    comparisons = tuple(pair for pair in COMPARISONS if all(name in predictions for name in pair))
    tests = {}
    for subset in SUBSETS:
        keep = subset_mask(subset, ascents)
        tests[subset] = significance_in({name: [p[keep] for p in values] for name, values in predictions.items()},
                                        truth[keep], climbs[keep], comparisons)
        for metric in ("rmse", "mae"):
            names = list(tests[subset])
            for name, value in zip(names, holm([tests[subset][k][metric]["p_value"] for k in names])):
                tests[subset][name][metric]["p_holm"] = value
        print(f"significance: {subset} done", flush=True)
    return {"rule": "difference = method - reference, in grades, mean over seeds (negative: method is better); "
                    "95% climb-bootstrap interval; two-sided climb-level sign-flip permutation p-value "
                    "(squared-error difference for RMSE), Holm-adjusted within each subset and metric",
            "comparisons": [list(pair) for pair in comparisons], "subsets": tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--predictions", type=Path, default=OUTPUT / "predictions.npz",
                        help="npz of test predictions: read it if it exists instead of training, otherwise write it")
    args = parser.parse_args()
    data = generation_data()
    arrays = data["arrays"]
    y = {split: torch.from_numpy(arrays["conditions"][rows_of(arrays, split), 0]) for split in (TRAIN, VALIDATION, TEST)}
    test_rows = rows_of(arrays, TEST)
    truth, ascents, climbs = y[TEST].numpy(), arrays["ascents"][test_rows], arrays["uuids"][test_rows]
    angles = {split: np.round(arrays["conditions"][rows_of(arrays, split), 1] * 90).astype(int)
              for split in (VALIDATION, TEST)}
    train_angles = np.round(arrays["conditions"][rows_of(arrays, TRAIN), 1] * 90).astype(int)
    rows_hash = rows_sha256(arrays["row_ids"][test_rows])
    if args.predictions.exists():
        saved = np.load(args.predictions)
        if "rows_sha256" in saved.files and str(saved["rows_sha256"]) != rows_hash:
            raise ValueError(f"{args.predictions} was made for different test rows")
        predictions = {name: list(saved[name]) for name in saved.files if name not in ("choices", "rows_sha256")}
        if any(len(p) != len(truth) for values in predictions.values() for p in values):
            raise ValueError(f"{args.predictions} has predictions for a different number of test rows")
        choices = json.loads(str(saved["choices"]))
        missing = tuple(name for name in MODELS if f"{name}_mlp" not in predictions)
        if missing:
            added, added_choices = train_and_predict(data, y, angles, train_angles, args.device, missing, reference=False)
            predictions, choices = {**predictions, **added}, {**choices, **added_choices}
    else:
        predictions, choices = train_and_predict(data, y, angles, train_angles, args.device)
        missing = MODELS
    if missing:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.predictions, choices=json.dumps(choices), rows_sha256=rows_hash,
                            **{name: np.stack(values) for name, values in predictions.items()})
    for name, folder in {**EXTERNAL, **FINETUNED}.items():
        external = external_predictions(folder, arrays["row_ids"][test_rows])
        if external is not None:
            predictions[name], choices[name] = external
    scores = {name: [score(predicted, truth, ascents) for predicted in values] for name, values in predictions.items()}
    summary = {name: {metric: {"mean": float(np.mean([r[metric] for r in rows])),
                               "std": float(np.std([r[metric] for r in rows], ddof=1)) if len(rows) > 1 else 0.0}
                      for metric in rows[0]} for name, rows in scores.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps({
        "model": "body23_c32", "control": "transformer (experiments/conv_transformer.py)", "seeds": SEEDS,
        "runs": {name: {seed: str(run.relative_to(ROOT)) for seed, run in model_runs(name).items()} for name in MODELS},
        "test_rows": len(truth), "test_grade_variance": float(np.var(truth)),
        "subsets": {name: {"suffix": suffix, "rows": int(subset_mask(name, ascents).sum())}
                    for name, (suffix, _) in SUBSETS.items()},
        "methods": summary, "per_seed": scores, "chosen_on_validation": choices,
        "significance": significance(predictions, truth, ascents, climbs)}, indent=2) + "\n")
    (args.output / "confusion.json").write_text(json.dumps({
        "grades": list(range(GRADES)),
        "rule": "rows: true V grade; columns: prediction rounded to the nearest grade and clipped to V0-V16; "
                "counts of test rows, averaged over seeds",
        "subsets": {name: int(subset_mask(name, ascents).sum()) for name in SUBSETS},
        "methods": {name: {subset: np.round(np.mean([confusion(v[subset_mask(subset, ascents)], truth[subset_mask(subset, ascents)])
                                                     for v in values], axis=0), 4).tolist() for subset in SUBSETS}
                    for name, values in predictions.items()},
    }) + "\n")
    with (args.output / "by_grade.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "grade", "rows", "rmse", "mae", "mean_predicted"])
        for name, values in predictions.items():
            for grade in range(GRADES):
                keep = truth == grade
                if keep.any():
                    writer.writerow([name, grade, int(keep.sum()), np.mean([rmse(v[keep], truth[keep]) for v in values]),
                                     np.mean([mae(v[keep], truth[keep]) for v in values]),
                                     float(np.mean([v[keep].mean() for v in values]))])
    print(json.dumps({name: {"rmse": values["rmse"], "mae": values["mae"]} for name, values in summary.items()}, indent=1))


if __name__ == "__main__":
    main()

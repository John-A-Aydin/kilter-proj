"""How well does the multi-board model grade MoonBoard 2016 problems, against PointGrade (arXiv 2609.17770)?

PointGrade (Stotz et al., 2026) grades MoonBoard 2016 problems into ten classes, V4 to V13, from each
problem's hold sequence and 3D scans of its holds, and reports test accuracy 54.18%, accuracy within
one grade 88.01% and F1 0.2750 (Table 1), on about 20,157 / 2,442 / 2,497 problems from Chang and
Duh's MoonBoard app data, graded by their uploaders. Their split is not published.

This script grades the same board and classes on this repository's data and split, with three models:

- ``pretrained``: ``body23_c32`` trained on Kilter, Tension and MoonBoard climbs (experiments/multiboard.py,
  16 epochs; seed s starts from that run's seed s), fine-tuned end to end for grading with
  finetune_grader.py's chosen recipe and conv_finetune_grader.py's read (mean and last hidden state, the
  angle, and the convolution's 32 detectors over the climb's board), the board condition set to MoonBoard 2016.
- ``scratch``: the same model and training from a random start, so the difference is the pretraining.
- ``bag_mlp``: grade_climbs.py's MLP head on the bag of holds (which hold in which role), the baseline.

**Rows.** MoonBoard 2016 (layout 2) climbs at 40 degrees graded V4 to V13, in the multi-board split
(a hash of the climb, 90/5/5, held-out hold sets removed from training). Grades are each problem's
displayed (consensus) grade from the MoonBoard data Boardsesh publishes, not the uploader's grade.

**Training.** finetune_grader.py's recipe chose 10 epochs for Kilter's 303,547 training rows; MoonBoard
2016 has about a fifth as many, and a first run with 10 epochs was still improving at its last epoch, so
``--epochs`` (default 30) sets the length; the checkpoint is still the epoch with the lowest validation MSE.

**Prediction.** A grade distribution can be read as its expected grade, rounded, or as its most likely
grade. With the grades piled up at V4, the class floor, the expected grade pulls V4 problems up to V5, so
each fine-tuned run uses whichever of the two is more accurate on validation (``decoding`` in the summary).

**Scores**, as PointGrade reports them: the prediction is rounded and clipped to V4-V13; accuracy is exact, "within one" is |predicted - true| <= 1, and F1
is the macro average over the ten classes (PointGrade does not say which average; macro matches the
size of its numbers). MAE and RMSE of the unrounded prediction are reported as well.

Outputs in results/moonboard_grading/summary.json.

    .venv/bin/python experiments/moonboard_grading.py
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from dataclasses import replace

from conv_finetune_grader import recipe  # noqa: E402
from conv_transformer import generation_data  # noqa: E402
from grade_climbs import fit_mlp  # noqa: E402
from graders import TEST, TRAIN, VALIDATION, autocast, initialize, outputs, parameter_count, setup, train_grade  # noqa: E402
from kilter.config import write_json  # noqa: E402
from kilter.data import BOS, PAD, SEP  # noqa: E402
from kilter.model import NULL_GRADE  # noqa: E402
from multiboard_kilter import chosen_runs  # noqa: E402
from multiboard import CONV_CONFIG  # noqa: E402
from multiboard_model import LAYOUTS, TRAINER, build, load_data  # noqa: E402

LAYOUT = LAYOUTS.index(("moonboard", 2))
ANGLE = 40
CLASSES = list(range(4, 14))          # V4 to V13, PointGrade's ten classes
SEEDS = (42, 43, 44)
RUNS = ROOT / "runs" / "moonboard_grading"
OUTPUT = ROOT / "results" / "moonboard_grading"
POINTGRADE = {"source": "arXiv 2609.17770v1, Table 1, test split",
              "best": {"model": "PointGrade (Ours)", "accuracy": 0.5418, "within_one": 0.8801, "f1": 0.2750},
              "baselines": {"GradeNet": [0.4778, 0.8698, 0.2347], "PointNet++": [0.5086, 0.8418, 0.1877],
                            "2DCNN": [0.4814, 0.8638, 0.2406], "RBF SVR": [0.4870, 0.8771, 0.2153],
                            "XGBoost Regressor": [0.4465, 0.8570, 0.2016]}}


def moonboard_data(device):
    """graders' data dict for MoonBoard 2016 at 40 degrees, V4-V13, from the multi-board rows."""
    data = load_data(generation_data())
    arrays = data["arrays"]
    grades = arrays["conditions"][:, 0]
    angles = np.round(arrays["conditions"][:, 1] * 90).astype(int)
    keep = (arrays["layouts"] == LAYOUT) & (angles == ANGLE) & (grades >= CLASSES[0]) & (grades <= CLASSES[-1])
    rows = np.flatnonzero(keep)
    offsets, flat = arrays["offsets"], arrays["tokens"]
    lengths = np.array([offsets[i + 1] - offsets[i] for i in rows])
    tokens = np.zeros((len(rows), int(lengths.max())), dtype=np.int64)
    for k, i in enumerate(rows):
        tokens[k, :lengths[k]] = flat[offsets[i]:offsets[i + 1]]
    splits = arrays["splits"][rows]
    tensor = lambda values: torch.from_numpy(np.ascontiguousarray(values)).to(device)
    split_rows = {split: np.flatnonzero(splits == split) for split in (TRAIN, VALIDATION, TEST)}
    train_grades = grades[rows][split_rows[TRAIN]]
    return {"tokens": tensor(tokens), "lengths": tensor(lengths), "angle": tensor(arrays["conditions"][rows, 1]),
            "grade": tensor(grades[rows]), "ascents": tensor(arrays["ascents"][rows].astype(np.float32)),
            "rows": {split: tensor(index) for split, index in split_rows.items()}, "split_rows": split_rows,
            "row_ids": arrays["row_ids"][rows], "fingerprint": data["multiboard"]["sha256"],
            "statistics": {"mean": float(train_grades.mean()), "std": float(train_grades.std())}}, data


class MoonBoardGrader(nn.Module):
    """A multi-board convolution model read for grading on MoonBoard 2016, as conv_finetune_grader.py reads body23_c32."""

    def __init__(self, config, generator):
        super().__init__()
        self.config, self.generator = config, generator
        self.slots = int((generator.body.slot_tokens[LAYOUT] < generator.body.vocabulary).sum()) // 4
        width = 2 * generator.config.d_model + 1 + 2 * generator.body.channels
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(512, 256), nn.GELU(), nn.Linear(256, outputs(config)))
        self.head.apply(initialize)

    def forward(self, holds, angle):
        prefix = torch.tensor([BOS, SEP], device=holds.device).expand(len(holds), 2)
        tokens = torch.cat([prefix, holds], dim=1)
        layout = torch.zeros(len(holds), len(LAYOUTS), device=holds.device, dtype=angle.dtype)
        layout[:, LAYOUT] = 1
        conditions = torch.cat([torch.stack([torch.full_like(angle, NULL_GRADE), angle], dim=1), layout], dim=1)
        hidden, _ = self.generator.hidden(tokens, conditions)
        real = tokens != PAD
        weights = real.unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * weights).sum(1) / weights.sum(1)
        index = torch.arange(len(tokens), device=tokens.device), real.sum(1) - 1
        last = hidden[index]
        # The convolution after the last hold, at the MoonBoard's own hold cells only.
        detectors = F.gelu(self.generator.body.responses(tokens)[index][:, :self.slots])
        board = torch.cat([detectors.mean(1), detectors.amax(1)], dim=-1).to(hidden.dtype)
        return self.head(torch.cat([mean, last, angle.unsqueeze(-1).to(hidden.dtype), board], dim=-1)).float()

    def parameter_groups(self, config):
        return [{"params": list(self.generator.parameters()), "lr": config.backbone_learning_rate},
                {"params": list(self.head.parameters()), "lr": config.learning_rate}]


def scores(predicted, truth):
    """PointGrade's metrics on rounded predictions clipped to V4-V13, plus MAE and RMSE unrounded."""
    rounded = np.clip(np.round(predicted), CLASSES[0], CLASSES[-1])
    f1 = []
    for grade in CLASSES:
        tp = np.sum((rounded == grade) & (truth == grade))
        precision = tp / max(1, np.sum(rounded == grade))
        recall = tp / max(1, np.sum(truth == grade))
        f1.append(0.0 if tp == 0 else 2 * precision * recall / (precision + recall))
    return {"accuracy": float(np.mean(rounded == truth)), "within_one": float(np.mean(np.abs(rounded - truth) <= 1)),
            "f1_macro": float(np.mean(f1)), "mae": float(np.mean(np.abs(predicted - truth))),
            "rmse": float(np.sqrt(np.mean((predicted - truth) ** 2)))}


@torch.no_grad()
def grade_probabilities(model, data, split, device):
    """Each row's distribution over grades, in row order."""
    model.eval()
    rows, out = data["rows"][split], []
    for index in rows.split(512):
        with autocast(device):
            output = model(data["tokens"][index, :int(data["lengths"][index].max())], data["angle"][index])
        out.append(output.float().softmax(-1).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def decode(probabilities, rule):
    if rule == "expected":
        return probabilities @ np.arange(probabilities.shape[1])
    return (probabilities[:, CLASSES[0]:CLASSES[-1] + 1].argmax(1) + CLASSES[0]).astype(np.float64)


def bag_of_holds(data, multiboard, split):
    """Which hold in which role, over MoonBoard 2016's tokens only, plus the angle."""
    tokens = data["tokens"][data["rows"][split]].cpu().numpy()
    moon = np.flatnonzero(np.repeat(multiboard["hold_layouts"], 4) == LAYOUT) + 4
    column = {token: k for k, token in enumerate(moon)}
    bag = np.zeros((len(tokens), len(moon)), dtype=np.float32)
    for r, row in enumerate(tokens):
        for t in row[row >= 4]:
            bag[r, column[int(t)]] = 1.0
    return torch.from_numpy(bag)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    device = setup(args.device)
    data, multiboard = moonboard_data(device)
    truth = {split: data["grade"][data["rows"][split]].cpu().numpy().astype(np.float64) for split in (VALIDATION, TEST)}
    config = replace(recipe(), epochs=args.epochs)
    results = {name: {"seeds": {}} for name in ("pretrained", "scratch", "bag_mlp")}
    runs = chosen_runs()
    for seed in SEEDS:
        for name in ("pretrained", "scratch"):
            torch.manual_seed(seed)
            np.random.seed(seed)
            generator = (TRAINER.load(runs[seed], multiboard, device).train() if name == "pretrained"
                         else build(CONV_CONFIG, multiboard).to(device))
            model = MoonBoardGrader(config, generator).to(device)
            run_dir = RUNS / f"{name}_s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            started = time.time()

            def log(entry, name=name, seed=seed):
                print(json.dumps({"model": name, "seed": seed, **entry}), flush=True)

            best = train_grade(model, data, config, seed, device, log, config.epochs, model.parameter_groups(config),
                               run_dir, {"run_id": f"{name}_s{seed}"})
            state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            probabilities = {split: grade_probabilities(model, data, split, device) for split in (VALIDATION, TEST)}
            rule = max(("expected", "most_likely"),
                       key=lambda r: scores(decode(probabilities[VALIDATION], r), truth[VALIDATION])["accuracy"])
            record = {"best_epoch": best["epoch"], "minutes": round((time.time() - started) / 60, 2),
                      "parameters": parameter_count(model), "decoding": rule}
            for split, label in ((VALIDATION, "validation"), (TEST, "test")):
                record[label] = scores(decode(probabilities[split], rule), truth[split])
            results[name]["seeds"][seed] = record
            print(json.dumps({"model": name, "seed": seed, "test": record["test"]}), flush=True)
            del model, generator
            torch.cuda.empty_cache()
        bags = [bag_of_holds(data, multiboard, split) for split in (TRAIN, VALIDATION, TEST)]
        angles = [data["angle"][data["rows"][split]].cpu().unsqueeze(1) for split in (TRAIN, VALIDATION, TEST)]
        x = [torch.cat([b, a], 1) for b, a in zip(bags, angles)]
        y = [data["grade"][data["rows"][split]].cpu() for split in (TRAIN, VALIDATION)]
        validation_prediction, _ = fit_mlp(x[0], y[0], x[1], y[1], x[1], device, seed)
        test_prediction, choice = fit_mlp(x[0], y[0], x[1], y[1], x[2], device, seed)
        results["bag_mlp"]["seeds"][seed] = {"choice": choice, "validation": scores(validation_prediction, truth[VALIDATION]),
                                             "test": scores(test_prediction, truth[TEST])}
    for record in results.values():
        for split in ("validation", "test"):
            values = [s[split] for s in record["seeds"].values()]
            record[split] = {k: {"mean": float(np.mean([v[k] for v in values])), "std": float(np.std([v[k] for v in values], ddof=1))}
                             for k in values[0]}
    counts = {label: {f"V{g}": int(np.sum(truth_or == g)) for g in CLASSES}
              for label, truth_or in (("validation", truth[VALIDATION]), ("test", truth[TEST]))}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", {
        "description": __doc__.split("\n\n")[0], "pointgrade": POINTGRADE, "seeds": list(SEEDS), "recipe": config.name, "epochs": config.epochs,
        "rows": {"train": len(data["split_rows"][TRAIN]), "validation": len(data["split_rows"][VALIDATION]),
                 "test": len(data["split_rows"][TEST])}, "grade_counts": counts,
        "multiboard_runs": {seed: str(runs[seed].relative_to(ROOT)) for seed in SEEDS}, "models": results})
    print(json.dumps({name: {k: round(v["mean"], 4) for k, v in r["test"].items()} for name, r in results.items()}, indent=1))


if __name__ == "__main__":
    main()

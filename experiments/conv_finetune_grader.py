"""The transformer with body-sized convolutions, fine-tuned end to end for grading, against its control.

experiments/finetune_grader.py fine-tunes ``null_rule_16`` with a grade head, updating every weight.
This script does the same, with the same recipe, for experiments/conv_transformer.py's chosen model
``body23_c32`` and for that experiment's control (the same transformer trained the same way, with
no convolution). Seed s starts from the generator trained on seed s. Everything that decides what
a run produces is experiments/graders.py's, imported unchanged: the batches, the loss, the
optimizer and schedule, the EMA weights, selection on validation MSE, and prediction.

- **Recipe.** finetune_grader.py's chosen configuration (``ce_wd_0.05``: a 17-way distribution on
  smoothed grades, 10 epochs, head learning rate 1e-3, generator 1e-4, weight decay 0.05), read
  from results/finetune_grader/summary.json. Its sweep of 11 configurations moved validation MSE
  by at most 2%, so there is no new sweep: both models get exactly the recipe ``null_rule_16`` got.
- **Read.** As finetune_grader.py reads ``null_rule_16``: the scratch-mode sequence with a null
  grade, and the mean and last hidden states plus the angle. The hidden state comes before the
  convolution, so for ``body23_c32`` the head also gets the convolution's own view of the climb, as
  conv_grading.py's ``conv_board_*`` does: its 32 detectors after the last hold, through the GELU,
  averaged and maxed over the 476 hold cells. Gradients reach the convolution through it. The
  control's head is exactly finetune_grader.py's.
- **Rows.** The rows the convolution models trained on (experiments/conv_transformer.py's
  ``generation_data``); the test rows are checked to be the ones finetune_grader.py predicted.

Outputs: results/conv_finetune_grader/ (``body23_c32``) and results/conv_finetune_grader/control/,
each with summary.json and test_predictions.npz in finetune_grader.py's format. conv_grading.py reads
them as ``conv_finetuned`` and ``control_finetuned``.

    .venv/bin/python experiments/conv_finetune_grader.py
    .venv/bin/python experiments/conv_finetune_grader.py --only conv --seed 43   # one run, writes no results
"""
import argparse
from dataclasses import asdict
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

import graders  # noqa: E402
from graders import (SEEDS, TEST, TRAIN, VALIDATION, FineTuneConfig, FineTunedGenerator, initialize, outputs,  # noqa: E402
                     parameter_count, predict, rows_sha256, setup, train_grade)
from conv_transformer import chosen_runs, generation_data  # noqa: E402
import conv_transformer_model  # noqa: E402
from kilter.config import write_json  # noqa: E402
from kilter.data import BOS, PAD, SEP  # noqa: E402
from kilter.identity import canonical, checkpoint_sha256, digest, file_sha256  # noqa: E402
from kilter.model import NULL_GRADE  # noqa: E402

RUNS = ROOT / "runs" / "conv_finetune_grader"
OUTPUT = ROOT / "results" / "conv_finetune_grader"
REFERENCE = ROOT / "results" / "finetune_grader" / "summary.json"
MODELS = {"conv": "body23_c32", "control": "transformer"}


def recipe():
    """finetune_grader.py's chosen configuration, unchanged."""
    return FineTuneConfig(**json.loads(REFERENCE.read_text())["chosen"])


class ConvFineTunedGenerator(FineTunedGenerator):
    """FineTunedGenerator over a ConvClimbTransformer, plus the convolution's board read when it has one."""

    def __init__(self, config, generator):
        super().__init__(config, generator)
        body = generator.body
        width = 2 * generator.config.d_model + 1 + (2 * body.channels if body is not None else 0)
        if body is not None:
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(512, 256), nn.GELU(), nn.Linear(256, outputs(config)))
            self.head.apply(initialize)

    def board(self, tokens):
        """The convolution's detectors after the last hold, through the GELU: mean and max over the hold cells.

        After the last hold the responses are every token's stamp summed, so this counts the tokens
        and multiplies by the stamp table, instead of running the cumulative sum over every position.
        Special tokens' stamps are zero.
        """
        body = self.generator.body
        stamps = body.stamps()
        counts = F.one_hot(tokens, stamps.shape[0]).sum(1).to(stamps.dtype)
        detectors = F.gelu((counts @ stamps).view(len(tokens), body.n_holds, body.channels) + body.bias)
        return torch.cat([detectors.mean(1), detectors.amax(1)], dim=-1)

    def forward(self, holds, angle):
        prefix = torch.tensor([BOS, SEP], device=holds.device).expand(len(holds), 2)
        tokens = torch.cat([prefix, holds], dim=1)
        conditions = torch.stack([torch.full_like(angle, NULL_GRADE), angle], dim=1)
        # The transformer's states only: the convolution's logits are not needed.
        hidden, _ = self.generator.hidden(tokens, conditions)
        real = tokens != PAD
        weights = real.unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * weights).sum(1) / weights.sum(1)
        last = hidden[torch.arange(len(tokens), device=tokens.device), real.sum(1) - 1]
        features = [mean, last, angle.unsqueeze(-1).to(hidden.dtype)]
        if self.generator.body is not None:
            features.append(self.board(tokens).to(hidden.dtype))
        return self.head(torch.cat(features, dim=-1)).float()


def load_data(device):
    """graders.load_data's tensors, built from the rows the convolution models trained on."""
    generation = generation_data()
    arrays, metadata = generation["arrays"], generation["metadata"]
    offsets, flat = arrays["offsets"], arrays["tokens"]
    lengths = np.diff(offsets)
    tokens = np.zeros((len(lengths), int(lengths.max())), dtype=np.int64)
    for i in range(len(lengths)):
        tokens[i, :lengths[i]] = flat[offsets[i]:offsets[i + 1]]
    rows = {split: np.flatnonzero(arrays["splits"] == split) for split in (TRAIN, VALIDATION, TEST)}
    tensor = lambda values: torch.from_numpy(np.ascontiguousarray(values)).to(device)
    train_grades = arrays["conditions"][rows[TRAIN], 0]
    test_rows = rows_sha256(arrays["row_ids"][rows[TEST]])
    if test_rows != json.loads(REFERENCE.read_text())["test_rows_sha256"]:
        raise ValueError("The test rows differ from those finetune_grader.py predicted")
    data = {
        "tokens": tensor(tokens), "lengths": tensor(lengths), "angle": tensor(arrays["conditions"][:, 1]),
        "grade": tensor(arrays["conditions"][:, 0]), "ascents": tensor(arrays["ascents"].astype(np.float32)),
        "rows": {split: tensor(index) for split, index in rows.items()}, "split_rows": rows,
        "row_ids": arrays["row_ids"], "board": generation["board"], "fingerprint": metadata["fingerprint"],
        "same_rows_as_generator_training": True,
        "statistics": {"mean": float(train_grades.mean()), "std": float(train_grades.std())},
    }
    return data, generation


def build(model, seed, generation, device, config):
    run = chosen_runs(control=model == "control")[seed]
    generator = conv_transformer_model.load(run, generation, device)
    return ConvFineTunedGenerator(config, generator).to(device), run / "best.pt"


def run_identity(model, config, seed, data, device, checkpoint):
    sources = [Path(graders.__file__), Path(__file__), Path(conv_transformer_model.__file__)]
    identity = canonical({"kind": "ConvFineTune", "model": MODELS[model], "config": asdict(config), "seed": seed,
                          "data_fingerprint": data["fingerprint"], "device_type": device.type, "torch": torch.__version__,
                          "sources": {str(p.relative_to(ROOT)): file_sha256(p) for p in sources},
                          "generator_checkpoint_sha256": checkpoint_sha256(checkpoint)})
    return {"run_id": digest(identity)[:16], **identity}


def train_run(model_name, seed, data, generation, device):
    """graders.train_run for a ConvFineTunedGenerator: reuse a finished run of the same identity, or train one."""
    config = recipe()
    config.validate()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, checkpoint = build(model_name, seed, generation, device, config)
    identity = run_identity(model_name, config, seed, data, device, checkpoint)
    run_dir = RUNS / f"{MODELS[model_name]}_s{seed}_{identity['run_id']}"
    if (run_dir / "summary.json").exists():
        print(f"Reusing {run_dir}", flush=True)
        return run_dir, json.loads((run_dir / "summary.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "identity.json", identity)
    started = time.time()
    with (run_dir / "metrics.jsonl").open("w") as metrics:
        def log(entry):
            metrics.write(json.dumps(entry) + "\n")
            metrics.flush()
            print(json.dumps({"run": MODELS[model_name], "seed": seed, **entry}), flush=True)

        best = train_grade(model, data, config, seed, device, log, config.epochs, model.parameter_groups(config),
                           run_dir, identity)
    summary = {"model": MODELS[model_name], "config": asdict(config), "seed": seed, "run_id": identity["run_id"],
               "parameters": parameter_count(model), "best_epoch": best.pop("epoch"), "validation": best,
               "minutes": round((time.time() - started) / 60, 2)}
    write_json(run_dir / "summary.json", summary)
    return run_dir, summary


def load_best(model_name, run_dir, generation, device):
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model, _ = build(model_name, state["seed"], generation, device, FineTuneConfig(**state["config"]))
    model.load_state_dict(state["model"])
    return model.eval(), state["statistics"]


def final(model_name, data, generation, device):
    """Every seed of one model, then the test split predicted once per seed, in finetune_grader.py's format."""
    output = OUTPUT if model_name == "conv" else OUTPUT / "control"
    output.mkdir(parents=True, exist_ok=True)
    records, predictions = [], []
    for seed in SEEDS:
        run_dir, summary = train_run(model_name, seed, data, generation, device)
        model, statistics = load_best(model_name, run_dir, generation, device)
        predictions.append(predict(model, data, TEST, statistics, device))
        records.append({"seed": seed, "run": str(run_dir.relative_to(ROOT)), "run_id": summary["run_id"],
                        "best_epoch": summary["best_epoch"], "parameters": summary["parameters"],
                        "validation": summary["validation"], "minutes": summary["minutes"]})
    test_ids = data["row_ids"][data["split_rows"][TEST]]
    config = recipe()
    np.savez_compressed(output / "test_predictions.npz", predictions=np.stack(predictions), seeds=np.asarray(SEEDS),
                        rows_sha256=rows_sha256(test_ids), data_fingerprint=data["fingerprint"], config=config.name)
    write_json(output / "summary.json", {
        "description": f"{MODELS[model_name]} (experiments/conv_transformer.py) fine-tuned end to end for grading, "
                       "with finetune_grader.py's chosen recipe"
                       + (" and the convolution's board read in the head" if model_name == "conv" else ""),
        "generator": MODELS[model_name], "data_fingerprint": data["fingerprint"],
        "selection": "the epoch with the lowest validation MSE; the recipe is finetune_grader.py's choice, not re-swept",
        "chosen": asdict(config), "seeds": list(SEEDS), "runs": records,
        "validation_mean": {k: float(np.mean([r["validation"][k] for r in records])) for k in records[0]["validation"]},
        "test_rows": len(test_ids), "test_rows_sha256": rows_sha256(test_ids),
        "test_note": "Test scores are computed by conv_grading.py from test_predictions.npz, with every other method.",
    })
    print(json.dumps({f"{MODELS[model_name]}_seed_{r['seed']}": r["validation"] for r in records}, indent=1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only", choices=tuple(MODELS), help="Train one model on --seed only; writes no results")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    args = parser.parse_args()
    device = setup(args.device)
    data, generation = load_data(device)
    if args.only:
        train_run(args.only, args.seed, data, generation, device)
        return
    for model_name in MODELS:
        final(model_name, data, generation, device)


if __name__ == "__main__":
    main()

"""The transformer with body-sized convolutions over the board: does seeing the board as a picture help?

``null_rule_16`` reads a climb as a sequence of holds. This experiment adds convolution kernels the
size of a fully extended climber (23 x 23 cells of 4 in, 2.34 m) that look at the climb so far on a
picture of the board (35 columns by 38 rows, one channel per role, 0 where there is no hold or the
climb does not use it), and adds their response at each hold to that hold's logits, read out per
role from the transformer's state. experiments/conv_transformer_model.py has the model, the
derivation of the picture and the kernel size, and the training loop.

Everything except the model is the transformer's (experiments/generators.py has the protocol and the
scoring): ``null_rule_16``'s rows, split, task and recipe, nats per climb with and without the
decoding rules, and samples checked by kilter.quality.

- **Control**: ``transformer`` is the same model with no convolution (exactly ``ClimbTransformer``),
  trained by the same loop, so a difference from it is the convolution's.
- **Sweep** (seed 42, validation ``selection_nll_rules``): 32 and 64 channels at the body-sized
  kernel, and a 11 x 11 kernel (1.1 m, half a body) to test whether the body size matters.
- **Final**: the chosen configuration and the control on seeds 42, 43 and 44, each scored on
  validation and then once on test. Outputs: results/conv_transformer/ (sweep.csv, summary.json, and
  epochs.csv: every run's validation score after each epoch, copied from its git-ignored run folder)
  and results/conv_transformer/control/summary.json.

    .venv/bin/python experiments/conv_transformer.py                # sweep, then three seeds
    .venv/bin/python experiments/conv_transformer.py --stage sweep
    # One-off longer runs (writes no results): 32 epochs, never stopped early.
    .venv/bin/python experiments/conv_transformer.py --only body23_c32 body23_c64 --seed 42 --epochs 32 --no-early-stopping

``--epochs`` and ``--no-early-stopping`` only apply with ``--only``. They rename the runs (for example
``body23_c32_e32_nostop``) and enter their identities: the learning-rate schedule's warmup and cosine
decay stretch over the new number of epochs, and with no early stopping every epoch is trained, while
best.pt still keeps the epoch with the lowest validation ``selection_nll_rules``.
"""
import argparse
import csv
from dataclasses import replace
import json

import generators
from generators import (REFERENCE, ROOT, SEARCH_SEED, evaluate_run, final, likelihood_row, load_data, setup,
                        sweep, train_run)
from conv_transformer_model import TRAINER, ConvTransformerConfig

RUNS = ROOT / "runs" / "conv_transformer"
OUTPUT = ROOT / "results" / "conv_transformer"
# Model selection's committed copy of each reference run folder (its config.json and dataset.json).
COMMITTED_RUNS = ROOT / "results" / "model_selection" / "historical_uuid" / "runs"

CONTROL = ConvTransformerConfig("transformer", conv_channels=0)
BODY = ConvTransformerConfig("body23_c32")
SWEEP = (
    BODY,
    replace(BODY, name="body23_c64", conv_channels=64),
    replace(BODY, name="local11_c32", kernel=11),
)


def reference_runs(found=generators.reference_runs):
    """generators.reference_runs, falling back to the committed copy when a run folder is not on this machine."""
    return {seed: run if run.exists() else COMMITTED_RUNS / f"{REFERENCE}_s{seed}" for seed, run in found().items()}


def generation_data():
    """generators.load_data, reading ``null_rule_16``'s committed run copy when its run folder is not on this machine."""
    generators.reference_runs = reference_runs
    return load_data()


def chosen_runs(control=False):
    """Seed -> run folder of the chosen configuration's three seeds (or the control's), from results/."""
    summary = (OUTPUT / "control" if control else OUTPUT) / "summary.json"
    return {run["seed"]: ROOT / run["run"] for run in json.loads(summary.read_text())["runs"]}


def write_epochs():
    """results/conv_transformer/epochs.csv: each finished run's validation selection_nll_rules after every epoch."""
    rows = []
    for folder in sorted(RUNS.glob("*/summary.json")):
        summary = json.loads(folder.read_text())
        for line in (folder.parent / "metrics.jsonl").read_text().splitlines():
            entry = json.loads(line)
            rows.append({"config": summary["config"]["name"], "seed": summary["seed"], "epoch": entry["epoch"],
                         "validation_selection_nll_rules": entry["validation_selection_nll_rules"]})
    with (OUTPUT / "epochs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("sweep", "all"), default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        help="Only train these configurations on --seed (to run several at once); writes no results")
    parser.add_argument("--seed", type=int, default=SEARCH_SEED)
    parser.add_argument("--epochs", type=int, help="With --only: train this many epochs instead of the configuration's")
    parser.add_argument("--no-early-stopping", action="store_true",
                        help="With --only: train every epoch, without stopping after epochs that do not improve")
    args = parser.parse_args()
    if (args.epochs or args.no_early_stopping) and not args.only:
        parser.error("--epochs and --no-early-stopping only apply with --only")
    device = setup(args.device)
    data = generation_data()
    if args.only:
        unknown = set(args.only) - {c.name for c in (CONTROL, *SWEEP)}
        if unknown:
            parser.error(f"unknown configurations: {sorted(unknown)}")
        for config in (c for c in (CONTROL, *SWEEP) if c.name in args.only):
            run_data = data
            if args.epochs:
                config = replace(config, name=f"{config.name}_e{args.epochs}", epochs=args.epochs)
            if args.no_early_stopping:
                # Patience equal to the epoch count can never be reached; the recipe records it in the run's identity.
                train = replace(data["config"].train, patience=config.epochs)
                run_data = {**data, "config": replace(data["config"], train=train)}
                config = replace(config, name=f"{config.name}_nostop")
            train_run(TRAINER, config, args.seed, run_data, device, RUNS)
        return
    run_dir, summary = train_run(TRAINER, CONTROL, SEARCH_SEED, data, device, RUNS)
    control = {**TRAINER.config_dict(CONTROL), "parameters": summary["parameters"], "best_epoch": summary["best_epoch"],
               **likelihood_row(evaluate_run(TRAINER, run_dir, "validation", data, device, likelihood_only=True)["likelihood"]),
               "training_minutes": summary["training_minutes"]}
    chosen, rows = sweep(TRAINER, SWEEP, data, device, RUNS, OUTPUT)
    if args.stage == "all":
        final(TRAINER, chosen, rows, data, device, RUNS, OUTPUT,
              "null_rule_16 with body-sized convolutions over the board picture, read out per hold and role")
        (OUTPUT / "control").mkdir(parents=True, exist_ok=True)
        final(TRAINER, CONTROL, [control], data, device, RUNS, OUTPUT / "control",
              "Control: the same model and training loop with no convolution (ClimbTransformer)")
        write_epochs()


if __name__ == "__main__":
    main()

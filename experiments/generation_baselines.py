"""How do an LSTM and gradient-boosted trees compare with the transformer as climb generators?

experiments/lstm_generator.py and experiments/xgboost_generator.py train the two baselines on
``null_rule_16``'s task, rows and split (experiments/generators.py has the protocol). This script
scores the transformer ``null_rule_16`` (seeds 42, 43 and 44, the runs model selection recorded)
with exactly the same evaluation, then puts the three side by side:

nats per held-out climb from nothing, given the starts, and given the starts plus every other foot,
with the decoding rules and without, with real and null grades.

Outputs in results/generation_baselines/: summary.json (every number, mean and standard deviation
over seeds, and each seed) and comparison.csv (the main numbers, one row per method).

    .venv/bin/python experiments/lstm_generator.py
    .venv/bin/python experiments/xgboost_generator.py
    .venv/bin/python experiments/generation_baselines.py
"""
import argparse
import csv
import json
import statistics

import torch

from generators import (LIKELIHOOD_MODES, REFERENCE, ROOT, SEEDS, SPLITS, evaluate, evaluation_identity,
                        load_data, reference_runs, setup)
from kilter.config import write_json
from kilter.experiment import load_run
from kilter.identity import checkpoint_sha256

RUNS = ROOT / "runs" / "generation_baselines"
OUTPUT = ROOT / "results" / "generation_baselines"
# Method key, its results folder (None for the transformer), and its name in tables.
METHODS = (
    ("transformer", None, f"Transformer (`{REFERENCE}`)"),
    ("lstm", "lstm_generator", "LSTM"),
    ("xgboost", "xgboost_generator", "XGBoost"),
    # GenClimb, a published generator, retrained on this split (experiments/genclimb_baseline.py): folder:version.
    ("genclimb", "genclimb_baseline:genclimb", "GenClimb, as published (no angle)"),
    ("genclimb_angle", "genclimb_baseline:genclimb_angle", "GenClimb with the angle"),
)


def transformer_evaluations(data, device):
    """null_rule_16 scored by generators.evaluate on every seed and split."""
    evaluations = {}
    for seed, run in reference_runs().items():
        checkpoint = run / "best.pt"
        model_id = {"checkpoint_sha256": checkpoint_sha256(checkpoint), "run": str(run.relative_to(ROOT))}
        model = None
        for split in SPLITS:
            identity = evaluation_identity(model_id, split, data)
            path = RUNS / f"{REFERENCE}_s{seed}" / f"evaluation_{split}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            saved = json.loads(path.read_text()) if path.exists() else {}
            # Load the checkpoint only when an evaluation has to be redone.
            if saved.get("evaluation") != identity:
                model = model or load_run(checkpoint, device)[0]
                saved = evaluate(model, data, split, device, path, identity)
            evaluations[seed, split] = saved
    return evaluations


def baseline_evaluations(folder):
    """The baseline's per-seed evaluations, from its run folders (summary.json lists them).

    ``folder:version`` reads one version of a script that trains several (GenClimb's).
    """
    folder, _, version = folder.partition(":")
    summary = json.loads((ROOT / "results" / folder / "summary.json").read_text())
    if version:
        summary = {"chosen": summary["versions"][version]["config"], "runs": summary["versions"][version]["runs"]}
    evaluations = {}
    for record in summary["runs"]:
        for split in SPLITS:
            evaluations[record["seed"], split] = record[split]
    return summary, evaluations


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values), "values": values}


def flatten(evaluation):
    """Every reported number of one evaluation, by dotted name."""
    numbers = {}
    likelihood = evaluation["likelihood"]
    if "selection_nll_rules" not in likelihood:
        # GenClimb is scored from nothing only, with its real grade.
        numbers["likelihood.real.scratch_rules"] = likelihood["scratch"]["nll_rules"]
        numbers["likelihood.real.scratch"] = likelihood["scratch"]["nll_per_climb"]
        likelihood = {}
    for grade, block in (("real", likelihood), ("null", likelihood.get("null_grade"))):
        if not block:
            continue
        numbers[f"likelihood.{grade}.selection_nll_rules"] = block["selection_nll_rules"]
        numbers[f"likelihood.{grade}.selection_nll"] = block["selection_nll"]
        for mode in LIKELIHOOD_MODES:
            numbers[f"likelihood.{grade}.{mode}_rules"] = block[mode]["nll_rules"]
            numbers[f"likelihood.{grade}.{mode}"] = block[mode]["nll_per_climb"]
            numbers[f"likelihood.{grade}.{mode}_token_accuracy"] = block[mode]["token_accuracy"]
    return numbers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = setup(args.device)
    data = load_data()
    by_method, descriptions = {}, {}
    by_method["transformer"] = transformer_evaluations(data, device)
    for key, folder, _ in METHODS[1:]:
        descriptions[key], by_method[key] = baseline_evaluations(folder)

    summary = {"reference": REFERENCE, "seeds": list(SEEDS), "splits": list(SPLITS),
               "data_fingerprint": data["fingerprint"],
               "test_note": "The historical split's test set was open while the transformer was developed; "
                            "these are development numbers, as elsewhere on that split.",
               "methods": {}}
    comparison = []
    for key, folder, label in METHODS:
        evaluations = by_method[key]
        block = {"label": label, "results": folder and f"results/{folder}/"}
        if key != "transformer":
            block["chosen"] = descriptions[key]["chosen"]
            block["training"] = {r["seed"]: r["training"] for r in descriptions[key]["runs"]}
        for split in SPLITS:
            per_seed = {seed: flatten(evaluations[seed, split]) for seed in SEEDS}
            block[split] = {name: spread([per_seed[seed].get(name) for seed in SEEDS]) for name in per_seed[SEEDS[0]]}
            block[f"{split}_per_seed"] = per_seed
            means = {name: value["mean"] for name, value in block[split].items() if value}
            comparison.append({"model": key, "split": split, **{
                name: round(means[name], 4) if name in means else "" for name in (
                    "likelihood.real.selection_nll_rules", *(f"likelihood.real.{m}_rules" for m in LIKELIHOOD_MODES),
                    *(f"likelihood.real.{m}" for m in LIKELIHOOD_MODES), "likelihood.null.selection_nll_rules")}})
        summary["methods"][key] = block

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", summary)
    with (OUTPUT / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    for row in comparison:
        print(json.dumps(row))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()

"""How do an LSTM and gradient-boosted trees compare with the transformer as climb generators?

experiments/lstm_generator.py and experiments/xgboost_generator.py train the two baselines on
``null_rule_16``'s task, rows and split (experiments/generators.py has the protocol). This script
scores the transformer ``null_rule_16`` (seeds 42, 43 and 44, the runs model selection recorded)
with exactly the same evaluation, then puts the three side by side:

- **likelihood**: nats per held-out climb from nothing, given the starts, and given the starts
  plus every other foot, with the decoding rules and without, with real and null grades;
- **samples**: climbs generated with the decoding rules (and without, from nothing) at kilter's
  grade and angle cells, checked by kilter.quality.

Before it trusts its own sampling loop, it checks that the transformer's validation samples here
are exactly those of each run's quality_validation.json, which kilter's quality report wrote.

Outputs in results/generation_baselines/: summary.json (every number, mean and standard deviation
over seeds, and each seed), comparison.csv (the main numbers, one row per method), and
samples_by_grade.csv (sample statistics by grade, for the website's chart).

    .venv/bin/python experiments/lstm_generator.py
    .venv/bin/python experiments/xgboost_generator.py
    .venv/bin/python experiments/generation_baselines.py
"""
import argparse
import csv
import json
import statistics

import torch

from generators import (LIKELIHOOD_MODES, REFERENCE, ROOT, SAMPLE_CHECKS, SEEDS, SPLITS, evaluate,
                        evaluation_identity, load_data, reference_runs, setup)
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
# kilter.quality's method names for the transformer's own report.
QUALITY_NAMES = {"real": "real", "scratch": "v2_scratch", "scratch_unconstrained": "v2_scratch_unconstrained",
                 "scratch_null_grade": "v2_scratch_null_grade", "given_starts_feet": "v2_given_starts_feet"}
STATISTICS = ("holds", "feet", "finish_height", "largest_vertical_hand_gap")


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
            if saved.get("evaluation") != {**identity, "likelihood_only": False}:
                model = model or load_run(checkpoint, device)[0]
                saved = evaluate(model, data, split, device, path, identity)
            evaluations[seed, split] = saved
        check_reproduces_quality_report(run, evaluations[seed, "validation"])
    return evaluations


def check_reproduces_quality_report(run, evaluation):
    """The samples here must be exactly those kilter's quality report drew for the same run."""
    report = json.loads((run / "quality_validation.json").read_text())
    if report["prompts"]["sha256"] != evaluation["prompts"]["sha256"]:
        raise ValueError(f"{run.name}: prompts differ from its quality report")
    for method, name in QUALITY_NAMES.items():
        if report["samples"][name] != evaluation["samples"][method]:
            raise ValueError(f"{run.name}: {method} samples differ from {name} in its quality report")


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
    for method, block in evaluation["samples"].items():
        for check in (*SAMPLE_CHECKS, "well_formed"):
            if check in block:
                numbers[f"samples.{method}.{check}"] = block[check]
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
               "transformer_samples_reproduce_quality_report": True,
               "test_note": "The historical split's test set was open while the transformer was developed; "
                            "these are development numbers, as elsewhere on that split.",
               "methods": {}}
    comparison, by_grade = [], []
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
            for seed in SEEDS:
                for method, samples in evaluations[seed, split]["samples"].items():
                    for grade, values in samples["by_grade"].items():
                        by_grade.append({"model": key, "seed": seed, "split": split, "method": method,
                                         "grade": int(grade), **{s: values[s] for s in ("count", *STATISTICS)}})
            means = {name: value["mean"] for name, value in block[split].items() if value}
            comparison.append({"model": key, "split": split, **{
                name: round(means[name], 4) if name in means else "" for name in (
                    "likelihood.real.selection_nll_rules", *(f"likelihood.real.{m}_rules" for m in LIKELIHOOD_MODES),
                    *(f"likelihood.real.{m}" for m in LIKELIHOOD_MODES), "likelihood.null.selection_nll_rules",
                    "samples.scratch.legacy_valid_v1", "samples.scratch.starts_below_finishes",
                    "samples.scratch.explicit_feet_present", "samples.scratch.novel_vs_train",
                    "samples.scratch.holds_drop_V2_to_V11", "samples.scratch_unconstrained.schema_valid",
                    "samples.given_starts_feet.legacy_valid_v1", "samples.given_starts_feet.starts_below_finishes")}})
        summary["methods"][key] = block

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", summary)
    for name, rows in (("comparison.csv", comparison), ("samples_by_grade.csv", by_grade)):
        with (OUTPUT / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in comparison:
        print(json.dumps(row))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()

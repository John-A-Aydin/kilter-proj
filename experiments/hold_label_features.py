"""Do the hand-labelled hold types and grip directions help the final model when given as input features?

The final architecture (``body23_c32``: the transformer with the body-sized convolution, through
experiments/multiboard_model.py) trained on Kilter climbs only, with data/hold_labels.csv appended to every
hold's fixed features: the type one-hot and grip multi-hot of kilter.hold_labels (23 columns) and a flag for
labelled holds (experiments/hold_label_model.py). Every Kilter hold is labelled.

The comparison is the Kilter model of the each-board-alone ablation (experiments/ablations.py,
results/ablations/each_board_alone.json): the same code, rows, 16 epochs with every epoch trained, the
checkpoint at the lowest Kilter validation score, and seeds, without the labels. Scored on Kilter's held-out
validation and test rows: ``selection_nll_rules``, nats per climb with the decoding rules and the real grade,
averaged over the scratch, starts and starts-and-feet prompts.

Outputs: results/hold_label_features/summary.json.

    .venv/bin/python experiments/hold_label_features.py
"""
import argparse
from dataclasses import asdict, replace
import json

import numpy as np
import torch

from generators import ROOT, run_identity, setup, train_run
import ablation_models
from ablation_models import alone, train_alone
from conv_transformer import generation_data
import hold_label_model
from hold_label_model import LABELS, with_labels
from kilter.config import write_json
from kilter.experiment import SPLIT_IDS
from kilter.identity import file_sha256
from multiboard import CONV_CONFIG
import multiboard_model
from multiboard_model import LAYOUTS, TRAINER, MultiLegal, layout_key, load_data, recipe, score

RUNS = ROOT / "runs" / "hold_label_features"
OUTPUT = ROOT / "results" / "hold_label_features"
BASELINE = ROOT / "results" / "ablations" / "each_board_alone.json"
SEEDS = (42, 43, 44)
KILTER = LAYOUTS.index(("kilter", 1))
METRICS = ("selection_nll_rules", "scratch", "starts", "starts_feet")
# The name is part of each run's identity; it keeps the one these runs were trained under.
NAME = "ablation_alone_kilter_1_hold_labels"


def identity(config, seed, data, device):
    """ablation_models.ALONE's identity plus the labels file, hashing the code both use."""
    train = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("multiboard_alone_hold_labels", {
        "model": asdict(config), "train": train, "multiboard_data_sha256": data["multiboard"]["sha256"],
        "layouts": [layout_key(*k) for k in LAYOUTS], "coordinate_frequencies": data["config"].model.coordinate_frequencies,
        "alone_layout": layout_key(*LAYOUTS[data["alone_layout"]]), "selection": "own layout validation",
        "hold_labels": {"file": str(LABELS.relative_to(ROOT)), "sha256": file_sha256(LABELS)}},
        seed, data, device, [multiboard_model.__file__, ablation_models.__file__, hold_label_model.__file__],
        {"torch": torch.__version__})


class KILTER_LABELS:
    """generators.train_run's trainer: ablation_models.train_alone on a board with the hold labels."""
    sources = (multiboard_model.__file__, ablation_models.__file__, hold_label_model.__file__)
    identity = staticmethod(identity)
    train = staticmethod(train_alone)
    load = staticmethod(TRAINER.load)
    config_dict = staticmethod(TRAINER.config_dict)


def summarize(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = setup(args.device)
    kilter = generation_data()
    data = load_data(kilter)
    config = replace(CONV_CONFIG, name=NAME)
    data = {**data, "config": replace(data["config"], train=replace(data["config"].train, patience=config.epochs))}
    data = with_labels(alone(data, KILTER), kilter["board"])
    legal = MultiLegal(data["board"], data["hold_layouts"], data["max_holds"], device)
    baseline = {r["seed"]: r for r in json.loads(BASELINE.read_text())["runs"]}
    records = []
    for seed in SEEDS:
        run_dir, training = train_run(KILTER_LABELS, config, seed, data, device, RUNS)
        model = KILTER_LABELS.load(run_dir, data, device)
        record = {"seed": seed, "run": str(run_dir.relative_to(ROOT)),
                  "training": {k: v for k, v in training.items() if k not in ("config", "seed")}}
        for split in ("validation", "test"):
            s = score(model, data, SPLIT_IDS[split], device, legal, data["config"].train.p_null_grade)["kilter_1"]
            labelled = {"rows": s["rows"], "selection_nll_rules": s["selection_nll_rules"],
                        **{m: s[m]["nll_rules"] for m in ("scratch", "starts", "starts_feet")}}
            without = {m: baseline[seed][split]["kilter_1"][m] for m in METRICS}
            record[split] = {"with_labels": labelled, "without_labels": without,
                             "difference": labelled["selection_nll_rules"] - without["selection_nll_rules"]}
        records.append(record)
        print(json.dumps({"seed": seed, "test": record["test"]["difference"]}), flush=True)
        del model
    means = {split: {side: {m: summarize([r[split][side][m] for r in records]) for m in METRICS}
                     for side in ("with_labels", "without_labels")} | {"difference": summarize([r[split]["difference"] for r in records])}
             for split in ("validation", "test")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", {
        "description": __doc__.split("\n\n")[0], "config": TRAINER.config_dict(config), "labels": str(LABELS.relative_to(ROOT)),
        "labels_sha256": file_sha256(LABELS), "baseline": str(BASELINE.relative_to(ROOT)) + " (kilter_1)",
        "metric": "selection_nll_rules (nats per climb; lower is better); difference = with labels minus without",
        "seeds": list(SEEDS), "runs": records, "mean": means})
    print(json.dumps({split: means[split]["difference"] for split in means}, indent=1))


if __name__ == "__main__":
    main()

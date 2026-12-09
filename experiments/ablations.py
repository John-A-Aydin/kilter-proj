"""Ablations of the main method: the multi-board convolution model (experiments/multiboard.py --conv --no-early-stopping).

docs/ablations.md has the plan. Each ablation changes one thing about the full model, trains it on seeds
42, 43 and 44 with everything else identical (16 epochs, every epoch trained, the checkpoint at the lowest
Kilter validation score), and is scored on every layout's held-out test rows: ``selection_nll_rules``,
nats per climb with the decoding rules and the climb's real grade, averaged over the scratch, starts and
starts-and-feet prompts. The full model's numbers are main's results/multiboard/summary_conv_nostop.json.

The ablations:

- ``no_convolution``: no training; main's results/multiboard/summary_nostop.json (the same model without
  the body convolution, same seeds and schedule) is read in.
- ``no_null_grades``: the grade is never hidden in training (``p_null_grade`` 0 instead of 0.5). The model
  keeps its null-grade input, which is always 0. Scored with real grades only, as every model is.
- ``no_rule_loss``: illegal tokens are not masked in the training loss (``rule_loss`` off). Scoring still
  applies the rules.
- ``scratch_only``: every training row starts from an empty board (``p_scratch`` 1); never given holds.
- ``no_hold_geometry``: the transformer's hold features are all zero (experiments/ablation_models.py).
- ``no_position``: the position embedding is zeroed and frozen; the segment embedding stays
  (experiments/no_position_model.py).
- ``each_board_alone``: one model per layout, trained on that layout's rows only, its checkpoint chosen on
  that layout's validation rows (experiments/ablation_models.py). Seed s of the ablation is the 8 models
  trained on seed s.

Outputs: results/ablations/<name>.json for each ablation run here, and results/ablations/summary.json, the
table of every finished ablation against the full model.

    .venv/bin/python experiments/ablations.py no_null_grades                 # seeds 42, 43, 44 in turn
    .venv/bin/python experiments/ablations.py no_null_grades --seeds 43      # one seed (to run seeds in parallel)
    .venv/bin/python experiments/ablations.py --table                        # only rewrite summary.json
    .venv/bin/python experiments/ablations.py each_board_alone --smoke       # 1 epoch on 2,000 rows; writes no results
"""
import argparse
from dataclasses import replace
import json

import numpy as np

from generators import ROOT, setup, train_run
from kilter.config import write_json
from kilter.experiment import SPLIT_IDS
from multiboard import CONV_CONFIG, OUTPUT as MULTIBOARD
from multiboard_model import LAYOUT_NAMES, LAYOUTS, TRAINER, MultiLegal, layout_key, load_data, score
from conv_transformer import generation_data
from ablation_models import ALONE, NO_GEOMETRY, alone, without_geometry
from no_position_model import NO_POSITION

RUNS = ROOT / "runs" / "ablations"
OUTPUT = ROOT / "results" / "ablations"
SEEDS = (42, 43, 44)
FULL = MULTIBOARD / "summary_conv_nostop.json"
# Ablations that change only the training recipe: name -> the TrainConfig fields that differ.
RECIPE = {
    "no_null_grades": {"p_null_grade": 0.0},
    "no_rule_loss": {"rule_loss": False},
    "scratch_only": {"p_scratch": 1.0, "p_starts": 0.0, "p_random": 0.0},
}
# Ablations with their own trainer (experiments/ablation_models.py).
CUSTOM = ("no_hold_geometry", "each_board_alone", "no_position")
NAMES = (*RECIPE, *CUSTOM)
# Ablations already trained elsewhere: name -> their multi-board summary.
EXISTING = {
    "no_convolution": MULTIBOARD / "summary_nostop.json",
}
DESCRIPTIONS = {
    "no_null_grades": "Grade never hidden in training (p_null_grade 0, not 0.5)",
    "no_convolution": "No body convolution (experiments/multiboard.py --no-early-stopping)",
    "no_rule_loss": "Decoding rules not applied in the training loss (rule_loss off)",
    "scratch_only": "Training never gives holds (p_scratch 1, p_starts 0, p_random 0)",
    "no_hold_geometry": "Transformer hold features zeroed: a learned identity per hold, no position",
    "each_board_alone": "One model per layout, trained on that layout alone",
    "no_position": "No position embedding (zeroed and frozen); the segment embedding stays",
}
METRICS = ("selection_nll_rules", "scratch", "starts", "starts_feet")


def full_config(data):
    """The full model's config and data: body23_c32, 16 epochs, patience 16, as multiboard.py --conv --no-early-stopping."""
    config = replace(CONV_CONFIG, name="multiboard_conv_nostop")
    data = {**data, "config": replace(data["config"], train=replace(data["config"].train, patience=config.epochs))}
    return config, data


def ablated(name, data):
    """[(trainer, config, data)] for one seed of ``name``: one entry, or one per layout for each_board_alone."""
    config, data = full_config(data)
    config = replace(config, name=f"ablation_{name}")
    if name in RECIPE:
        train = replace(data["config"].train, **RECIPE[name])
        return [(TRAINER, config, {**data, "config": replace(data["config"], train=train)})]
    if name == "no_hold_geometry":
        return [(NO_GEOMETRY, config, without_geometry(data))]
    if name == "no_position":
        return [(NO_POSITION, config, data)]
    return [(ALONE, replace(config, name=f"ablation_alone_{layout_key(*key)}"), alone(data, i)) for i, key in enumerate(LAYOUTS)]


def smoke(data):
    """2,000 training rows of every layout (all of a smaller one's) and 300 validation rows; 1 epoch."""
    arrays = data["arrays"]
    rng = np.random.default_rng(0)
    splits = arrays["splits"].copy()
    for layout in range(len(LAYOUTS)):
        for split, keep in ((0, 2000), (1, 300)):
            rows = np.flatnonzero((splits == split) & (arrays["layouts"] == layout))
            if len(rows) > keep:
                splits[np.setdiff1d(rows, rng.choice(rows, keep, replace=False))] = 254
    return {**data, "arrays": {**arrays, "splits": splits}}


def per_seed(record, split):
    return {key: {m: s[m] for m in METRICS} for key, s in record[split].items()}


def aggregate(runs):
    """Each layout's mean and standard deviation over the seeds, for every metric."""
    out = {}
    for split in ("validation", "test"):
        out[split] = {}
        for key in runs[0][split]:
            values = [r[split][key] for r in runs]
            out[split][key] = {m: {"mean": float(np.mean([v[m] for v in values])),
                                   "std": float(np.std([v[m] for v in values], ddof=1)) if len(values) > 1 else 0.0}
                               for m in METRICS}
    return out


def load_summary(path):
    """A multi-board summary's runs, reduced to the per-layout metrics."""
    summary = json.loads(path.read_text())
    return [{"seed": r["seed"], "run": r["run"], **{s: per_seed(r, s) for s in ("validation", "test")}}
            for r in summary["runs"]]


def run(name, seeds, device, smoke_test=False):
    kilter = generation_data()
    data = {**load_data(kilter), "kilter_board": kilter["board"]}
    if smoke_test:
        data = smoke(data)
    plans = ablated(name, data)
    runs_root = ROOT / "runs" / "ablations_smoke" if smoke_test else RUNS
    path = OUTPUT / f"{name}.json"
    finished = {}
    for seed in seeds:
        record = {"seed": seed, "runs": [], "training": [], "validation": {}, "test": {}}
        for trainer, config, plan_data in plans:
            if smoke_test:
                config = replace(config, epochs=1)
            run_dir, training = train_run(trainer, config, seed, plan_data, device, runs_root)
            model = trainer.load(run_dir, plan_data, device)
            legal = MultiLegal(plan_data["board"], plan_data["hold_layouts"], plan_data["max_holds"], device)
            record["runs"].append(str(run_dir.relative_to(ROOT)))
            record["training"].append({k: v for k, v in training.items() if k not in ("config", "seed")})
            for split in ("validation", "test"):
                scores = score(model, plan_data, SPLIT_IDS[split], device, legal, plan_data["config"].train.p_null_grade)
                record[split].update({key: {"rows": s["rows"], "selection_nll_rules": s["selection_nll_rules"],
                                            **{m: s[m]["nll_rules"] for m in ("scratch", "starts", "starts_feet")}}
                                      for key, s in scores.items()})
            del model
        if len(record["runs"]) == 1:
            record["run"], record["training"] = record.pop("runs")[0], record["training"][0]
        finished[seed] = record
        print(json.dumps({"ablation": name, "seed": seed, "test": {k: v["selection_nll_rules"] for k, v in record["test"].items()}}),
              flush=True)
    if smoke_test:
        print(json.dumps({"smoke": "ok", "ablation": name, "layouts_scored": sorted(finished[seeds[0]]["test"])}))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Read just before writing, so seeds run in parallel processes keep each other's records.
    previous = {r["seed"]: r for r in json.loads(path.read_text())["runs"]} if path.exists() else {}
    previous.update(finished)
    runs = [previous[s] for s in sorted(previous)]
    write_json(path, {"ablation": name, "description": DESCRIPTIONS[name], "config": TRAINER.config_dict(plans[0][1]),
                      "changed_training": RECIPE.get(name, {}), "seeds": [r["seed"] for r in runs], "runs": runs,
                      "aggregate": aggregate(runs)})


def table():
    """results/ablations/summary.json: every finished ablation's per-layout scores against the full model."""
    full = load_summary(FULL)
    rows = {"full_model": {"description": "Full model (multi-board, body convolution)", "seeds": [r["seed"] for r in full],
                           "aggregate": aggregate(full)}}
    for name, path in EXISTING.items():
        runs = load_summary(path)
        rows[name] = {"description": DESCRIPTIONS[name], "seeds": [r["seed"] for r in runs], "aggregate": aggregate(runs)}
    for name in NAMES:
        path = OUTPUT / f"{name}.json"
        if path.exists():
            summary = json.loads(path.read_text())
            rows[name] = {"description": DESCRIPTIONS[name], "seeds": summary["seeds"], "aggregate": summary["aggregate"]}
    base = rows["full_model"]["aggregate"]
    for name, row in rows.items():
        row["difference"] = {split: {key: row["aggregate"][split][key]["selection_nll_rules"]["mean"]
                                     - base[split][key]["selection_nll_rules"]["mean"]
                                     for key in base[split] if key in row["aggregate"][split]}
                             for split in ("validation", "test")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", {
        "description": __doc__.split("\n\n")[0], "metric": "selection_nll_rules (nats per climb; lower is better), "
        "mean over seeds; difference = ablation minus full model", "layouts": {layout_key(*k): LAYOUT_NAMES[k] for k in LAYOUTS},
        "ablations": rows})
    keys = [layout_key(*k) for k in LAYOUTS]
    print("test".ljust(18) + "".join(k.rjust(13) for k in keys))
    for name, row in rows.items():
        print(name.ljust(18) + "".join(f"{row['aggregate']['test'][k]['selection_nll_rules']['mean']:13.2f}"
                                       if k in row["aggregate"]["test"] else "-".rjust(13) for k in keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ablation", nargs="?", choices=NAMES)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--table", action="store_true", help="Only rewrite results/ablations/summary.json")
    parser.add_argument("--smoke", action="store_true", help="1 epoch on 2,000 rows per layout, seed 42; writes no results")
    args = parser.parse_args()
    if args.ablation and not args.table:
        run(args.ablation, [args.seeds[0]] if args.smoke else args.seeds, setup(args.device), args.smoke)
        if args.smoke:
            return
    table()


if __name__ == "__main__":
    main()

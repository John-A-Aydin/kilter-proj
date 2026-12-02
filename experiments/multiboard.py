"""Does training on Tension and MoonBoard climbs too make a better Kilter model? (docs/multi_board.md)

``null_rule_16``'s transformer and recipe, trained on Kilter, Tension (1, 2 Mirror, 2 Spray) and
MoonBoard (2016, 2024, Masters 2017, Masters 2019) climbs together, with the board layout as a
condition (experiments/multiboard_model.py has the data, model and rules). The checkpoint is the epoch
with the lowest Kilter validation ``selection_nll_rules``.

Judged first on Kilter: validation and test nats per climb with the decoding rules, against the same
transformer trained on Kilter alone by the same loop on the same seed (experiments/conv_transformer.py's
control). The Kilter rows, split and rules are identical, so the comparison is exact. Every other
layout is scored on its own validation and test rows as well.

Outputs in results/multiboard/summary.json.

    .venv/bin/python experiments/multiboard.py                  # seed 42
    .venv/bin/python experiments/multiboard.py --seeds 42 43 44
    .venv/bin/python experiments/multiboard.py --smoke          # 1 epoch on 3,000 rows, to check the pipeline
    .venv/bin/python experiments/multiboard.py --no-early-stopping  # all 16 epochs; results/multiboard/summary_nostop.json

``--no-early-stopping`` trains every epoch (patience set to the epoch count, recorded in the run's identity)
while best.pt still keeps the epoch with the lowest Kilter validation score. The Kilter-only control trained
all 16 epochs too, since its patience was never reached, so this compares the two over the same schedule.
"""
import argparse
from dataclasses import replace
import json

import numpy as np

from conv_transformer import OUTPUT as CONV_OUTPUT, generation_data
from conv_transformer_model import ConvTransformerConfig
from generators import ROOT, setup, train_run
from kilter.config import write_json
from kilter.experiment import SPLIT_IDS
from multiboard_model import LAYOUT_NAMES, LAYOUTS, TRAINER, MultiLegal, layout_key, load_data, score

RUNS = ROOT / "runs" / "multiboard"
OUTPUT = ROOT / "results" / "multiboard"
CONFIG = ConvTransformerConfig("multiboard", conv_channels=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--smoke", action="store_true", help="One epoch on 3,000 training rows; writes nothing to results/")
    parser.add_argument("--no-early-stopping", action="store_true",
                        help="Train every epoch; writes results/multiboard/summary_nostop.json")
    args = parser.parse_args()
    device = setup(args.device)
    data = load_data(generation_data())
    config, runs, summary_name = CONFIG, RUNS, "summary.json"
    if args.no_early_stopping:
        data = {**data, "config": replace(data["config"], train=replace(data["config"].train, patience=CONFIG.epochs))}
        config, summary_name = replace(CONFIG, name="multiboard_nostop"), "summary_nostop.json"
    if args.smoke:
        keep = np.flatnonzero(data["arrays"]["splits"] == 0)
        rng = np.random.default_rng(0)
        drop = np.setdiff1d(keep, rng.choice(keep, 3000, replace=False))
        splits = data["arrays"]["splits"].copy()
        splits[drop] = 254
        data = {**data, "arrays": {**data["arrays"], "splits": splits}}
        config, runs = replace(config, name=f"{config.name}_smoke", epochs=1), ROOT / "runs" / "multiboard_smoke"
    control = {r["seed"]: r for r in json.loads((CONV_OUTPUT / "control" / "summary.json").read_text())["runs"]}
    legal = MultiLegal(data["board"], data["hold_layouts"], data["max_holds"], device)
    records = []
    for seed in args.seeds:
        run_dir, training = train_run(TRAINER, config, seed, data, device, runs)
        model = TRAINER.load(run_dir, data, device)
        record = {"seed": seed, "run": str(run_dir.relative_to(ROOT)),
                  "training": {k: v for k, v in training.items() if k not in ("config", "seed")}}
        for split in ("validation", "test"):
            scores = score(model, data, SPLIT_IDS[split], device, legal, 0.5)
            record[split] = {key: {"rows": s["rows"], "selection_nll_rules": s["selection_nll_rules"],
                                   **{m: s[m]["nll_rules"] for m in ("scratch", "starts", "starts_feet")}}
                             for key, s in scores.items()}
            if seed in control:
                kilter_alone = control[seed][split]["likelihood"]["selection_nll_rules"]
                record[split]["kilter_1"]["kilter_alone"] = kilter_alone
                record[split]["kilter_1"]["difference"] = record[split]["kilter_1"]["selection_nll_rules"] - kilter_alone
        records.append(record)
        print(json.dumps({"seed": seed, "kilter": {s: record[s]["kilter_1"] for s in ("validation", "test")}}), flush=True)
    if args.smoke:
        print(json.dumps({"smoke": "ok", "layouts_scored": list(records[0]["validation"])}))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / summary_name, {
        "description": __doc__.split("\n\n")[0], "config": TRAINER.config_dict(config),
        "patience": data["config"].train.patience,
        "layouts": {layout_key(*k): LAYOUT_NAMES[k] for k in LAYOUTS}, "data": data["multiboard"], "runs": records,
    })


if __name__ == "__main__":
    main()

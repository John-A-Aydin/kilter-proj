"""Does training on Tension and MoonBoard climbs too make a better Kilter model? (docs/multi_board.md)

``null_rule_16``'s transformer and recipe, trained on Kilter, Tension (1, 2 Mirror, 2 Spray) and
MoonBoard (2016, 2024, Masters 2017, Masters 2019) climbs together, with the board layout as a
condition (experiments/multiboard_model.py has the data, model and rules). The checkpoint is the epoch
with the lowest Kilter validation ``selection_nll_rules``. ``--conv`` adds body23_c32's body-sized
convolution, one set of weights over every board's own 4-inch grid.

Judged first on Kilter: validation and test nats per climb with the decoding rules, against the same
architecture trained on Kilter alone by the same loop on the same seed (experiments/conv_transformer.py's
control for the transformer, its body23_c32 runs for ``--conv``). The Kilter rows, split and rules are
identical, so the comparison is exact. Every other layout is scored on its own validation and test rows
as well.

    .venv/bin/python experiments/multiboard.py                  # seed 42 -> results/multiboard/summary.json
    .venv/bin/python experiments/multiboard.py --seeds 42 43 44
    .venv/bin/python experiments/multiboard.py --smoke          # 1 epoch on 3,000 rows, to check the pipeline
    .venv/bin/python experiments/multiboard.py --no-early-stopping                       # summary_nostop.json
    .venv/bin/python experiments/multiboard.py --conv --no-early-stopping --seeds 42 43 44  # summary_conv_nostop.json
    .venv/bin/python experiments/multiboard.py --epochs 24 --no-early-stopping           # summary_e24_nostop.json
    .venv/bin/python experiments/multiboard.py --conv --d-model 256 --heads 8 --no-early-stopping   # summary_conv_d256_h8_nostop.json

``--no-early-stopping`` trains every epoch (patience set to the epoch count, recorded in the run's identity)
while best.pt still keeps the epoch with the lowest Kilter validation score. The Kilter-only runs trained
all 16 epochs too, since their patience was never reached, so this compares the two over the same
schedule. ``--epochs`` stretches the schedule's warmup and cosine decay over that many epochs; the
comparison stays with the 16-epoch Kilter-only runs. ``--d-model``, ``--layers`` and ``--heads`` change the
transformer's size (null_rule_16's is 192, 6 and 6), and the comparison stays with the same Kilter-only
runs. Each option set writes its own summary, named after the run (``multiboard_conv_e24_nostop`` ->
``summary_conv_e24_nostop.json``, ``multiboard_conv_d256_l8_h8_nostop`` -> ``summary_conv_d256_l8_h8_nostop.json``).

Every run also adds its epochs to results/multiboard/epochs.csv (training loss and Kilter validation
after each epoch, for every run any summary lists), which ``--write-epochs`` rewrites alone.
"""
import argparse
import csv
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
CONV_CONFIG = ConvTransformerConfig("multiboard_conv")          # body23_c32: 32 channels, 23 x 23 cells


def kilter_alone(conv):
    """Seed -> the Kilter-only run of the same architecture, from experiments/conv_transformer.py's results."""
    path = CONV_OUTPUT / "summary.json" if conv else CONV_OUTPUT / "control" / "summary.json"
    return {r["seed"]: r for r in json.loads(path.read_text())["runs"]}


def means(records):
    """Each layout's split scores averaged over the runs, with the Kilter-only comparison where every run has one."""
    out = {}
    for split in ("validation", "test"):
        out[split] = {}
        for key in records[0][split]:
            values = [r[split][key] for r in records]
            out[split][key] = {m: float(np.mean([v[m] for v in values]))
                               for m in ("selection_nll_rules", "scratch", "starts", "starts_feet")}
            if all("kilter_alone" in v for v in values):
                out[split][key]["kilter_alone"] = float(np.mean([v["kilter_alone"] for v in values]))
                out[split][key]["difference"] = float(np.mean([v["difference"] for v in values]))
    return out


def write_epochs():
    """results/multiboard/epochs.csv: each epoch of every run that a summary in results/multiboard/ lists."""
    rows = []
    for path in sorted(OUTPUT.glob("summary*.json")):
        summary = json.loads(path.read_text())
        for run in summary["runs"]:
            for line in (ROOT / run["run"] / "metrics.jsonl").read_text().splitlines():
                epoch = json.loads(line)
                rows.append({"config": summary["config"]["name"], "seed": run["seed"], "epoch": epoch["epoch"],
                             "train_loss": epoch["train_loss"],
                             "validation_selection_nll_rules": epoch["validation_selection_nll_rules"]})
    with (OUTPUT / "epochs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--conv", action="store_true", help="Add body23_c32's convolution")
    parser.add_argument("--epochs", type=int, help="Train this many epochs instead of 16")
    parser.add_argument("--d-model", type=int, help="Transformer width instead of 192")
    parser.add_argument("--layers", type=int, help="Transformer layers instead of 6")
    parser.add_argument("--heads", type=int, help="Attention heads instead of 6 (d_model must divide by it)")
    parser.add_argument("--smoke", action="store_true", help="One epoch on 3,000 training rows; writes nothing to results/")
    parser.add_argument("--no-early-stopping", action="store_true", help="Train every epoch")
    parser.add_argument("--write-epochs", action="store_true", help="Only rewrite results/multiboard/epochs.csv")
    args = parser.parse_args()
    if args.write_epochs:
        return write_epochs()
    device = setup(args.device)
    data = load_data(generation_data())
    config, runs = CONV_CONFIG if args.conv else CONFIG, RUNS
    if args.d_model:
        config = replace(config, name=f"{config.name}_d{args.d_model}", d_model=args.d_model)
    if args.layers:
        config = replace(config, name=f"{config.name}_l{args.layers}", n_layers=args.layers)
    if args.heads:
        config = replace(config, name=f"{config.name}_h{args.heads}", n_heads=args.heads)
    if config.d_model % config.n_heads:
        parser.error(f"d_model {config.d_model} does not divide into {config.n_heads} heads")
    if args.epochs:
        config = replace(config, name=f"{config.name}_e{args.epochs}", epochs=args.epochs)
    if args.no_early_stopping:
        data = {**data, "config": replace(data["config"], train=replace(data["config"].train, patience=config.epochs))}
        config = replace(config, name=f"{config.name}_nostop")
    summary_name = "summary" + config.name.removeprefix("multiboard") + ".json"
    if args.smoke:
        keep = np.flatnonzero(data["arrays"]["splits"] == 0)
        rng = np.random.default_rng(0)
        drop = np.setdiff1d(keep, rng.choice(keep, 3000, replace=False))
        splits = data["arrays"]["splits"].copy()
        splits[drop] = 254
        data = {**data, "arrays": {**data["arrays"], "splits": splits}}
        config, runs = replace(config, name=f"{config.name}_smoke", epochs=1), ROOT / "runs" / "multiboard_smoke"
    alone = kilter_alone(args.conv)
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
            if seed in alone:
                kilter = alone[seed][split]["likelihood"]["selection_nll_rules"]
                record[split]["kilter_1"]["kilter_alone"] = kilter
                record[split]["kilter_1"]["difference"] = record[split]["kilter_1"]["selection_nll_rules"] - kilter
        records.append(record)
        print(json.dumps({"seed": seed, "kilter": {s: record[s]["kilter_1"] for s in ("validation", "test")}}), flush=True)
    if args.smoke:
        print(json.dumps({"smoke": "ok", "layouts_scored": list(records[0]["validation"])}))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / summary_name, {
        "description": __doc__.split("\n\n")[0], "config": TRAINER.config_dict(config),
        "patience": data["config"].train.patience, "kilter_alone": "body23_c32" if args.conv else "transformer (control)",
        "layouts": {layout_key(*k): LAYOUT_NAMES[k] for k in LAYOUTS}, "data": data["multiboard"],
        "runs": records, "mean": means(records),
    })
    write_epochs()


if __name__ == "__main__":
    main()

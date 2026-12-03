"""Do losses that ask the boards to share knowledge make a better multi-board model? (board_sharing_model.py)

Each configuration is ``body23_c32`` trained on every board (experiments/multiboard.py --conv
--no-early-stopping) with one way of sharing switched on, on seed 42. It is scored as multiboard.py scores
its runs: nats per climb with the decoding rules on every layout's validation and test rows, and compared
with the same model trained without it on the same seed (results/multiboard/summary_conv_nostop.json) and
with ``body23_c32`` trained on Kilter alone.

Outputs in results/board_sharing/summary.json.

    .venv/bin/python experiments/board_sharing.py                    # every configuration, seed 42
    .venv/bin/python experiments/board_sharing.py --only align10     # one
    .venv/bin/python experiments/board_sharing.py --smoke            # 1 epoch of each on 3,000 rows
"""
import argparse
from dataclasses import asdict, replace
import json

import numpy as np

from board_sharing_model import TRAINER, SharingConfig
from conv_transformer import OUTPUT as CONV_OUTPUT, generation_data
from generators import ROOT, setup, train_run
from kilter.config import write_json
from kilter.experiment import SPLIT_IDS
from multiboard_model import LAYOUT_NAMES, LAYOUTS, MultiLegal, layout_key, load_data, score

RUNS = ROOT / "runs" / "board_sharing"
OUTPUT = ROOT / "results" / "board_sharing"
BASELINE = ROOT / "results" / "multiboard" / "summary_conv_nostop.json"
CONFIGS = [
    SharingConfig("layout_drop50", layout_dropout=0.5),
    SharingConfig("identity_drop30", identity_dropout=0.3),
    SharingConfig("adversary10", adversary=0.1),
    SharingConfig("align10", align=0.1),
    SharingConfig("grade_aux10", grade_aux=0.1),
    SharingConfig("combined", layout_dropout=0.5, identity_dropout=0.3, align=0.1),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", nargs="+", choices=[c.name for c in CONFIGS])
    parser.add_argument("--smoke", action="store_true", help="One epoch of each on 3,000 training rows; writes nothing")
    args = parser.parse_args()
    device = setup(args.device)
    data = load_data(generation_data())
    configs, runs = [c for c in CONFIGS if not args.only or c.name in args.only], RUNS
    if args.smoke:
        keep = np.flatnonzero(data["arrays"]["splits"] == 0)
        drop = np.setdiff1d(keep, np.random.default_rng(0).choice(keep, 3000, replace=False))
        splits = data["arrays"]["splits"].copy()
        splits[drop] = 254
        data = {**data, "arrays": {**data["arrays"], "splits": splits}}
        configs, runs = [replace(c, name=f"{c.name}_smoke", epochs=1) for c in configs], ROOT / "runs" / "board_sharing_smoke"
    legal = MultiLegal(data["board"], data["hold_layouts"], data["max_holds"], device)
    baseline = next(r for r in json.loads(BASELINE.read_text())["runs"] if r["seed"] == args.seed)
    kilter_alone = {r["seed"]: r for r in json.loads((CONV_OUTPUT / "summary.json").read_text())["runs"]}[args.seed]
    summary_path = OUTPUT / "summary.json"
    records = {} if args.smoke or not summary_path.exists() else json.loads(summary_path.read_text())["runs"]
    for config in configs:
        run_dir, training = train_run(TRAINER, config, args.seed, data, device, runs)
        model = TRAINER.load(run_dir, data, device)
        record = {"config": asdict(config), "seed": args.seed, "run": str(run_dir.relative_to(ROOT)),
                  "training": {k: v for k, v in training.items() if k not in ("config", "seed")}}
        for split in ("validation", "test"):
            scores = score(model, data, SPLIT_IDS[split], device, legal, 0.5)
            record[split] = {key: {"rows": s["rows"], "selection_nll_rules": s["selection_nll_rules"],
                                   **{m: s[m]["nll_rules"] for m in ("scratch", "starts", "starts_feet")},
                                   "difference_from_multiboard": s["selection_nll_rules"]
                                   - baseline[split][key]["selection_nll_rules"]}
                             for key, s in scores.items()}
            record[split]["kilter_1"]["difference_from_kilter_alone"] = (
                record[split]["kilter_1"]["selection_nll_rules"] - kilter_alone[split]["likelihood"]["selection_nll_rules"])
        records[config.name] = record
        print(json.dumps({"config": config.name, "kilter": {s: round(record[s]["kilter_1"]["selection_nll_rules"], 3)
                                                             for s in ("validation", "test")}}), flush=True)
        if not args.smoke:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            write_json(summary_path, {
                "description": __doc__.split("\n\n")[0], "seed": args.seed,
                "baseline": {"run": baseline["run"], **{s: {k: v["selection_nll_rules"] for k, v in baseline[s].items()}
                                                        for s in ("validation", "test")}},
                "kilter_alone": {s: kilter_alone[s]["likelihood"]["selection_nll_rules"] for s in ("validation", "test")},
                "layouts": {layout_key(*k): LAYOUT_NAMES[k] for k in LAYOUTS}, "runs": records})


if __name__ == "__main__":
    main()

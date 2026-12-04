"""Does telling the model whether a climb allows matching (no-match 1, matching 0) help it predict climbs?

The best transformer (``null_rule_16``'s model and recipe) and the best convolution model
(``body23_c32``) are trained again with the no-match flag as a condition
(experiments/no_match_model.py), on seeds 42, 43 and 44. Their counterparts without the flag are
experiments/conv_transformer.py's control and chosen model, trained by the same loop on the same
seeds, so each seed is a paired comparison and the flag is the only difference.

Scored as everywhere: nats per climb with the decoding rules, mean over the three given-hold modes
(``selection_nll_rules``), on validation and test. Two diagnostics:

- **by_flag**: the same score on the no-match climbs and on the matching climbs alone, with and
  without the flag, to see where any gain comes from.
- **flipped**: the flag model on validation with every flag inverted. If it is clearly worse than with
  the true flags, the model uses the flag.

No samples are drawn: kilter.sampling builds conditions without the flag. Outputs:
results/no_match/summary.json.

    .venv/bin/python experiments/no_match.py
    .venv/bin/python experiments/no_match.py --only body23_c32 --seed 43   # one run; writes no results
"""
import argparse
import json

import numpy as np

import conv_transformer_model
from conv_transformer import OUTPUT as CONV_OUTPUT, chosen_runs, generation_data
from conv_transformer_model import ConvTransformerConfig
from generators import ROOT, SEEDS, evaluate_run, setup, train_run
from kilter.config import write_json
from kilter.experiment import SPLIT_IDS, evaluate_grades
from kilter.sampling import LegalTokens
from no_match_model import TRAINER, with_no_match

RUNS = ROOT / "runs" / "no_match"
OUTPUT = ROOT / "results" / "no_match"
CONFIGS = (ConvTransformerConfig("transformer", conv_channels=0), ConvTransformerConfig("body23_c32"))
MODES = ("scratch", "starts", "starts_feet")


def score(likelihood):
    return {"selection_nll_rules": likelihood["selection_nll_rules"],
            **{mode: likelihood[mode]["nll_rules"] for mode in MODES},
            "null_grade_selection_nll_rules": likelihood["null_grade"]["selection_nll_rules"]}


def by_flag(model, data, split, device, flags):
    """selection_nll_rules on each flag value's rows of ``split`` alone, scored as its own split."""
    arrays, legal = data["arrays"], LegalTokens(data["board"], data["max_holds"], device)
    split_id = SPLIT_IDS[split]
    out = {}
    for value in (0, 1):
        rows = (arrays["splits"] == split_id) & (flags == value)
        subset = {**arrays, "splits": np.where(rows, split_id, 254).astype(np.uint8)}
        out[str(value)] = {"rows": int(rows.sum()),
                           "selection_nll_rules": evaluate_grades(model, subset, split_id, device, 0.5, legal=legal)["selection_nll_rules"]}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only", choices=[c.name for c in CONFIGS], help="Train one configuration on --seed; writes no results")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    args = parser.parse_args()
    device = setup(args.device)
    plain = generation_data()
    data = with_no_match(plain)
    flags = data["arrays"]["conditions"][:, 2].astype(int)
    if args.only:
        train_run(TRAINER, next(c for c in CONFIGS if c.name == args.only), args.seed, data, device, RUNS)
        return
    flipped = {**data, "arrays": {**data["arrays"], "conditions": np.concatenate(
        [data["arrays"]["conditions"][:, :2], 1 - data["arrays"]["conditions"][:, 2:]], axis=1)}}
    summary = {"description": __doc__.split("\n\n")[0], "seeds": list(SEEDS),
               "labels": {"rows": len(flags), "no_match_rows": int(flags.sum())}, "configurations": {}}
    for config in CONFIGS:
        baseline_summary = json.loads((CONV_OUTPUT / ("control" if config.conv_channels == 0 else "") / "summary.json").read_text())
        baseline_runs = chosen_runs(control=config.conv_channels == 0)
        records = []
        for seed in SEEDS:
            run_dir, training = train_run(TRAINER, config, seed, data, device, RUNS)
            model = TRAINER.load(run_dir, data, device)
            baseline_model = conv_transformer_model.load(baseline_runs[seed], plain, device)
            base = next(r for r in baseline_summary["runs"] if r["seed"] == seed)
            record = {"seed": seed, "run": str(run_dir.relative_to(ROOT)), "best_epoch": training["best_epoch"],
                      "parameters": training["parameters"], "with_flag": {}, "without_flag": {}, "difference": {}}
            for split in ("validation", "test"):
                record["with_flag"][split] = score(evaluate_run(TRAINER, run_dir, split, data, device, likelihood_only=True)["likelihood"])
                record["without_flag"][split] = score(base[split]["likelihood"])
                record["difference"][split] = {k: record["with_flag"][split][k] - record["without_flag"][split][k]
                                               for k in record["with_flag"][split]}
                record["with_flag"][f"{split}_by_flag"] = by_flag(model, data, split, device, flags)
                record["without_flag"][f"{split}_by_flag"] = by_flag(baseline_model, plain, split, device, flags)
            legal = LegalTokens(data["board"], data["max_holds"], device)
            record["with_flag"]["validation_flipped"] = evaluate_grades(model, flipped["arrays"], SPLIT_IDS["validation"],
                                                                        device, 0.5, legal=legal)["selection_nll_rules"]
            records.append(record)
            print(json.dumps({"config": config.name, "seed": seed, "difference": record["difference"]}), flush=True)
        mean = lambda get: float(np.mean([get(r) for r in records]))
        summary["configurations"][config.name] = {
            "config": TRAINER.config_dict(config), "runs": records,
            "mean": {split: {"with_flag": mean(lambda r: r["with_flag"][split]["selection_nll_rules"]),
                             "without_flag": mean(lambda r: r["without_flag"][split]["selection_nll_rules"]),
                             "difference": mean(lambda r: r["difference"][split]["selection_nll_rules"])}
                     for split in ("validation", "test")},
        }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", summary)
    print(json.dumps({name: c["mean"] for name, c in summary["configurations"].items()}, indent=1))


if __name__ == "__main__":
    main()

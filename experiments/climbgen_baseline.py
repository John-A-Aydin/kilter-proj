"""Boardsesh's climbgen writer, retrained on this project's split, as a generation baseline.

climbgen (https://huggingface.co/fisharmnic/boardsesh-climbgen) is the small transformer that writes
climbs in the Boardsesh app, one model per board layout (experiments/climbgen_model.py reimplements
its v2 writer from its training script). Its published Kilter model was trained on Boardsesh snapshots
that include this project's validation and test climbs, so this script retrains it from scratch on
exactly the rows and split of ``null_rule_16`` (experiments/generators.py checks them against its data
fingerprint): 303,547 training, 16,936 validation and 16,897 test rows. It is conditioned on the angle
and the grade, like every other generator here, without climbgen's keyword tags.

climbgen's own settings (no search) on seeds 42, 43 and 44. Each run keeps the epoch with the lowest
validation nats per climb, and is then scored on validation and test:

nats per climb from nothing, ``-log p(holds + EOS | angle, grade)``, without and with the decoding rules
carried over to climbgen's order (climbgen_model.LegalTokens). climbgen writes holds by height, so a
climb's start holds are not at the front of its sequence and cannot be given to it: only the
from-nothing mode is scored, as for GenClimb.

Outputs in results/climbgen_baseline/: summary.json (every number for every seed); training runs go to
runs/climbgen_baseline/.

    .venv/bin/python experiments/climbgen_baseline.py
    .venv/bin/python experiments/climbgen_baseline.py --seed 43 --only   # one run, for running several at once
    .venv/bin/python experiments/climbgen_baseline.py --check            # untrained model: every held-out climb is legal
"""
import argparse
import json
import time

import numpy as np

from generators import ROOT, SEEDS, SPLITS, evaluation_identity, load_data, setup, train_run
from climbgen_model import TRAINER, ClimbgenConfig, LegalTokens, build, encode, nats_per_climb
from kilter.config import write_json

RUNS = ROOT / "runs" / "climbgen_baseline"
OUTPUT = ROOT / "results" / "climbgen_baseline"
CONFIG = ClimbgenConfig("climbgen")


def evaluate_run(run_dir, split, data, device):
    identity = evaluation_identity(json.loads((run_dir / "identity.json").read_text())["run_id"], split, data,
                                   extra_sources=[__file__, *TRAINER.sources])
    path = run_dir / f"evaluation_{split}.json"
    if path.exists() and json.loads(path.read_text()).get("evaluation") == identity:
        return json.loads(path.read_text())
    started = time.time()
    model, vocab = TRAINER.load(run_dir, data, device)
    tokens = encode(data)[1][split][0]
    result = {"evaluation": identity, "split": split,
              "likelihood": {"scratch": nats_per_climb(model, tokens, device, LegalTokens(vocab, data["max_holds"], device))},
              "minutes": round((time.time() - started) / 60, 2)}
    write_json(path, result)
    return result


def check(data, device):
    """Every validation and test climb is allowed by the rules (an untrained model gives it a finite score)."""
    vocab, splits = encode(data)
    model = build(CONFIG, vocab, data).to(device)
    legal = LegalTokens(vocab, data["max_holds"], device)
    for split in SPLITS:
        result = nats_per_climb(model, splits[split][0], device, legal)
        print(split, json.dumps(result), flush=True)
        if not np.isfinite(result["nll_rules"]):
            raise ValueError(f"A {split} climb breaks the rules carried over to climbgen's order")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="store_true", help="Only train --seed; writes no results")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--check", action="store_true", help="Check the rules against every held-out climb and stop")
    args = parser.parse_args()
    device = setup("auto")
    data = load_data()
    if args.check:
        return check(data, device)
    if args.only:
        train_run(TRAINER, CONFIG, args.seed, data, device, RUNS)
        return
    runs = []
    for seed in SEEDS:
        run_dir, summary = train_run(TRAINER, CONFIG, seed, data, device, RUNS)
        evaluations = {split: evaluate_run(run_dir, split, data, device) for split in SPLITS}
        runs.append({"seed": seed, "run": str(run_dir.relative_to(ROOT)), "run_id": summary["run_id"],
                     "training": {k: v for k, v in summary.items() if k not in {"config", "seed", "run_id"}},
                     **evaluations})
        print(json.dumps({"seed": seed, **{split: e["likelihood"]["scratch"] for split, e in evaluations.items()}}),
              flush=True)
    scratch = {split: [r[split]["likelihood"]["scratch"]["nll_rules"] for r in runs] for split in SPLITS}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", {
        "description": "Boardsesh climbgen v2 writer (huggingface.co/fisharmnic/boardsesh-climbgen) reimplemented "
                       "and retrained on null_rule_16's rows and split, conditioned on angle and grade",
        "data_fingerprint": data["fingerprint"], "seeds": list(SEEDS),
        "selection": "epoch with the lowest validation nats per climb",
        "config": TRAINER.config_dict(CONFIG),
        "scratch_rules": {split: {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": v}
                          for split, v in scratch.items()},
        "runs": runs})
    print(json.dumps({split: round(float(np.mean(v)), 2) for split, v in scratch.items()}), flush=True)


if __name__ == "__main__":
    main()

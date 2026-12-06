"""GenClimb, retrained on this project's split, as a generation baseline.

GenClimb (https://github.com/dotmstfa/GenClimb) is a published Kilter climb generator: a
sequence-to-sequence transformer that reads the board and the grade and writes the climb's holds
(experiments/genclimb_model.py reimplements it from its training script). Its published model was
trained on a different set of climbs, with a 90/10 split taken in database order, so this script
retrains it from scratch on exactly the rows and split of ``null_rule_16`` (experiments/generators.py
checks them against its data fingerprint): 303,547 training, 16,936 validation and 16,897 test rows.

Two versions, each with GenClimb's own settings (no search) on seeds 42, 43 and 44:

- ``genclimb``: as published. The source is the board and the V grade; there is no angle input.
- ``genclimb_angle``: the wall angle added to the source as one more token, so it is conditioned
  like every other model here.

Each keeps the epoch with the lowest validation nats per climb (GenClimb itself keeps its last
epoch), and is then scored on validation and test:

nats per climb from nothing, ``-log p(climb + EOS | source)``, without and with the decoding rules
carried over to GenClimb's sequences (genclimb_model.LegalTokens). GenClimb has no way to be given
part of a climb, so only the from-nothing mode is scored.

Outputs in results/genclimb_baseline/: summary.json (every number for every seed); training runs go
to runs/genclimb_baseline/. experiments/generation_baselines.py puts them next to the others.

    .venv/bin/python experiments/genclimb_baseline.py
    .venv/bin/python experiments/genclimb_baseline.py --only genclimb_angle --seed 43   # one run, for running several at once
"""
import argparse
import json
import time

import numpy as np

from generators import ROOT, SEEDS, SPLITS, evaluation_identity, load_data, setup, train_run
from genclimb_model import TRAINER, GenClimbConfig, LegalTokens, Vocabulary, nats_per_climb
from kilter.config import write_json
from kilter.experiment import SPLIT_IDS

RUNS = ROOT / "runs" / "genclimb_baseline"
OUTPUT = ROOT / "results" / "genclimb_baseline"
VERSIONS = (GenClimbConfig("genclimb"), GenClimbConfig("genclimb_angle", angle=True))


def attach_genclimb(data):
    """Adds data["genclimb"](config) -> (vocabulary, {split: [(source, target)]}), built once per version."""
    arrays, board = data["arrays"], data["board"]
    angles = sorted(set(np.round(arrays["conditions"][:, 1] * 90).astype(int).tolist()))
    vocab = Vocabulary(board, angles)
    cache = {}

    def examples(config):
        if config.angle not in cache:
            out = {}
            for split, split_id in (("train", 0), *SPLIT_IDS.items()):
                rows = np.flatnonzero(arrays["splits"] == split_id)
                out[split] = [example(arrays, vocab, i, config.angle) for i in rows]
            cache[config.angle] = out
        return vocab, cache[config.angle]

    data["genclimb"] = examples
    return data


def example(arrays, vocab, row, use_angle):
    """(source, target) for one row: holds by placement id, which is GenClimb's database order."""
    tokens = arrays["tokens"][arrays["offsets"][row]:arrays["offsets"][row + 1]]
    pairs = sorted(divmod(int(t) - 4, 4) for t in tokens)
    grade, angle = arrays["conditions"][row, 0], round(float(arrays["conditions"][row, 1]) * 90)
    return vocab.source(grade, angle, use_angle), vocab.target(pairs)


def evaluate_run(run_dir, split, data, device):
    identity = {**evaluation_identity(json.loads((run_dir / "identity.json").read_text())["run_id"], split, data,
                                      extra_sources=[__file__, *TRAINER.sources])}
    path = run_dir / f"evaluation_{split}.json"
    if path.exists() and json.loads(path.read_text()).get("evaluation") == identity:
        return json.loads(path.read_text())
    started = time.time()
    model, vocab = TRAINER.load(run_dir, data, device)
    examples = data["genclimb"](model.config)[1][split]
    result = {"evaluation": identity, "split": split,
              "likelihood": {"scratch": nats_per_climb(model, examples, device, LegalTokens(vocab, data["max_holds"], device))},
              "minutes": round((time.time() - started) / 60, 2)}
    write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="NAME", help="Only train these versions on --seed; writes no results")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    args = parser.parse_args()
    device = setup("auto")
    data = attach_genclimb(load_data())
    if args.only:
        for config in (c for c in VERSIONS if c.name in args.only):
            train_run(TRAINER, config, args.seed, data, device, RUNS)
        return
    versions = {}
    for config in VERSIONS:
        runs = []
        for seed in SEEDS:
            run_dir, summary = train_run(TRAINER, config, seed, data, device, RUNS)
            evaluations = {split: evaluate_run(run_dir, split, data, device) for split in SPLITS}
            runs.append({"seed": seed, "run": str(run_dir.relative_to(ROOT)), "run_id": summary["run_id"],
                         "training": {k: v for k, v in summary.items() if k not in {"config", "seed", "run_id"}},
                         **evaluations})
            print(json.dumps({"version": config.name, "seed": seed,
                              **{split: e["likelihood"]["scratch"] for split, e in evaluations.items()}}), flush=True)
        versions[config.name] = {"config": TRAINER.config_dict(config), "runs": runs}
    write_json(OUTPUT / "summary.json", {
        "description": "GenClimb (github.com/dotmstfa/GenClimb) reimplemented and retrained on null_rule_16's rows and split",
        "data_fingerprint": data["fingerprint"], "seeds": list(SEEDS), "selection": "epoch with the lowest validation nats per climb",
        "test_note": "The historical split's test set was open while the transformer was developed; "
                     "these are development numbers, as elsewhere on that split.",
        "versions": versions})


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    main()

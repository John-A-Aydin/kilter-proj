"""Shared code for the generation baselines: data, protocol, identities, and evaluation.

experiments/lstm_generator.py and experiments/xgboost_generator.py each generate climbs with a model
other than the transformer. Everything except the model is the transformer's, so a difference in
the numbers is a difference between models:

- **Rows and split**: the data config of the transformer ``null_rule_16`` (its runs in
  results/model_selection/historical_uuid/runs.json), checked against its data fingerprint.
- **Task**: the climb as ``BOS <given> SEP <rest> EOS`` in canonical order, with the given set drawn
  from the transformer's mixture by its own ``kilter.data.Collator``, and the grade replaced by null
  on half the rows (``p_null_grade``). Conditions are V grade and angle.
- **Scoring**: each baseline is a callable ``model(tokens, conditions, output_mask) -> logits`` over
  the transformer's vocabulary, so kilter's own code scores it unchanged. Likelihood is
  ``kilter.experiment.evaluate_grades``: nats per climb in the three given-hold modes, with the
  decoding rules (``nll_rules``) and without, with real and null grades.

Protocol, as for the grading baselines (experiments/graders.py): every configuration in a script's
``SWEEP`` is trained on seed 42 and scored on validation. The one with the lowest validation
``selection_nll_rules`` (mean nats per climb over the three modes with the decoding rules, the
criterion ``null_rule_16`` was chosen by) is trained on seeds 42, 43 and 44, and only then is test
scored, once per seed. Outputs go to results/<script>/: sweep.csv and summary.json.
experiments/generation_baselines.py scores ``null_rule_16`` the same way and compares all three.

The historical split's test set was already open while the transformer was developed (see
experiments/README.md), so these test numbers are development evidence, as elsewhere on it.
"""
import csv
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kilter.config import Config, write_json  # noqa: E402
from kilter.data import Board, load_arrays, prepare  # noqa: E402
from kilter.experiment import SPLIT_IDS, evaluate_grades  # noqa: E402
from kilter.identity import canonical, checkpoint_sha256, digest, file_sha256  # noqa: E402
from kilter.sampling import LegalTokens  # noqa: E402

REFERENCE = "null_rule_16"
REFERENCE_RUNS = ROOT / "results" / "model_selection" / "historical_uuid" / "runs.json"
SEARCH_SEED = 42
SEEDS = (42, 43, 44)
SPLITS = ("validation", "test")
# Bump when an evaluation's meaning changes; evaluations record it with the code they ran.
# Version 2 scores likelihood only (version 1 also sampled climbs and checked their structure).
EVALUATOR_VERSION = 2
# The kilter files an evaluation runs, hashed into its identity.
EVALUATOR_FILES = ("data.py", "experiment.py", "sampling.py", "model.py")
LIKELIHOOD_MODES = ("scratch", "starts", "starts_feet")


# ---------------------------------------------------------------- data

def reference_runs():
    """``null_rule_16``'s run folder for each seed, as model selection recorded them."""
    records = json.loads(REFERENCE_RUNS.read_text())
    return {seed: ROOT / records[f"{REFERENCE}_s{seed}"]["run"] for seed in SEEDS}


def reference_config():
    """``null_rule_16``'s resolved config (seed 42), its data paths resolved against the repository.

    The data fingerprint hashes file contents, not paths, so resolving them changes nothing.
    """
    config = Config.from_dict(json.loads((reference_runs()[SEARCH_SEED] / "config.json").read_text()))
    for key in ("source", "vocabulary", "cache_dir"):
        path = getattr(config.data, key)
        if path and not Path(path).is_absolute():
            setattr(config.data, key, str(ROOT / path))
    return config


def load_data():
    """The transformer's encoded rows and board, checked to be the ones ``null_rule_16`` trained on."""
    config = reference_config()
    cache_dir, metadata = prepare(config.data)
    trained = json.loads((reference_runs()[SEARCH_SEED] / "dataset.json").read_text())["fingerprint"]
    if metadata["fingerprint"] != trained:
        raise ValueError(f"The encoded data differ from what {REFERENCE} trained on "
                         f"({metadata['fingerprint'][:12]} against {trained[:12]})")
    arrays = load_arrays(cache_dir)
    return {"arrays": arrays, "metadata": metadata, "board": Board.from_json(metadata["board"]),
            "fingerprint": metadata["fingerprint"], "config": config,
            "max_holds": config.data.max_holds, "p_null_grade": config.train.p_null_grade}


# ---------------------------------------------------------------- evaluation

def evaluation_settings():
    return {"likelihood_modes": list(LIKELIHOOD_MODES), "rules": True, "null_grade": True}


def evaluation_identity(model_id, split, data, extra_sources=()):
    """What an evaluation depends on: the model, this evaluator and the kilter code it runs, split, data, settings."""
    sources = {f"kilter/{name}": file_sha256(ROOT / "kilter" / name) for name in EVALUATOR_FILES}
    sources["experiments/generators.py"] = file_sha256(__file__)
    sources |= {str(Path(p).relative_to(ROOT)): file_sha256(p) for p in extra_sources}
    identity = canonical({"kind": "generation", "evaluator_version": EVALUATOR_VERSION, "model": model_id,
                          "split": split, "data_fingerprint": data["fingerprint"], "sources": sources,
                          "settings": evaluation_settings()})
    return {"evaluation_id": digest(identity)[:16], **identity}


def evaluate(model, data, split, device, path, identity):
    """Likelihood of ``model`` on ``split``, saved to ``path``; reused when ``path`` records ``identity``."""
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("evaluation") == identity:
            return saved
    started = time.time()
    arrays, board = data["arrays"], data["board"]
    split_id = SPLIT_IDS[split]
    if isinstance(model, torch.nn.Module):
        model.to(device)
    legal = LegalTokens(board, data["max_holds"], device)
    result = {"evaluation": identity, "split": split,
              "likelihood": evaluate_grades(model, arrays, split_id, device, data["p_null_grade"], legal=legal)}
    result["minutes"] = {"likelihood": round((time.time() - started) / 60, 2)}
    write_json(path, result)
    return result


def selection_score(evaluation):
    """Validation selection_nll_rules with real grades: what the configuration is chosen by."""
    return evaluation["likelihood"]["selection_nll_rules"]


# ---------------------------------------------------------------- runs

def run_identity(kind, config, seed, data, device, sources, versions):
    """A training run's identity: its configuration, seed, data, device type, code and library versions.

    ``sources`` are the files that decide what training produces: the baseline's model module
    (experiments/lstm_model.py or xgboost_model.py), not its script, so adding configurations to a
    script's sweep never invalidates a finished run. Data selection here is covered by the data
    fingerprint, and ``null_rule_16``'s training recipe is part of ``config`` wherever a baseline uses it.
    """
    identity = canonical({"kind": kind, "config": config, "seed": seed, "data_fingerprint": data["fingerprint"],
                          "device_type": device.type,
                          "sources": {str(Path(p).relative_to(ROOT)): file_sha256(p) for p in sources},
                          "versions": versions})
    return {"run_id": digest(identity)[:16], **identity}


def train_run(method, config, seed, data, device, runs):
    """Train ``config`` on ``seed`` with ``method`` (a script's TRAINER), or reuse a finished run of the same identity.

    Returns the run folder and its summary.json.
    """
    identity = method.identity(config, seed, data, device)
    run_dir = runs / f"{config.name}_s{seed}_{identity['run_id']}"
    if (run_dir / "summary.json").exists():
        print(f"Reusing {run_dir.relative_to(ROOT)}", flush=True)
        return run_dir, json.loads((run_dir / "summary.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "identity.json", identity)
    started = time.time()
    with (run_dir / "metrics.jsonl").open("w") as metrics:
        def log(entry):
            metrics.write(json.dumps(entry) + "\n")
            metrics.flush()
            print(json.dumps({"run": config.name, "seed": seed, **entry}), flush=True)

        summary = method.train(config, seed, data, device, run_dir, log)
    summary = {"config": method.config_dict(config), "seed": seed, "run_id": identity["run_id"], **summary,
               "training_minutes": round((time.time() - started) / 60, 2)}
    write_json(run_dir / "summary.json", summary)
    return run_dir, summary


def evaluate_run(method, run_dir, split, data, device):
    identity = evaluation_identity(json.loads((run_dir / "identity.json").read_text())["run_id"], split, data,
                                   extra_sources=method.sources)
    path = run_dir / f"evaluation_{split}.json"
    if path.exists() and json.loads(path.read_text()).get("evaluation") == identity:
        return json.loads(path.read_text())
    model = method.load(run_dir, data, device)
    return evaluate(model, data, split, device, path, identity)


def likelihood_row(likelihood):
    """Flat validation numbers for sweep.csv: nats per climb per mode, with and without rules."""
    row = {"selection_nll_rules": likelihood["selection_nll_rules"], "selection_nll": likelihood["selection_nll"]}
    for mode in LIKELIHOOD_MODES:
        row[f"{mode}_rules"] = likelihood[mode]["nll_rules"]
        row[mode] = likelihood[mode]["nll_per_climb"]
    if "null_grade" in likelihood:
        row["null_grade_selection_nll_rules"] = likelihood["null_grade"]["selection_nll_rules"]
    return row


def sweep(method, configs, data, device, runs, output):
    """Every configuration on the search seed, scored on validation; returns the chosen one and the table."""
    rows = []
    for config in configs:
        run_dir, summary = train_run(method, config, SEARCH_SEED, data, device, runs)
        evaluation = evaluate_run(method, run_dir, "validation", data, device)
        rows.append({**method.config_dict(config), "parameters": summary.get("parameters"),
                     "best_epoch": summary.get("best_epoch"), **likelihood_row(evaluation["likelihood"]),
                     "training_minutes": summary["training_minutes"]})
        print(json.dumps({"sweep": config.name, "selection_nll_rules": rows[-1]["selection_nll_rules"]}), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "sweep.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    chosen = min(configs, key=lambda c: next(r for r in rows if r["name"] == c.name)["selection_nll_rules"])
    print(f"Chosen on validation selection_nll_rules: {chosen.name}", flush=True)
    return chosen, rows


def final(method, chosen, sweep_rows, data, device, runs, output, description):
    """The chosen configuration on every seed, each scored on validation and then test."""
    records = []
    for seed in SEEDS:
        run_dir, summary = train_run(method, chosen, seed, data, device, runs)
        evaluations = {split: evaluate_run(method, run_dir, split, data, device) for split in SPLITS}
        records.append({"seed": seed, "run": str(run_dir.relative_to(ROOT)), "run_id": summary["run_id"],
                        "training": {k: v for k, v in summary.items() if k not in {"config", "seed", "run_id"}},
                        **evaluations})
    write_json(output / "summary.json", {
        "description": description, "reference": REFERENCE, "data_fingerprint": data["fingerprint"],
        "selection": "lowest validation selection_nll_rules on seed 42 among the configurations in sweep.csv",
        "chosen": method.config_dict(chosen), "seeds": list(SEEDS), "runs": records,
        "test_note": "The historical split's test set was open while the transformer was developed; "
                     "these are development numbers, as elsewhere on that split.",
        "sweep": sweep_rows,
    })
    print(json.dumps({f"seed_{r['seed']}": likelihood_row(r["validation"]["likelihood"]) for r in records}, indent=1))


def setup(device):
    import os
    from kilter.config import resolve_device
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    return torch.device(resolve_device(device))


__all__ = ["REFERENCE", "SEEDS", "SEARCH_SEED", "load_data", "reference_runs", "reference_config",
           "evaluate", "evaluation_identity", "run_identity", "train_run", "sweep", "final", "setup", "checkpoint_sha256"]

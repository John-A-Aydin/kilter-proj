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
  decoding rules (``nll_rules``) and without, with real and null grades. Samples come from
  ``kilter.sampling.generate``, whose decoding rules are ``allowed_tokens``, at the grade and angle
  cells and prompts of ``kilter.quality``, and are checked by ``kilter.quality.summarize``.
  ``sample_report`` repeats ``quality_report``'s sampling loop step for step, so run on a
  ``null_rule_16`` checkpoint it reproduces that run's quality_validation.json exactly
  (experiments/generation_baselines.py checks this).

Protocol, as for the grading baselines (experiments/graders.py): every configuration in a script's
``SWEEP`` is trained on seed 42 and scored on validation. The one with the lowest validation
``selection_nll_rules`` (mean nats per climb over the three modes with the decoding rules, the
criterion ``null_rule_16`` was chosen by) is trained on seeds 42, 43 and 44, and only then is test
scored, once per seed. Outputs go to results/<script>/: sweep.csv and summary.json.
experiments/generation_baselines.py scores ``null_rule_16`` the same way and compares all three.

The historical split's test set was already open while the transformer was developed (see
experiments/README.md), so these test numbers are development evidence, as elsewhere on it.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kilter.config import Config, write_json  # noqa: E402
from kilter.data import Board, given_mask, load_arrays, prepare  # noqa: E402
from kilter.experiment import SPLIT_IDS, evaluate_grades  # noqa: E402
from kilter.identity import canonical, checkpoint_sha256, digest, file_sha256  # noqa: E402
from kilter.quality import (ANGLES, GRADES, PROMPT_MODE, PROMPT_SEED, TEMPERATURE, TOP_K,  # noqa: E402
                            reference_sets, summarize)
from kilter.sampling import LegalTokens, generate  # noqa: E402

REFERENCE = "null_rule_16"
REFERENCE_RUNS = ROOT / "results" / "model_selection" / "historical_uuid" / "runs.json"
SEARCH_SEED = 42
SEEDS = (42, 43, 44)
SPLITS = ("validation", "test")
# compare_models.py samples 50 climbs per grade and angle cell; so does every method here.
SAMPLES_PER_CELL = 50
# Bump when an evaluation's meaning changes; evaluations record it with the code they ran.
EVALUATOR_VERSION = 1
# The kilter files an evaluation runs, hashed into its identity.
EVALUATOR_FILES = ("data.py", "experiment.py", "quality.py", "sampling.py", "model.py")
LIKELIHOOD_MODES = ("scratch", "starts", "starts_feet")
SAMPLE_METHODS = ("real", "scratch", "scratch_unconstrained", "scratch_null_grade", "given_starts_feet")
SAMPLE_CHECKS = ("schema_valid", "constraint_satisfied", "starts_below_finishes", "explicit_feet_present",
                 "no_repeated_hold", "starts_1_2", "finishes_1_2", "ended_with_eos", "legacy_valid_v1",
                 "novel_vs_train", "novel_hand_set_vs_train", "distinct", "holds_drop_V2_to_V11")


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

@torch.no_grad()
def sample_report(model, board, arrays, split, samples=SAMPLES_PER_CELL, seed=PROMPT_SEED, max_holds=40):
    """Climbs sampled with kilter.sampling.generate at kilter.quality's cells and prompts, checked by its summarize.

    This is ``kilter.quality.quality_report``'s sampling loop without the old baseline, in the same
    order and with the same random draws, so a ``null_rule_16`` checkpoint gives exactly the samples
    of its quality report. The methods, named as there without the ``v2_`` prefix:

    - ``real``: the held-out climbs themselves, the reference for every statistic;
    - ``scratch``: from nothing, with the decoding rules; ``scratch_unconstrained`` without them;
    - ``scratch_null_grade``: from nothing with a null grade, with the rules;
    - ``given_starts_feet``: each held-out climb's starts plus every other foot, completed with the rules.
    """
    threads = torch.get_num_threads()
    # quality_report samples on 2 CPU threads; matching it keeps the floating point identical.
    torch.set_num_threads(2)
    try:
        split_id = SPLIT_IDS[split]
        y_of = {h: float(board.y[i]) for i, h in enumerate(board.holds)}
        references = reference_sets(arrays)
        offsets = arrays["offsets"]
        held = np.flatnonzero(arrays["splits"] == split_id)
        rows = [(arrays["tokens"][offsets[i]:offsets[i + 1]], arrays["conditions"][i]) for i in held]
        rng = np.random.default_rng(seed)
        generator = torch.Generator().manual_seed(seed)
        methods, prompts = defaultdict(list), {}

        def add(method, grade, angle, tokens, given=(), ended=True):
            methods[method].append({"grade": grade, "angle": angle, "tokens": [int(t) for t in tokens],
                                    "given": list(given), "ended": bool(ended)})

        def add_sample(method, grade, angle, result, given=()):
            add(method, grade, angle, board.encode(result["holds"]), given, result["ended_with_eos"])

        def sample(grade, angle, given=(), constrained=True):
            return generate(model, board, grade, angle, given, temperature=TEMPERATURE, top_k=TOP_K,
                            generator=generator, constrained=constrained, max_holds=max_holds)

        for grade in GRADES:
            for angle in ANGLES:
                cell = [i for i, (_, c) in enumerate(rows) if c[0] == grade and round(c[1] * 90) == angle]
                if not cell:
                    continue
                chosen = rng.choice(cell, size=min(samples, len(cell)), replace=False)
                prompts[f"V{grade}@{angle}"] = [str(arrays["row_ids"][held[i]]) for i in chosen]
                for index in chosen:
                    tokens = rows[index][0]
                    add("real", grade, angle, tokens)
                    mask = given_mask(tokens, PROMPT_MODE)
                    given = [(board.holds[board.split(t)[0]], board.split(t)[1]) for t in tokens[mask]]
                    add_sample("given_starts_feet", grade, angle, sample(grade, angle, given), given)
                for _ in range(len(chosen)):
                    add_sample("scratch", grade, angle, sample(grade, angle))
                    add_sample("scratch_unconstrained", grade, angle, sample(grade, angle, constrained=False))
                    add_sample("scratch_null_grade", grade, angle, sample(None, angle))
        return {"prompts": {"cells": prompts,
                            "sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()},
                "samples": {name: summarize(climbs, references, board, y_of, max_holds)
                            for name, climbs in methods.items()},
                "climbs": {name: climbs for name, climbs in methods.items() if name != "real"}}
    finally:
        torch.set_num_threads(threads)


def evaluation_settings(samples=SAMPLES_PER_CELL):
    return {"likelihood_modes": list(LIKELIHOOD_MODES), "rules": True, "null_grade": True,
            "samples_per_cell": samples, "prompt_seed": PROMPT_SEED, "prompt_mode": PROMPT_MODE,
            "grades": list(GRADES), "angles": list(ANGLES), "temperature": TEMPERATURE, "top_k": TOP_K}


def evaluation_identity(model_id, split, data, samples=SAMPLES_PER_CELL, extra_sources=()):
    """What an evaluation depends on: the model, this evaluator and the kilter code it runs, split, data, settings."""
    sources = {f"kilter/{name}": file_sha256(ROOT / "kilter" / name) for name in EVALUATOR_FILES}
    sources["experiments/generators.py"] = file_sha256(__file__)
    sources |= {str(Path(p).relative_to(ROOT)): file_sha256(p) for p in extra_sources}
    identity = canonical({"kind": "generation", "evaluator_version": EVALUATOR_VERSION, "model": model_id,
                          "split": split, "data_fingerprint": data["fingerprint"], "sources": sources,
                          "settings": evaluation_settings(samples)})
    return {"evaluation_id": digest(identity)[:16], **identity}


def evaluate(model, data, split, device, path, identity, samples=SAMPLES_PER_CELL, likelihood_only=False):
    """Likelihood and samples of ``model`` on ``split``, saved to ``path``; reused when ``path`` records ``identity``.

    Likelihood runs on ``device``; sampling runs on the CPU, as kilter's quality report does.
    ``likelihood_only`` (for sweeps) leaves the samples out and is recorded in the identity.
    """
    identity = {**identity, "likelihood_only": likelihood_only}
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("evaluation") == identity:
            return saved
    started = time.time()
    arrays, board = data["arrays"], data["board"]
    split_id = SPLIT_IDS[split]
    is_module = isinstance(model, torch.nn.Module)
    if is_module:
        model.to(device)
    legal = LegalTokens(board, data["max_holds"], device)
    result = {"evaluation": identity, "split": split,
              "likelihood": evaluate_grades(model, arrays, split_id, device, data["p_null_grade"], legal=legal)}
    minutes = {"likelihood": round((time.time() - started) / 60, 2)}
    if not likelihood_only:
        started = time.time()
        if is_module:
            model.to("cpu")
        result |= sample_report(model, board, arrays, split, samples, max_holds=data["max_holds"])
        if is_module:
            model.to(device)
        minutes["samples"] = round((time.time() - started) / 60, 2)
    result["minutes"] = minutes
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


def evaluate_run(method, run_dir, split, data, device, likelihood_only=False):
    identity = evaluation_identity(json.loads((run_dir / "identity.json").read_text())["run_id"], split, data,
                                   extra_sources=method.sources)
    suffix = "_likelihood" if likelihood_only else ""
    path = run_dir / f"evaluation_{split}{suffix}.json"
    if path.exists() and json.loads(path.read_text()).get("evaluation") == {**identity, "likelihood_only": likelihood_only}:
        return json.loads(path.read_text())
    model = method.load(run_dir, data, device)
    return evaluate(model, data, split, device, path, identity, likelihood_only=likelihood_only)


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
        evaluation = evaluate_run(method, run_dir, "validation", data, device, likelihood_only=True)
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


def without_climbs(evaluation):
    return {k: v for k, v in evaluation.items() if k != "climbs"}


def final(method, chosen, sweep_rows, data, device, runs, output, description):
    """The chosen configuration on every seed, each scored on validation and then test."""
    records = []
    for seed in SEEDS:
        run_dir, summary = train_run(method, chosen, seed, data, device, runs)
        evaluations = {split: evaluate_run(method, run_dir, split, data, device) for split in SPLITS}
        records.append({"seed": seed, "run": str(run_dir.relative_to(ROOT)), "run_id": summary["run_id"],
                        "training": {k: v for k, v in summary.items() if k not in {"config", "seed", "run_id"}},
                        **{split: without_climbs(e) for split, e in evaluations.items()}})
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


__all__ = ["REFERENCE", "SEEDS", "SEARCH_SEED", "load_data", "reference_runs", "reference_config", "sample_report",
           "evaluate", "evaluation_identity", "run_identity", "train_run", "sweep", "final", "setup", "checkpoint_sha256"]

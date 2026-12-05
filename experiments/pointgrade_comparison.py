"""The multi-board model against PointGrade, on PointGrade's own MoonBoard 2016 problems and split.

PointGrade (Stotz et al., arXiv 2609.17770) grades MoonBoard 2016 problems into ten classes, V4 to V13, and
reports test accuracy 54.18%, accuracy within one grade 88.01% and F1 0.2750 on the 20,157 / 2,442 / 2,497
split of Duh and Chang's MoonBoardRNN (data/pointgrade_moonboard.py). This script grades exactly those
problems, with the setters' grades they used, and compares three ways of getting there, all with the same
architecture (``body23_c32`` on the multi-board vocabulary, experiments/multiboard_model.py) and the same
fine-tuning (experiments/moonboard_grading.py's read and recipe, 30 epochs, the checkpoint at the lowest
evaluation MSE, the reading of the grade distribution chosen on evaluation accuracy):

- ``except_mb2016``: pretrained as a generator on every board except MoonBoard 2016 (Kilter, Tension 1 and
  2, MoonBoard 2024 and Masters 2017 and 2019), then fine-tuned on PointGrade's training problems. The
  MoonBoard 2016 holds' own embeddings are never trained before fine-tuning; what transfers is the shared
  position network, transformer and convolution.
- ``incl_mb2016``: pretrained on every board including MoonBoard 2016, with every MoonBoard 2016 climb whose
  holds and roles are one of PointGrade's evaluation or test problems left out (at any angle), so the
  generator, which is conditioned on grade, never sees a held-out problem's grade. Then fine-tuned the same.
- ``scratch``: the same model from a random start, trained on PointGrade's training problems only.

Pretraining is experiments/multiboard.py's 16-epoch recipe with every epoch trained, its checkpoint at the
lowest Kilter validation score. Seeds 42, 43 and 44 for everything; seed s fine-tunes pretraining run s.
Scores are PointGrade's (rounded and clipped to V4-V13; exact accuracy, within one grade, macro F1 over the
ten classes), plus MAE and RMSE.

Outputs in results/pointgrade_comparison/summary.json.

    .venv/bin/python experiments/pointgrade_comparison.py
    .venv/bin/python experiments/pointgrade_comparison.py --smoke --device cpu   # tiny, to check the pipeline
"""
import argparse
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from conv_finetune_grader import recipe as finetune_recipe  # noqa: E402
from conv_transformer import generation_data  # noqa: E402
from generators import setup, train_run  # noqa: E402
import math  # noqa: E402

from graders import (EMA, TEST, TRAIN, VALIDATION, autocast, batches, grade_loss, optimizer_for, predict,  # noqa: E402
                     row_weights, steps_per_epoch, train_grade)
from graders import scores as grade_scores  # noqa: E402
from kilter.config import write_json  # noqa: E402
from kilter.data import EXCLUDED  # noqa: E402
from moonboard_grading import CLASSES, MoonBoardGrader, decode, grade_probabilities, scores  # noqa: E402
from multiboard import CONV_CONFIG  # noqa: E402
from multiboard_model import LAYOUTS, TRAINER, build, combined_board, load_data  # noqa: E402

PROBLEMS = ROOT / "data" / "training" / "pointgrade" / "problems.jsonl.gz"
RUNS = ROOT / "runs" / "pointgrade_comparison"
OUTPUT = ROOT / "results" / "pointgrade_comparison"
MB2016 = ("moonboard", 2)
SEEDS = (42, 43, 44)
VARIANTS = ("except_mb2016", "incl_mb2016", "scratch")
POINTGRADE = {"source": "arXiv 2609.17770v1, Table 1, test split", "accuracy": 0.5418, "within_one": 0.8801, "f1": 0.2750}
SPLIT_IDS = {"train": TRAIN, "validation": VALIDATION, "test": TEST}


def pointgrade_problems(board, ids):
    """PointGrade's problems as token sequences of the combined vocabulary, with their splits and V grades."""
    rows = [json.loads(line) for line in gzip.open(PROBLEMS, "rt")]
    tokens = [np.asarray(board.encode([(ids[(MB2016, placement)], role) for placement, role in r["holds"]]), dtype=np.int64)
              for r in rows]
    return {"tokens": tokens, "split": np.array([SPLIT_IDS[r["split"]] for r in rows]),
            "grade": np.array([r["v_grade"] for r in rows], dtype=np.float32),
            "problem_id": np.array([r["problem_id"] for r in rows]),
            "sha256": hashlib.sha256(PROBLEMS.read_bytes()).hexdigest()}


def pretraining_data(data, variant, problems):
    """The multi-board rows with MoonBoard 2016 left out (except) or only PointGrade's held-out problems left out (incl)."""
    arrays = data["arrays"]
    splits = arrays["splits"].copy()
    layout = LAYOUTS.index(MB2016)
    on_mb2016 = np.flatnonzero(arrays["layouts"] == layout)
    if variant == "except_mb2016":
        splits[on_mb2016] = EXCLUDED
        left_out = len(on_mb2016)
    else:
        held_out = {frozenset(t.tolist()) for t, s in zip(problems["tokens"], problems["split"]) if s != TRAIN}
        offsets, flat = arrays["offsets"], arrays["tokens"]
        drop = [i for i in on_mb2016 if frozenset(flat[offsets[i]:offsets[i + 1]].tolist()) in held_out]
        splits[drop] = EXCLUDED
        left_out = len(drop)
    return {**data, "arrays": {**arrays, "splits": splits}}, left_out


def grading_data(problems, device, train_rows=None):
    """graders' data dict over PointGrade's problems: their split, a 40-degree angle, equal row weights."""
    lengths = np.array([len(t) for t in problems["tokens"]])
    tokens = np.zeros((len(lengths), lengths.max()), dtype=np.int64)
    for i, t in enumerate(problems["tokens"]):
        tokens[i, :len(t)] = t
    rows = {split: np.flatnonzero(problems["split"] == split) for split in (TRAIN, VALIDATION, TEST)}
    if train_rows is not None:
        rows[TRAIN] = rows[TRAIN][:train_rows]
    tensor = lambda values: torch.from_numpy(np.ascontiguousarray(values)).to(device)
    grade = problems["grade"]
    return {"tokens": tensor(tokens), "lengths": tensor(lengths), "angle": tensor(np.full(len(lengths), 40 / 90, dtype=np.float32)),
            "grade": tensor(grade), "ascents": tensor(np.ones(len(lengths), dtype=np.float32)),
            "rows": {split: tensor(index) for split, index in rows.items()}, "split_rows": rows,
            "row_ids": problems["problem_id"], "fingerprint": problems["sha256"],
            "statistics": {"mean": float(grade[rows[TRAIN]].mean()), "std": float(grade[rows[TRAIN]].std())}}


def cyclic_cosine(step, cycle, warmup, config):
    """Linear warmup over the first ``warmup`` steps, then cosine from 1 to ``min_lr_ratio`` over every ``cycle``
    steps, restarting at 1 (SGDR with a fixed cycle length)."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = ((step - warmup) % cycle) / cycle
    return config.min_lr_ratio + (1 - config.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def train_until_plateau(model, data, config, seed, device, log, groups, run_dir, patience, cycle_epochs, max_epochs):
    """train_grade's loop, but with a cyclic cosine schedule and no fixed budget: stop once the lowest validation
    MSE is ``patience`` epochs in the past (or at ``max_epochs``). Keeps the EMA weights at the lowest MSE."""
    statistics, train_rows = data["statistics"], data["rows"][TRAIN]
    truth = data["grade"][data["rows"][VALIDATION]].cpu().numpy().astype(np.float64)
    per_epoch = steps_per_epoch(len(train_rows), config.batch_size)
    cycle = per_epoch * cycle_epochs
    warmup = round(cycle * config.warmup_fraction)
    optimizer = optimizer_for(groups, config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: cyclic_cosine(s, cycle, warmup, config))
    parameters = [p for g in groups for p in g["params"]]
    ema = EMA(model, config.ema_decay)
    order = torch.Generator().manual_seed(seed)
    best, epoch = {"mse": math.inf, "epoch": 0}, 0
    while epoch - best["epoch"] < patience and epoch < max_epochs:
        epoch += 1
        model.train()
        started, losses = time.time(), []
        for tokens, index in batches(data, train_rows, config.batch_size, order):
            with autocast(device):
                output = model(tokens, data["angle"][index])
            loss = grade_loss(output, data["grade"][index], row_weights(data, index, config), config, statistics)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            losses.append(loss.detach())
        validation = grade_scores(predict(ema.model, data, VALIDATION, statistics, device), truth)
        log({"phase": "grade", "epoch": epoch, "train_loss": float(torch.stack(losses).mean()),
             **{f"validation_{k}": v for k, v in validation.items()},
             "lr": [round(v, 8) for v in scheduler.get_last_lr()], "seconds": round(time.time() - started, 1)})
        if validation["mse"] < best["mse"]:
            best = {**validation, "epoch": epoch}
            torch.save({"model": ema.model.state_dict(), "config": asdict(config), "seed": seed,
                        "statistics": statistics}, run_dir / "best.pt")
    return {**best, "epochs_trained": epoch, "hit_max_epochs": epoch >= max_epochs and epoch - best["epoch"] < patience}


def fine_tune(generator, grading, config, seed, device, run_dir, plateau=None):
    """moonboard_grading.py's fine-tuning; returns the evaluation and test scores with the chosen reading."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MoonBoardGrader(config, generator).to(device)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log = lambda entry: print(json.dumps({"run": run_dir.name, **entry}), flush=True)
    if plateau:
        best = train_until_plateau(model, grading, config, seed, device, log, model.parameter_groups(config), run_dir,
                                   **plateau)
    else:
        best = train_grade(model, grading, config, seed, device, log, config.epochs, model.parameter_groups(config),
                           run_dir, {"run_id": run_dir.name})
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    truth = {split: grading["grade"][grading["rows"][split]].cpu().numpy().astype(np.float64) for split in (VALIDATION, TEST)}
    probabilities = {split: grade_probabilities(model, grading, split, device) for split in (VALIDATION, TEST)}
    rule = max(("expected", "most_likely"), key=lambda r: scores(decode(probabilities[VALIDATION], r), truth[VALIDATION])["accuracy"])
    return {"best_epoch": best["epoch"], **({"epochs_trained": best["epochs_trained"], "hit_max_epochs": best["hit_max_epochs"]}
                                            if plateau else {}), "minutes": round((time.time() - started) / 60, 2), "reading": rule,
            "validation": scores(decode(probabilities[VALIDATION], rule), truth[VALIDATION]),
            "test": scores(decode(probabilities[TEST], rule), truth[TEST])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--finetune-epochs", type=int, default=30,
                        help="fine-tuning epochs; other than 30, results go to summary_ft{N}.json and runs to finetune_ft{N}/")
    parser.add_argument("--plateau", action="store_true",
                        help="fine-tune with a cyclic cosine schedule until the best validation MSE is --patience epochs "
                             "old, instead of a fixed --finetune-epochs; results go to summary_plateau.json")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--cycle-epochs", type=int, default=10, help="cosine cycle length with --plateau")
    parser.add_argument("--max-epochs", type=int, default=500, help="safety cap with --plateau")
    parser.add_argument("--smoke", action="store_true", help="1 pretraining epoch on 2,000 rows, 1 fine-tuning epoch on 500")
    args = parser.parse_args()
    device = setup(args.device)
    kilter = generation_data()
    data = load_data(kilter)
    _, _, ids = combined_board(kilter["board"])
    problems = pointgrade_problems(data["board"], ids)
    config = replace(CONV_CONFIG, epochs=16)
    data = {**data, "config": replace(data["config"], train=replace(data["config"].train, patience=config.epochs))}
    ft_config = replace(finetune_recipe(), epochs=args.finetune_epochs)
    runs, output = RUNS, OUTPUT
    tag = "" if args.finetune_epochs == 30 else f"_ft{args.finetune_epochs}"
    plateau = None
    if args.plateau:
        tag = "_plateau"
        plateau = {"patience": args.patience, "cycle_epochs": args.cycle_epochs, "max_epochs": args.max_epochs}
    if args.smoke:
        arrays = data["arrays"]
        rng = np.random.default_rng(0)
        splits = arrays["splits"].copy()
        for split, keep in ((0, 2000), (1, 300)):
            rows = np.flatnonzero(splits == split)
            splits[np.setdiff1d(rows, rng.choice(rows, keep, replace=False))] = 254
        data = {**data, "arrays": {**arrays, "splits": splits}}
        config, ft_config = replace(config, epochs=1), replace(ft_config, epochs=1)
        if plateau:
            plateau = {**plateau, "patience": 1, "cycle_epochs": 1, "max_epochs": 3}
        runs, output = ROOT / "runs" / "pointgrade_comparison_smoke", None
    grading = grading_data(problems, device, train_rows=500 if args.smoke else None)
    results = {}
    for variant in args.variants:
        results[variant] = {"seeds": {}}
        variant_data, left_out = (pretraining_data(data, variant, problems) if variant != "scratch" else (data, 0))
        results[variant]["pretraining_rows_left_out"] = left_out
        for seed in args.seeds:
            if variant == "scratch":
                torch.manual_seed(seed)
                generator, source = build(config, data).to(device), None
            else:
                run_dir, _ = train_run(TRAINER, replace(config, name=f"multiboard_conv_pg_{variant}"), seed, variant_data,
                                       device, runs / "pretraining")
                generator, source = TRAINER.load(run_dir, variant_data, device).train(), str(run_dir.relative_to(ROOT))
            record = fine_tune(generator, grading, ft_config, seed, device, runs / f"finetune{tag}" / f"{variant}_s{seed}", plateau)
            results[variant]["seeds"][seed] = {"pretraining_run": source, **record}
            print(json.dumps({"variant": variant, "seed": seed, "test": record["test"]}), flush=True)
            del generator
            torch.cuda.empty_cache()
        for split in ("validation", "test"):
            values = [r[split] for r in results[variant]["seeds"].values()]
            results[variant][split] = {k: {"mean": float(np.mean([v[k] for v in values])),
                                          "std": float(np.std([v[k] for v in values], ddof=1)) if len(values) > 1 else 0.0}
                                      for k in values[0]}
    if output is None:
        print(json.dumps({"smoke": "ok", **{v: r["test"] for v, r in results.items()}}, default=str))
        return
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"summary{tag}.json", {
        "description": __doc__.split("\n\n")[0], "pointgrade": POINTGRADE, "seeds": args.seeds,
        "problems": {"file": str(PROBLEMS.relative_to(ROOT)), "sha256": problems["sha256"],
                     "train": int((problems["split"] == TRAIN).sum()), "validation": int((problems["split"] == VALIDATION).sum()),
                     "test": int((problems["split"] == TEST).sum())},
        "classes": [f"V{g}" for g in CLASSES], "pretraining_config": TRAINER.config_dict(config),
        "fine_tuning": {"recipe": ft_config.name, **({"schedule": "cyclic cosine", "stopping": "best validation MSE "
                                                       "patience epochs in the past", **plateau} if plateau
                                                      else {"epochs": ft_config.epochs})}, "variants": results})


if __name__ == "__main__":
    main()

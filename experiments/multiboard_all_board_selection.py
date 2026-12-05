"""The main multi-board model (body23_c32 on every board, 16 epochs) with its checkpoint chosen on every board's
validation climbs instead of Kilter's alone.

experiments/multiboard.py keeps the epoch with the lowest Kilter validation ``selection_nll_rules``. Here the
selection score is the same quantity averaged over the validation climbs of all eight layouts, each climb
counting once (so each board is weighted by its number of validation climbs; Kilter is about 46%). Everything
else is multiboard_model.train's loop unchanged: data, model, recipe, 16 epochs with no early stopping. Each
epoch logs every layout's validation score, the Kilter-only score and the weighted score, so both selections
can be read off the same run.

    .venv/bin/python experiments/multiboard_all_board_selection.py --seeds 42

Outputs results/multiboard_all_board_selection/summary.json and epochs.csv; runs go to
runs/multiboard_all_board_selection/.
"""
import argparse
from dataclasses import asdict, replace
import csv
import json
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from conv_transformer import generation_data
from conv_transformer_model import recipe
from generators import ROOT, run_identity, setup, train_run
from kilter.config import write_json
from kilter.data import PAD, ClimbDataset, Collator
from kilter.experiment import SPLIT_IDS, LengthBucketSampler
from kilter.model import NULL_GRADE, parameter_count, weighted_token_loss
import multiboard_model
from multiboard import CONV_CONFIG
from multiboard_model import LAYOUTS, MultiLegal, build, layout_key, layouts_of, load_data, score

RUNS = ROOT / "runs" / "multiboard_all_board_selection"
OUTPUT = ROOT / "results" / "multiboard_all_board_selection"
SELECTION = "every layout's validation selection_nll_rules, averaged over climbs"


def weighted(scores):
    rows = sum(s["rows"] for s in scores.values())
    return sum(s["rows"] * s["selection_nll_rules"] for s in scores.values()) / rows


def identity(config, seed, data, device):
    train = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("multiboard_all_board_selection",
                        {"model": asdict(config), "train": train, "selection": SELECTION,
                         "multiboard_data_sha256": data["multiboard"]["sha256"],
                         "layouts": [layout_key(*k) for k in LAYOUTS],
                         "coordinate_frequencies": data["config"].model.coordinate_frequencies},
                        seed, data, device, [__file__, multiboard_model.__file__], {"torch": torch.__version__})


def train(config, seed, data, device, run_dir, log):
    """multiboard_model.train, with the checkpoint at the lowest all-board weighted validation score."""
    t = recipe(config, seed, data)
    torch.set_num_threads(t.threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    arrays = data["arrays"]
    model = build(config, data).to(device)
    legal = MultiLegal(data["board"], data["hold_layouts"], data["max_holds"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t.learning_rate, betas=(t.beta1, t.beta2),
                                  weight_decay=t.weight_decay)
    generator = torch.Generator().manual_seed(seed)
    collator = Collator(probabilities=(t.p_scratch, t.p_starts, t.p_random), weighting=t.ascent_weighting, seed=seed)
    dataset = ClimbDataset(arrays, 0)
    loader = DataLoader(dataset, batch_sampler=LengthBucketSampler(dataset, t.batch_size, generator), collate_fn=collator)
    total_steps = len(loader) * t.epochs
    warmup_steps = round(total_steps * t.warmup_fraction)

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return t.min_lr_ratio + (1 - t.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    best, best_epoch, stale, epoch = math.inf, 0, 0, 0
    kilter_best, kilter_best_epoch = math.inf, 0
    for epoch in range(1, t.epochs + 1):
        started = time.time()
        model.train()
        losses = []
        for x, y, conditions, weights in loader:
            if t.p_null_grade:
                conditions[torch.rand(len(x)) < t.p_null_grade, 0] = NULL_GRADE
            x, y, conditions, weights = x.to(device), y.to(device), conditions.to(device), weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, conditions, output_mask=y != PAD)
            if t.rule_loss:
                logits = logits.masked_fill(~legal(x, layouts_of(conditions))[y != PAD], -torch.inf)
            loss, _ = weighted_token_loss(logits, y, weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        scores = score(model, data, SPLIT_IDS["validation"], device, legal, t.p_null_grade)
        score_ = weighted(scores)
        kilter = scores["kilter_1"]["selection_nll_rules"]
        log({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()),
             "validation_weighted_selection_nll_rules": score_, "validation_kilter_selection_nll_rules": kilter,
             "validation_by_layout": {k: s["selection_nll_rules"] for k, s in scores.items()},
             "learning_rate": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - started, 1)})
        if kilter < kilter_best:
            kilter_best, kilter_best_epoch = kilter, epoch
        if score_ < best:
            best, best_epoch, stale = score_, epoch, 0
            torch.save({"model": model.state_dict(), "config": asdict(config), "seed": seed}, run_dir / "best.pt")
        else:
            stale += 1
            if stale >= t.patience:
                break
    return {"parameters": parameter_count(model), "best_epoch": best_epoch, "epochs_completed": epoch,
            "best_weighted_validation_selection_nll_rules": best,
            "kilter_only_selection_would_pick_epoch": kilter_best_epoch,
            "kilter_only_best_validation_selection_nll_rules": kilter_best}


class TRAINER(multiboard_model.TRAINER):
    identity = staticmethod(identity)
    train = staticmethod(train)
    sources = (__file__, multiboard_model.__file__)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--smoke", action="store_true", help="One epoch on 3,000 training rows; writes nothing to results/")
    args = parser.parse_args()
    device = setup(args.device)
    data = load_data(generation_data())
    config = replace(CONV_CONFIG, name="multiboard_conv_allval")
    # As multiboard.py --no-early-stopping: train every epoch.
    data = {**data, "config": replace(data["config"], train=replace(data["config"].train, patience=config.epochs))}
    runs = RUNS
    if args.smoke:
        keep = np.flatnonzero(data["arrays"]["splits"] == 0)
        rng = np.random.default_rng(0)
        splits = data["arrays"]["splits"].copy()
        splits[np.setdiff1d(keep, rng.choice(keep, 3000, replace=False))] = 254
        data = {**data, "arrays": {**data["arrays"], "splits": splits}}
        config, runs = replace(config, name=f"{config.name}_smoke", epochs=1), ROOT / "runs" / "multiboard_all_board_selection_smoke"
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
            record[split]["weighted_selection_nll_rules"] = weighted(scores)
        records.append(record)
        print(json.dumps({"seed": seed, "best_epoch": training["best_epoch"],
                          "kilter_only_would_pick": training["kilter_only_selection_would_pick_epoch"],
                          "test_kilter": record["test"]["kilter_1"]["selection_nll_rules"],
                          "test_weighted": record["test"]["weighted_selection_nll_rules"]}), flush=True)
    if args.smoke:
        print(json.dumps({"smoke": "ok"}))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", {"description": __doc__.split("\n\n")[0], "selection": SELECTION,
                                         "config": TRAINER.config_dict(config), "runs": records})
    with (OUTPUT / "epochs.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["seed", "epoch", "train_loss", "validation_weighted", "validation_kilter",
                         *[layout_key(*k) for k in LAYOUTS]])
        for record in records:
            log = ROOT / record["run"] / "metrics.jsonl"
            if log.exists():
                for line in log.read_text().splitlines():
                    e = json.loads(line)
                    if "epoch" in e:
                        writer.writerow([record["seed"], e["epoch"], e["train_loss"], e["validation_weighted_selection_nll_rules"],
                                         e["validation_kilter_selection_nll_rules"],
                                         *[e["validation_by_layout"].get(layout_key(*k), "") for k in LAYOUTS]])


if __name__ == "__main__":
    main()

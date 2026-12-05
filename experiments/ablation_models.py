"""The two ablations in experiments/ablations.py that change more than the training recipe.

- **No hold geometry.** ``NoGeometryBoard`` wraps the combined board so ``features()`` returns zeros of the
  same shape. A hold's embedding in the transformer is then its learned identity (plus the geometry
  network's constant output), with nothing about where it is. Everything else reads the real board, so
  the body convolution still places each hold on its layout's grid. Training and loading are
  experiments/multiboard_model.py's, unchanged.
- **Each board alone.** ``alone`` keeps one layout's rows and excludes every other layout's.
  ``train_alone`` is multiboard_model.train with one change: the checkpoint is chosen on that layout's own
  validation rows, not Kilter's, since a model trained without Kilter has no Kilter rows to be chosen on.
  The vocabulary still holds every board's holds; the rules keep each climb on its own layout, so the
  other boards' tokens are never trained or scored.

Run identities hash this file and multiboard_model.py, so editing ablations.py (the script) never
invalidates a finished run.
"""
from dataclasses import asdict
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from generators import run_identity
import multiboard_model
from kilter.data import EXCLUDED, PAD, ClimbDataset, Collator
from kilter.experiment import LengthBucketSampler, evaluate_grades
from kilter.model import NULL_GRADE, parameter_count, weighted_token_loss
from multiboard_model import LAYOUTS, TRAINER as MULTIBOARD, MultiLegal, build, layout_key, layouts_of, recipe


class NoGeometryBoard:
    """The combined board with every hold feature zero; every other attribute is the real board's."""

    def __init__(self, board):
        self._board = board

    def __getattr__(self, name):
        return getattr(self._board, name)

    def features(self, frequencies):
        return np.zeros_like(self._board.features(frequencies))


def without_geometry(data):
    return {**data, "board": NoGeometryBoard(data["board"])}


def alone(data, layout):
    """``data`` with only ``layout``'s rows (index into LAYOUTS) in any split."""
    arrays = data["arrays"]
    splits = arrays["splits"].copy()
    splits[arrays["layouts"] != layout] = EXCLUDED
    return {**data, "arrays": {**arrays, "splits": splits}, "alone_layout": layout}


def identity(kind, config, seed, data, device, extra):
    """multiboard_model.identity's settings plus ``extra``, hashing this file as well."""
    train = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity(kind, {"model": asdict(config), "train": train, "multiboard_data_sha256": data["multiboard"]["sha256"],
                               "layouts": [layout_key(*k) for k in LAYOUTS],
                               "coordinate_frequencies": data["config"].model.coordinate_frequencies, **extra},
                        seed, data, device, [multiboard_model.__file__, __file__], {"torch": torch.__version__})


def train_alone(config, seed, data, device, run_dir, log):
    """multiboard_model.train, choosing the checkpoint on ``data["alone_layout"]``'s validation rows."""
    layout = data["alone_layout"]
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
    selection = (arrays["layouts"] == layout) & (arrays["splits"] == 1)
    best, best_epoch, stale, epoch = math.inf, 0, 0, 0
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
        validation = evaluate_grades(model, {**arrays, "splits": np.where(selection, 1, 254).astype(np.uint8)}, 1, device,
                                     t.p_null_grade, legal=legal.fixed(layout))
        score = validation["selection_nll_rules"]
        log({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()), "validation_selection_nll_rules": score,
             "learning_rate": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - started, 1)})
        if score < best:
            best, best_epoch, stale = score, epoch, 0
            torch.save({"model": model.state_dict(), "config": asdict(config), "seed": seed}, run_dir / "best.pt")
        else:
            stale += 1
            if stale >= t.patience:
                break
    return {"parameters": parameter_count(model), "best_epoch": best_epoch, "epochs_completed": epoch,
            "best_validation_selection_nll_rules": best, "selection_layout": layout_key(*LAYOUTS[layout])}


class NO_GEOMETRY:
    """generators.train_run's trainer for the no-hold-geometry ablation; give it ``without_geometry(data)``."""
    sources = (multiboard_model.__file__, __file__)
    identity = staticmethod(lambda config, seed, data, device: identity(
        "multiboard_no_geometry", config, seed, data, device, {"hold_features": "zero"}))
    train = staticmethod(MULTIBOARD.train)
    load = staticmethod(MULTIBOARD.load)
    config_dict = staticmethod(MULTIBOARD.config_dict)


class ALONE:
    """generators.train_run's trainer for the each-board-alone ablation; give it ``alone(data, layout)``."""
    sources = (multiboard_model.__file__, __file__)
    identity = staticmethod(lambda config, seed, data, device: identity(
        "multiboard_alone", config, seed, data, device,
        {"alone_layout": layout_key(*LAYOUTS[data["alone_layout"]]), "selection": "own layout validation"}))
    train = staticmethod(train_alone)
    load = staticmethod(MULTIBOARD.load)
    config_dict = staticmethod(MULTIBOARD.config_dict)

"""The best transformer and convolution model with a no-match flag as a condition, for experiments/no_match.py.

The setter of a Kilter climb can mark it "no matching": no hold may be used by both hands at once.
About 23% of the training climbs are (data/export_no_match.py has the labels). This module gives the
model that flag as one more condition next to grade and angle: 1 for no matching, 0 when matching is
allowed. It goes through the same condition network as grade and angle, as the style tags do.

Everything else is experiments/conv_transformer_model.py's, imported unchanged: the model (with
``conv_channels = 0`` it is exactly ``ClimbTransformer``, ``null_rule_16``'s model), the recipe read
from ``null_rule_16``'s config, and the training loop, copied here only because it builds the model.
So against conv_transformer.py's runs on the same seeds, the flag is the only difference.

A run's identity hashes this file, conv_transformer_model.py and the label file.
"""
from dataclasses import asdict
import csv
import gzip
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import conv_transformer_model
from conv_transformer_model import BoardGrid, ConvClimbTransformer, ConvTransformerConfig, recipe
from generators import ROOT, run_identity
from kilter.data import PAD, ClimbDataset, Collator
from kilter.experiment import LengthBucketSampler, evaluate_grades
from kilter.identity import file_sha256
from kilter.model import NULL_GRADE, condition_width, parameter_count, weighted_token_loss
from kilter.sampling import LegalTokens

LABELS = ROOT / "data" / "training" / "climb_no_match.csv.gz"


def read_labels(path=LABELS):
    with gzip.open(path, "rt", newline="") as source:
        return {row["climb_uuid"]: int(row["no_match"]) for row in csv.DictReader(source)}


def with_no_match(data, labels=None):
    """``data`` with every row's no-match flag as a third condition column (grade, angle/90, no_match)."""
    labels = read_labels() if labels is None else labels
    arrays = data["arrays"]
    missing = [u for u in arrays["uuids"] if u not in labels]
    if missing:
        raise ValueError(f"{len(missing)} rows have no no-match label, such as {missing[0]}")
    flags = np.array([labels[u] for u in arrays["uuids"]], dtype=np.float32)
    conditions = np.concatenate([arrays["conditions"][:, :2], flags[:, None]], axis=1).astype(np.float32)
    return {**data, "arrays": {**arrays, "conditions": conditions}}


class NoMatchClimbTransformer(ConvClimbTransformer):
    """ConvClimbTransformer whose conditions are (grade, angle/90, no_match); the flag joins the condition network."""

    def __init__(self, config, hold_features, max_len, grid):
        super().__init__(config, hold_features, max_len, grid)
        d = config.d_model
        self.condition = nn.Sequential(nn.Linear(condition_width(config) + 1, d), nn.GELU(), nn.Linear(d, d))
        self.condition.apply(self._initialize)

    def forward(self, tokens, conditions, output_mask=None):
        if conditions.shape[1] != 3:
            raise ValueError("Conditions must be (grade, angle/90, no_match)")
        return super().forward(tokens, conditions, output_mask)


def build(config, data):
    board = data["board"]
    return NoMatchClimbTransformer(config, board.features(data["config"].model.coordinate_frequencies),
                                   data["max_holds"] + 2, BoardGrid(board))


def config_dict(config):
    return asdict(config)


def identity(config, seed, data, device):
    train = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("no_match", {"model": asdict(config), "train": train, "labels_sha256": file_sha256(LABELS),
                                     "coordinate_frequencies": data["config"].model.coordinate_frequencies},
                        seed, data, device, [__file__, conv_transformer_model.__file__], {"torch": torch.__version__})


def train(config, seed, data, device, run_dir, log):
    """conv_transformer_model.train's loop, unchanged, for this model."""
    t = recipe(config, seed, data)
    torch.set_num_threads(t.threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    arrays, board = data["arrays"], data["board"]
    model = build(config, data).to(device)
    legal = LegalTokens(board, data["max_holds"], device)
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
                logits = logits.masked_fill(~legal(x)[y != PAD], -torch.inf)
            loss, _ = weighted_token_loss(logits, y, weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        validation = evaluate_grades(model, arrays, 1, device, t.p_null_grade, legal=legal)
        score = validation["selection_nll_rules" if t.rule_loss else "selection_nll"]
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
            "best_validation_selection_nll_rules": best}


def load(run_dir, data, device):
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    model = build(ConvTransformerConfig(**state["config"]), data)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class TRAINER:
    """What experiments/generators.py needs from this module."""
    sources = (__file__, conv_transformer_model.__file__)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(config_dict)

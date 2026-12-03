"""Losses and training tricks that push the multi-board model to share what it learns across boards.

experiments/multiboard.py trains ``body23_c32`` on Kilter, Tension and MoonBoard climbs together: each
board's holds are their own tokens, the board layout is a condition, and the hold embeddings, geometry
network, transformer and convolution are shared. Nothing in the loss asks the boards to share more
than that. This module adds five ways to ask, each switched on by a ``SharingConfig`` field (0 is off,
and with every field 0 training is exactly multiboard_model.train's, draw for draw):

- ``layout_dropout``: the board condition is hidden (all zeros) on this share of training rows, as the
  grade is on half of them, so the model must also predict without knowing the board and leans on what
  the boards have in common. The decoding rules and the convolution still use each row's own board.
  Scoring always gives the board.
- ``identity_dropout``: each step, this share of holds lose their own learned embedding and are
  represented by the shared geometry network alone (plus the role), so position-based knowledge, which
  transfers between boards, has to carry them.
- ``adversary``: a linear classifier predicts each hold's board from its hold vector (embedding plus
  geometry), through a gradient-reversal layer at this weight: the classifier learns to tell boards
  apart, and the hold vectors learn to make that hard, so they describe what a hold is for rather than
  which wall it is on. The hold's position also says which board it is on, so this cannot reach 1/8.
- ``align``: holds of different boards within ``ALIGN_INCHES`` of each other, measured from each board's
  lowest and leftmost hold (the convolution's grid), are pulled toward the same direction: this weight
  times the mean of 1 - cosine similarity of their hold vectors, weighted by closeness.
- ``grade_aux``: a linear head reads the climb's mean hidden state and predicts its grade, standardized,
  on the training rows whose grade the model was not given; this weight times the squared error is
  added. One head serves every board, so difficulty is read the same way on each.

The auxiliary losses are added to the token loss (nats per token, about 3). Each run's log records them.
"""
from dataclasses import asdict, dataclass, replace
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from conv_transformer_model import ConvTransformerConfig, recipe
from generators import run_identity
from kilter.data import PAD, ClimbDataset, Collator
from kilter.experiment import LengthBucketSampler, evaluate_grades
from kilter.model import NULL_GRADE, parameter_count, weighted_token_loss
import multiboard_model
from multiboard_model import (INCHES, LAYOUTS, MultiBoardConvTransformer, MultiGrid, MultiLegal,
                              layout_key, layouts_of)

MODEL = ConvTransformerConfig("multiboard_conv")     # body23_c32, as experiments/multiboard.py --conv
ALIGN_INCHES = 4.0


@dataclass(frozen=True)
class SharingConfig:
    name: str
    layout_dropout: float = 0.0
    identity_dropout: float = 0.0
    adversary: float = 0.0
    align: float = 0.0
    grade_aux: float = 0.0
    epochs: int = 16


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


def alignment_pairs(board, hold_layouts):
    """Pairs of holds on different boards within ALIGN_INCHES on the boards' own grids, and their weights."""
    grid = MultiGrid(board, hold_layouts)
    # Offsets from each board's lowest and leftmost hold, in inches, as the convolution's grid measures them.
    position = np.stack([np.asarray(board.y), np.asarray(board.x)], axis=1) * INCHES
    for holds in grid.holds:
        position[holds] -= position[holds].min(0)
    left, right, weights = [], [], []
    for i in range(len(LAYOUTS)):
        a = grid.holds[i]
        for j in range(i + 1, len(LAYOUTS)):
            b = grid.holds[j]
            distance = np.linalg.norm(position[a][:, None] - position[b][None], axis=2)
            near = np.argwhere(distance <= ALIGN_INCHES)
            left.append(a[near[:, 0]])
            right.append(b[near[:, 1]])
            weights.append(1.0 - distance[near[:, 0], near[:, 1]] / (2 * ALIGN_INCHES))
    return np.concatenate(left), np.concatenate(right), np.concatenate(weights)


class SharingModel(MultiBoardConvTransformer):
    """MultiBoardConvTransformer with the parts the sharing losses need; identical when they are off."""

    def __init__(self, config, sharing, hold_features, max_len, grid, hold_layouts, pairs):
        super().__init__(config, hold_features, max_len, grid)
        self.sharing = sharing
        d = config.d_model
        self.register_buffer("hold_layouts", torch.as_tensor(hold_layouts), persistent=False)
        if sharing.adversary:
            self.board_classifier = nn.Linear(d, len(LAYOUTS))
        if sharing.align:
            for name, values in zip(("align_left", "align_right", "align_weight"), pairs):
                self.register_buffer(name, torch.as_tensor(values), persistent=False)
        if sharing.grade_aux:
            self.grade_head = nn.Linear(d, 1)
        self._hidden = None
        self.norm.register_forward_hook(lambda _, __, output: setattr(self, "_hidden", output))

    def hold_vectors(self, keep=None):
        identity = self.hold.weight if keep is None else self.hold.weight * keep.unsqueeze(1)
        return identity + self.geometry(self.hold_features)

    def token_table(self):
        keep = None
        if self.training and self.sharing.identity_dropout:
            keep = (torch.rand(len(self.hold_features), device=self.hold.weight.device)
                    >= self.sharing.identity_dropout).to(self.hold.weight.dtype)
        holds = self.hold_vectors(keep)
        hold_roles = (holds.unsqueeze(1) + self.role.weight.unsqueeze(0)).reshape(-1, holds.shape[1])
        return torch.cat([self.special.weight, hold_roles])

    def forward(self, tokens, conditions, output_mask=None, layouts=None):
        """``layouts`` overrides the board read from ``conditions`` (needed when the condition is hidden)."""
        x, table = self.hidden(tokens, conditions)
        selected = x[output_mask] if output_mask is not None else x
        logits = selected @ table.T + self.output_bias
        return logits + self.body(tokens, selected, layouts_of(conditions) if layouts is None else layouts, output_mask)

    def auxiliary(self, tokens, null_rows, grades, statistics):
        """The sharing losses for one batch, after forward: {name: weighted loss}."""
        losses = {}
        s = self.sharing
        if s.adversary or s.align:
            vectors = self.hold_vectors()
        if s.adversary:
            logits = self.board_classifier(ReverseGradient.apply(vectors, s.adversary))
            # The classifier's own loss is unweighted; the reversal scales what reaches the hold vectors.
            losses["adversary"] = F.cross_entropy(logits, self.hold_layouts)
        if s.align:
            cosine = F.cosine_similarity(vectors[self.align_left], vectors[self.align_right], dim=1)
            losses["align"] = s.align * ((1 - cosine) * self.align_weight).sum() / self.align_weight.sum()
        if s.grade_aux and null_rows.any():
            real = (tokens != PAD).unsqueeze(-1).to(self._hidden.dtype)
            pooled = (self._hidden * real).sum(1) / real.sum(1)
            predicted = self.grade_head(pooled[null_rows]).squeeze(1)
            target = (grades[null_rows] - statistics[0]) / statistics[1]
            losses["grade_aux"] = s.grade_aux * F.mse_loss(predicted, target)
        return losses


def build(sharing, data):
    features = data["board"].features(data["config"].model.coordinate_frequencies)
    pairs = alignment_pairs(data["board"], data["hold_layouts"]) if sharing.align else None
    return SharingModel(MODEL, sharing, features, data["max_holds"] + 2, MultiGrid(data["board"], data["hold_layouts"]),
                        data["hold_layouts"], pairs)


def config_dict(sharing):
    return {"model": asdict(MODEL), "sharing": asdict(sharing)}


def identity(sharing, seed, data, device):
    train = asdict(training_recipe(sharing, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("board_sharing", {"model": asdict(MODEL), "sharing": asdict(sharing), "train": train,
                                          "multiboard_data_sha256": data["multiboard"]["sha256"],
                                          "layouts": [layout_key(*k) for k in LAYOUTS],
                                          "coordinate_frequencies": data["config"].model.coordinate_frequencies},
                        seed, data, device, [__file__, multiboard_model.__file__], {"torch": torch.__version__})


def training_recipe(sharing, seed, data):
    """null_rule_16's recipe for body23_c32, every epoch trained (no early stopping), as the multi-board runs."""
    t = recipe(replace(MODEL, epochs=sharing.epochs), seed, data)
    return replace(t, patience=sharing.epochs)


def train(sharing, seed, data, device, run_dir, log):
    """multiboard_model.train's loop, unchanged, plus the sharing losses; the checkpoint follows Kilter validation."""
    t = training_recipe(sharing, seed, data)
    torch.set_num_threads(t.threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    arrays = data["arrays"]
    model = build(sharing, data).to(device)
    legal = MultiLegal(data["board"], data["hold_layouts"], data["max_holds"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t.learning_rate, betas=(t.beta1, t.beta2),
                                  weight_decay=t.weight_decay)
    generator = torch.Generator().manual_seed(seed)
    collator = Collator(probabilities=(t.p_scratch, t.p_starts, t.p_random), weighting=t.ascent_weighting, seed=seed)
    dataset = ClimbDataset(arrays, 0)
    loader = DataLoader(dataset, batch_sampler=LengthBucketSampler(dataset, t.batch_size, generator), collate_fn=collator)
    train_grades = arrays["conditions"][arrays["splits"] == 0, 0]
    statistics = (float(train_grades.mean()), float(train_grades.std()))
    # Board dropout draws from its own generator, so the rest of training draws exactly as without it.
    layout_rng = torch.Generator().manual_seed(seed + 1)
    total_steps = len(loader) * t.epochs
    warmup_steps = round(total_steps * t.warmup_fraction)

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return t.min_lr_ratio + (1 - t.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    best, best_epoch, epoch = math.inf, 0, 0
    for epoch in range(1, t.epochs + 1):
        started = time.time()
        model.train()
        losses, extras = [], {}
        for x, y, conditions, weights in loader:
            grades = conditions[:, 0].clone()
            if t.p_null_grade:
                conditions[torch.rand(len(x)) < t.p_null_grade, 0] = NULL_GRADE
            layouts = layouts_of(conditions)
            if sharing.layout_dropout:
                hide = torch.rand(len(x), generator=layout_rng) < sharing.layout_dropout
                conditions[hide, 2:] = 0.0
            null_rows = conditions[:, 0] == NULL_GRADE
            x, y, conditions, weights = x.to(device), y.to(device), conditions.to(device), weights.to(device)
            layouts, null_rows, grades = layouts.to(device), null_rows.to(device), grades.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, conditions, output_mask=y != PAD, layouts=layouts)
            if t.rule_loss:
                logits = logits.masked_fill(~legal(x, layouts)[y != PAD], -torch.inf)
            loss, _ = weighted_token_loss(logits, y, weights)
            auxiliary = model.auxiliary(x, null_rows, grades, statistics)
            total = loss + sum(auxiliary.values())
            if not torch.isfinite(total):
                raise RuntimeError(f"Nonfinite loss in epoch {epoch}")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
            for name, value in auxiliary.items():
                extras.setdefault(name, []).append(value.detach())
        kilter = (arrays["layouts"] == 0) & (arrays["splits"] == 1)
        validation = evaluate_grades(model, {**arrays, "splits": np.where(kilter, 1, 254).astype(np.uint8)}, 1, device,
                                     t.p_null_grade, legal=legal.fixed(0))
        score = validation["selection_nll_rules"]
        log({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()), "validation_selection_nll_rules": score,
             **{f"train_{name}": float(torch.stack(values).mean()) for name, values in extras.items()},
             "learning_rate": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - started, 1)})
        if score < best:
            best, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "sharing": asdict(sharing), "seed": seed}, run_dir / "best.pt")
    return {"parameters": parameter_count(model), "best_epoch": best_epoch, "epochs_completed": epoch,
            "best_kilter_validation_selection_nll_rules": best}


def load(run_dir, data, device):
    from pathlib import Path
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    model = build(SharingConfig(**state["sharing"]), data)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class TRAINER:
    sources = (__file__, multiboard_model.__file__)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(config_dict)

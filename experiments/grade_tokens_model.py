"""The multi-board convolution model that also grades, by generating a grade token after the climb.

experiments/multiboard.py's ``body23_c32`` (Kilter, Tension and MoonBoard climbs, the board as a condition)
with 18 more tokens: ``<start_grading>`` and one token per grade, V0 to V16. A climb's sequence can continue
past its end:

    BOS <given holds> SEP <remaining holds> EOS <start_grading> <grade>

**Training.** Every training row is the multi-board model's, unchanged. On rows whose grade the model is not
given (half of them, as ``null_rule_16``'s recipe already hides it), the sequence continues with
``<start_grading>`` and the climb's grade token, and both are targets in the same token loss as the holds.
Rows that are given their grade get no grading tokens, since the answer would be in the input.

**Rules.** The multi-board decoding rules, plus: after EOS only ``<start_grading>``, and after it only a
grade token. Before EOS the new tokens are never allowed, so generation and its likelihood with the rules
are unchanged in kind: the grade tokens take no probability from holds.

**Grading.** A climb is read as ``BOS SEP <its holds> EOS <start_grading>`` with no grade and its angle and
board, and the model's distribution over the 17 grade tokens at the last position is its grade
distribution (read as its expected grade or its most likely grade).

**Grade loss.** ``grade_loss="ce"`` (the default) scores the grade token with the token loss's cross entropy, a
one-hot target like every other token. ``grade_loss="mse"`` replaces it, at grade positions only, with the
squared error between the expected grade of the model's distribution over grade tokens and the true grade,
in units of the training rows' grade standard deviation; every other target keeps its cross entropy.

The convolution does not see the new tokens (they are read as padding), and adds nothing to their logits.
Training otherwise follows multiboard_model.train exactly, every epoch (no early stopping), with the
checkpoint at the lowest Kilter validation ``selection_nll_rules`` of generation.
"""
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from conv_transformer_model import ConvTransformerConfig, recipe
from generators import run_identity
from kilter.data import BOS, EOS, PAD, SEP, ClimbDataset, Collator
from kilter.experiment import LengthBucketSampler, evaluate_grades
from kilter.model import NULL_GRADE, parameter_count, weighted_token_loss
import multiboard_model
from multiboard_model import LAYOUTS, MultiBoardConvTransformer, MultiGrid, MultiLegal, layout_key, layouts_of

GRADES = 17                                        # V0 to V16


@dataclass(frozen=True)
class GradeTokenConfig(ConvTransformerConfig):
    grade_loss: str = "ce"                         # "ce" or "mse", for the grade token only


MODEL = GradeTokenConfig("grade_tokens")           # body23_c32, as experiments/multiboard.py --conv


class GradeTokens:
    """The new tokens' numbers, after the multi-board vocabulary."""

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.start = vocabulary
        self.first_grade = vocabulary + 1
        self.total = vocabulary + 1 + GRADES

    def grade(self, grades):
        return self.first_grade + grades.round().clamp(0, GRADES - 1).long()


class GradeTokenModel(MultiBoardConvTransformer):
    """MultiBoardConvTransformer with ``<start_grading>`` and the grade tokens."""

    def __init__(self, config, hold_features, max_len, grid):
        super().__init__(config, hold_features, max_len, grid)
        self.tokens = GradeTokens(self.vocab_size)
        self.extra = nn.Embedding(1 + GRADES, config.d_model)
        nn.init.normal_(self.extra.weight, std=0.02)
        self.output_bias = nn.Parameter(torch.zeros(self.tokens.total))

    def token_table(self):
        return torch.cat([super().token_table(), self.extra.weight])

    def forward(self, tokens, conditions, output_mask=None, layouts=None):
        x, table = self.hidden(tokens, conditions)
        selected = x[output_mask] if output_mask is not None else x
        logits = selected @ table.T + self.output_bias
        holds_only = tokens.masked_fill(tokens >= self.tokens.vocabulary, PAD)
        board = self.body(holds_only, selected, layouts_of(conditions) if layouts is None else layouts, output_mask)
        return logits + F.pad(board, (0, 1 + GRADES))


class GradeLegal:
    """MultiLegal over the whole vocabulary: holds' rules before EOS, then <start_grading>, then a grade."""

    def __init__(self, board, hold_layouts, max_holds, device, tokens):
        self.base = MultiLegal(board, hold_layouts, max_holds, device)
        self.tokens = tokens

    @torch.no_grad()
    def __call__(self, x, layouts):
        t = self.tokens
        allowed = self.base(x.masked_fill(x >= t.vocabulary, PAD), layouts)
        allowed = F.pad(allowed, (0, 1 + GRADES), value=False)
        after_eos, after_start = x == EOS, x == t.start
        allowed[after_eos] = False
        allowed[after_start] = False
        rows = after_eos.nonzero(as_tuple=True)
        allowed[rows[0], rows[1], t.start] = True
        rows = after_start.nonzero(as_tuple=True)
        allowed[rows[0], rows[1], t.first_grade:] = True
        return allowed

    def fixed(self, layout):
        return lambda x: self(x, torch.full((len(x),), layout, dtype=torch.long, device=x.device))


def with_grading(x, y, rows, grade_tokens, start_token):
    """Append EOS <start_grading> to the inputs and <start_grading> <grade> to the targets of ``rows``."""
    lengths = (x != PAD).sum(1)
    x = F.pad(x, (0, 2), value=PAD)
    y = F.pad(y, (0, 2), value=PAD)
    index = rows.nonzero(as_tuple=True)[0]
    end = lengths[index]
    x[index, end] = EOS
    x[index, end + 1] = start_token
    y[index, end] = start_token
    y[index, end + 1] = grade_tokens[index]
    return x, y


def build(config, data):
    features = data["board"].features(data["config"].model.coordinate_frequencies)
    return GradeTokenModel(config, features, data["max_holds"] + 4, MultiGrid(data["board"], data["hold_layouts"]))


def training_recipe(config, seed, data):
    t = recipe(config, seed, data)
    return replace(t, patience=config.epochs)


def identity(config, seed, data, device):
    train = asdict(training_recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("grade_tokens", {"model": asdict(config), "train": train, "grades": GRADES,
                                         "multiboard_data_sha256": data["multiboard"]["sha256"],
                                         "layouts": [layout_key(*k) for k in LAYOUTS],
                                         "coordinate_frequencies": data["config"].model.coordinate_frequencies},
                        seed, data, device, [__file__, multiboard_model.__file__], {"torch": torch.__version__})


def train(config, seed, data, device, run_dir, log):
    """multiboard_model.train's loop, with the grading tokens on rows whose grade is hidden."""
    t = training_recipe(config, seed, data)
    torch.set_num_threads(t.threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    arrays = data["arrays"]
    model = build(config, data).to(device)
    tokens = model.tokens
    legal = GradeLegal(data["board"], data["hold_layouts"], data["max_holds"], device, tokens)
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
    if config.grade_loss not in ("ce", "mse"):
        raise ValueError(f"Unknown grade loss {config.grade_loss}")
    grade_std = float(arrays["conditions"][arrays["splits"] == 0, 0].std())
    levels = torch.arange(GRADES, device=device, dtype=torch.float32)
    best, best_epoch, epoch = math.inf, 0, 0
    for epoch in range(1, t.epochs + 1):
        started = time.time()
        model.train()
        losses, grade_losses = [], []
        for x, y, conditions, weights in loader:
            grades = conditions[:, 0].clone()
            if t.p_null_grade:
                conditions[torch.rand(len(x)) < t.p_null_grade, 0] = NULL_GRADE
            graded = conditions[:, 0] == NULL_GRADE
            x, y = with_grading(x, y, graded, tokens.grade(grades), tokens.start)
            x, y, conditions, weights = x.to(device), y.to(device), conditions.to(device), weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            mask = y != PAD
            logits = model(x, conditions, output_mask=mask)
            if t.rule_loss:
                logits = logits.masked_fill(~legal(x, layouts_of(conditions))[mask], -torch.inf)
            if config.grade_loss == "ce":
                loss, per_token = weighted_token_loss(logits, y, weights)
            else:
                targets = y[mask]
                per_token = F.cross_entropy(logits, targets, reduction="none")
                at_grade = targets >= tokens.first_grade
                expected = logits[at_grade, tokens.first_grade:].float().softmax(-1) @ levels
                truth = (targets[at_grade] - tokens.first_grade).float()
                per_token = per_token.masked_scatter(at_grade, ((expected - truth) / grade_std) ** 2)
                row_weights = weights.unsqueeze(1).expand_as(y)[mask]
                loss = (per_token * row_weights).sum() / row_weights.sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
            is_grade = y[mask] >= tokens.first_grade
            if is_grade.any():
                grade_losses.append(per_token.detach()[is_grade].mean())
        kilter = (arrays["layouts"] == 0) & (arrays["splits"] == 1)
        validation = evaluate_grades(model, {**arrays, "splits": np.where(kilter, 1, 254).astype(np.uint8)}, 1, device,
                                     t.p_null_grade, legal=legal.fixed(0))
        score = validation["selection_nll_rules"]
        log({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()),
             "train_grade_token_loss": float(torch.stack(grade_losses).mean()),
             "validation_selection_nll_rules": score, "learning_rate": optimizer.param_groups[0]["lr"],
             "seconds": round(time.time() - started, 1)})
        if score < best:
            best, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "config": asdict(config), "seed": seed}, run_dir / "best.pt")
    return {"parameters": parameter_count(model), "best_epoch": best_epoch, "epochs_completed": epoch,
            "best_kilter_validation_selection_nll_rules": best}


def load(run_dir, data, device):
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    model = build(GradeTokenConfig(**state["config"]), data)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.no_grad()
def grade_distribution(model, arrays, rows, device, batch=512):
    """Each row's distribution over V0-V16: the model's grade tokens after BOS SEP <holds> EOS <start_grading>."""
    t = model.tokens
    offsets, flat = arrays["offsets"], arrays["tokens"]
    out = []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        sequences = [[BOS, SEP, *flat[offsets[i]:offsets[i + 1]].tolist(), EOS, t.start] for i in chunk]
        length = max(map(len, sequences))
        x = torch.full((len(chunk), length), PAD, dtype=torch.long)
        for k, s in enumerate(sequences):
            x[k, :len(s)] = torch.tensor(s)
        conditions = torch.as_tensor(arrays["conditions"][chunk].copy())
        conditions[:, 0] = NULL_GRADE
        x, conditions = x.to(device), conditions.to(device)
        last = (x != PAD).sum(1) - 1
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[torch.arange(len(x), device=device), last] = True
        logits = model(x, conditions, output_mask=mask)
        out.append(logits[:, t.first_grade:].float().softmax(-1).cpu())
    return torch.cat(out).numpy().astype(np.float64)


class TRAINER:
    sources = (__file__, multiboard_model.__file__)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(asdict)

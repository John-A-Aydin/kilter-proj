"""The LSTM generator's model and training, for experiments/lstm_generator.py.

The transformer ``null_rule_16`` is a causal decoder over ``BOS <given> SEP <rest> EOS``. This
baseline replaces its attention blocks with a stacked LSTM and keeps everything else:

- **Inputs**: the same token embeddings (hold embedding + MLP of the hold's geometry features +
  role embedding, tied to the output with a vocabulary bias), the same segment embedding for the
  given and remaining blocks, and the same condition network over grade, angle and the null-grade
  flag, added at every position. No position embedding, since the recurrence carries order.
- **Training**: kilter's own given-set mixture (``Collator``), batches grouped by length
  (``LengthBucketSampler``), half the rows with a null grade (redrawn every batch), the decoding
  rules in the loss (``rule_loss``), AdamW with warmup and cosine decay, and the checkpoint with the
  lowest validation ``selection_nll_rules``, stopping after 2 epochs without improvement. Every
  setting not in ``LSTMConfig`` is read from ``null_rule_16``'s config, so the recipe cannot drift.

A run's identity hashes this file, not the script, so adding configurations to the script's sweep
never invalidates finished runs.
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

from generators import run_identity
from kilter.data import PAD, SEP, ClimbDataset, Collator
from kilter.experiment import LengthBucketSampler, evaluate_grades
from kilter.model import NULL_GRADE, condition_features, condition_width, parameter_count, weighted_token_loss
from kilter.sampling import LegalTokens


@dataclass(frozen=True)
class LSTMConfig:
    """What may differ from ``null_rule_16``: the network, and the few training settings swept here.

    ``null_grade`` and ``climb_tags`` are fixed: they are read by kilter.sampling as for the transformer.
    """
    name: str
    d_model: int = 384
    n_layers: int = 2
    dropout: float = 0.1
    learning_rate: float = 0.001
    epochs: int = 16
    null_grade: bool = True
    climb_tags: str = ""


class ClimbLSTM(nn.Module):
    """A stacked LSTM over ``BOS given SEP rest``, with ClimbTransformer's tied, geometry-aware embeddings."""

    def __init__(self, config, hold_features, max_len):
        super().__init__()
        d = config.d_model
        self.config = config
        self.max_len = max_len
        self.register_buffer("hold_features", torch.as_tensor(hold_features, dtype=torch.float32), persistent=False)
        n_holds = self.hold_features.shape[0]
        self.vocab_size = 4 + 4 * n_holds
        self.special = nn.Embedding(4, d)
        self.hold = nn.Embedding(n_holds, d)
        self.role = nn.Embedding(4, d)
        self.geometry = nn.Sequential(nn.Linear(self.hold_features.shape[1], d), nn.GELU(), nn.Linear(d, d))
        self.segment = nn.Embedding(2, d)
        self.condition = nn.Sequential(nn.Linear(condition_width(config), d), nn.GELU(), nn.Linear(d, d))
        self.dropout = nn.Dropout(config.dropout)
        self.output_bias = nn.Parameter(torch.zeros(self.vocab_size))
        # The transformer's initialization for its embeddings and linear layers; the LSTM keeps PyTorch's.
        self.apply(self._initialize)
        self.lstm = nn.LSTM(d, d, num_layers=config.n_layers, batch_first=True,
                            dropout=config.dropout if config.n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def token_table(self):
        """Embedding of every token, as ClimbTransformer.token_table builds it."""
        holds = self.hold.weight + self.geometry(self.hold_features)
        hold_roles = (holds.unsqueeze(1) + self.role.weight.unsqueeze(0)).reshape(-1, holds.shape[1])
        return torch.cat([self.special.weight, hold_roles])

    def forward(self, tokens, conditions, output_mask=None):
        if tokens.shape[1] > self.max_len:
            raise ValueError(f"Context {tokens.shape[1]} exceeds {self.max_len}")
        # Padding only ever follows a row's tokens, and the LSTM reads left to right, so it changes nothing earlier.
        segment = (tokens == SEP).long().cumsum(1).clamp(max=1)
        table = self.token_table()
        x = (F.embedding(tokens, table) + self.segment(segment)
             + self.condition(condition_features(conditions, self.config.null_grade)).unsqueeze(1))
        x, _ = self.lstm(self.dropout(x))
        x = self.norm(self.dropout(x))
        if output_mask is not None:
            x = x[output_mask]
        return x @ table.T + self.output_bias


def config_dict(config):
    return asdict(config)


def recipe(config, seed, data):
    """``null_rule_16``'s training config with this run's seed and the swept settings."""
    return replace(data["config"].train, seed=seed, learning_rate=config.learning_rate, epochs=config.epochs)


def build(config, data):
    return ClimbLSTM(config, data["board"].features(data["config"].model.coordinate_frequencies), data["max_holds"] + 2)


def identity(config, seed, data, device):
    train = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("lstm", {"model": asdict(config), "train": train,
                                 "coordinate_frequencies": data["config"].model.coordinate_frequencies},
                        seed, data, device, [__file__], {"torch": torch.__version__})


def train(config, seed, data, device, run_dir, log):
    """kilter.experiment.train's loop for the LSTM: same sampler, mixture, null grades, rule loss and schedule."""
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
    model = build(LSTMConfig(**state["config"]), data)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class TRAINER:
    """What experiments/generators.py needs from this script."""
    sources = (__file__,)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(config_dict)

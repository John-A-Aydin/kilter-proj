"""The transformer with body-sized convolutions over the board, for experiments/conv_transformer.py.

The transformer ``null_rule_16`` reads a climb as a sequence. Its hold embeddings carry each hold's
position, but it has no built-in notion of which holds lie near each other. This model adds that:
convolution kernels about one fully extended climber in size look at the climb on a picture of the
board, and their response at each hold scores that hold as the next one. The transformer keeps the
sequence (given and remaining holds, order, grade, angle) and decides which detectors matter at
each step.

**The board picture.** Holds sit on a lattice of 4 raw board units. The 12 x 12 board is 144 units
wide (``hold_x`` is ``raw_x / 144``), so a unit is an inch and a cell is 4 in (10.16 cm). The
lattice is 35 columns (``raw_x`` 4-140: the bolt-on holds and the screw-on footholds between them)
by 38 rows (``raw_y`` 4-152, the two kickboard rows first). Three rows (``raw_y`` 12, 140 and 148)
have no holds and stay 0, as does every other cell without a hold or with a hold the climb does not
use. There are 4 channels, one per role (start, hand, finish, foot), and 476 of the 1,330 cells hold
a hold. ``BoardGrid`` finds the lattice from the hold coordinates and checks no two holds share a cell.

**The kernel.** A climber fully extended from toe to fingertip is about 1.33 x stature (overhead
fingertip reach standing flat) plus about 10 cm for pointed toes: about 2.4 m for a 1.75 m climber,
or 23-24 cells. Kernels are square, so a body stretched sideways fits too (arm span is about
stature), and odd, so they center on a cell: 23 x 23 cells is 2.34 m. ``kernel`` sets the side.

**One layer, computed exactly and only where needed.** For the climb so far at step t (given holds
and every hold generated before t), the convolution's response at hold cell q is
``a_t[q, c] = b_c + sum over climb holds (p, role) of W[c, role, row_p - row_q + k, col_p - col_q + k]``
(zero outside the kernel), which is ``Conv2d(4, C, kernel, padding=kernel // 2)`` of the board
picture read at q (tests/test_conv_transformer.py checks it against ``F.conv2d``). The convolution
is linear in the picture and the picture grows by one hold per step, so the responses for every
prefix are a cumulative sum over the sequence of each hold's own response (its "stamp"). Each
prefix costs one addition instead of a convolution, and only the 476 hold cells are computed.

**Combining it with the transformer.** The responses go through a GELU: ``f_t[q]`` is C detector
values for a body-sized window centered on hold q. The transformer's final state ``h_t`` gives a
readout per role, ``R_t = Linear(h_t)`` (4 x C), and the token (q, role) gets the extra logit
``f_t[q] . R_t[role]``, added to the transformer's own. So the convolutions say what the climb
looks like around each candidate hold, and the transformer, which knows the order, the grade, the
angle and what is still needed, says which of those patterns to favor now. With ``conv_channels =
0`` the model is exactly ``ClimbTransformer``, the control.

**Training** is experiments/lstm_model.py's copy of kilter.experiment.train's loop, unchanged:
kilter's given-set mixture, length-bucketed batches, half the grades null, the decoding rules in
the loss, AdamW with warmup and cosine decay, and the checkpoint with the lowest validation
``selection_nll_rules``. Every setting not in ``ConvTransformerConfig`` is read from
``null_rule_16``'s config, so the recipe cannot drift.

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
from kilter.model import (NULL_GRADE, ClimbTransformer, condition_features, parameter_count,
                          weighted_token_loss)
from kilter.sampling import LegalTokens

ROLES = 4
SPECIALS = 4


@dataclass(frozen=True)
class ConvTransformerConfig:
    """What may differ from ``null_rule_16``: the convolution, and the few training settings swept here.

    The transformer's own sizes default to ``null_rule_16``'s. ``null_grade`` and ``climb_tags`` are
    fixed: kilter.sampling reads them as for the transformer.
    """
    name: str
    conv_channels: int = 32
    kernel: int = 23
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    ff_multiplier: int = 4
    dropout: float = 0.1
    learning_rate: float = 0.001
    epochs: int = 16
    null_grade: bool = True
    climb_tags: str = ""


def lattice(values):
    """Integer lattice index of each coordinate, and the lattice's size; refuses values off the lattice."""
    unique = np.unique(np.round(values, 6))
    step = np.diff(unique).min()
    position = (values - unique[0]) / step
    index = np.round(position).astype(np.int64)
    if np.abs(position - index).max() > 1e-3:
        raise ValueError("Hold coordinates are not on a regular lattice")
    return index, int(index.max()) + 1


class BoardGrid:
    """Each hold's (row, column) cell on the board lattice: 38 rows (bottom first) by 35 columns."""

    def __init__(self, board):
        self.row, self.rows = lattice(np.asarray(board.y, dtype=np.float64))
        self.column, self.columns = lattice(np.asarray(board.x, dtype=np.float64))
        cells = self.row * self.columns + self.column
        if len(np.unique(cells)) != len(cells):
            raise ValueError("Two holds share a lattice cell")

    def offsets(self, kernel):
        """[source hold p, target hold q] -> flat kernel index of p seen from q, or kernel**2 when p is outside it.

        The index is that of ``Conv2d``'s cross-correlation: the response at q to a hold at p uses
        ``W[..., row_p - row_q + k, col_p - col_q + k]`` with ``k = kernel // 2``.
        """
        k = kernel // 2
        dr = self.row[:, None] - self.row[None, :] + k
        dc = self.column[:, None] - self.column[None, :] + k
        inside = (dr >= 0) & (dr < kernel) & (dc >= 0) & (dc < kernel)
        return np.where(inside, dr * kernel + dc, kernel * kernel)

    def picture(self, tokens):
        """The 4 x rows x columns board picture of hold tokens: 1 at each used hold's cell in its role's channel."""
        image = np.zeros((ROLES, self.rows, self.columns), dtype=np.float32)
        for t in tokens:
            if t >= SPECIALS:
                hold, role = divmod(int(t) - SPECIALS, ROLES)
                image[role, self.row[hold], self.column[hold]] = 1.0
        return image


class BodyConvolution(nn.Module):
    """Body-sized convolutions over the climb so far, read at every hold cell, as extra logits per (hold, role)."""

    def __init__(self, grid, channels, kernel, d_model, dropout):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("The kernel needs an odd side to center on a cell")
        self.channels, self.kernel = channels, kernel
        self.register_buffer("offsets", torch.as_tensor(grid.offsets(kernel)), persistent=False)
        self.n_holds = self.offsets.shape[0]
        # The convolution weight as Conv2d holds it, flattened: [channels, roles, kernel * kernel].
        self.weight = nn.Parameter(torch.randn(channels, ROLES, kernel * kernel) * 0.1)
        self.bias = nn.Parameter(torch.zeros(channels))
        self.readout = nn.Linear(d_model, ROLES * channels)
        nn.init.normal_(self.readout.weight, std=0.02)
        nn.init.zeros_(self.readout.bias)
        self.dropout = nn.Dropout(dropout)
        self._cache = None

    def stamps(self):
        """[vocabulary, holds * channels]: each token's response at every hold cell; zero for special tokens.

        Reused without gradients while the weight is unchanged (sampling calls the model once per hold).
        """
        key = (self.weight._version, self.weight.data_ptr(), self.weight.device)
        if not torch.is_grad_enabled() and self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        padded = torch.cat([self.weight, self.weight.new_zeros(self.channels, ROLES, 1)], dim=2)
        table = padded[:, :, self.offsets]                       # [channels, roles, p, q]
        table = table.permute(2, 1, 3, 0).reshape(self.n_holds * ROLES, self.n_holds * self.channels)
        table = torch.cat([table.new_zeros(SPECIALS, table.shape[1]), table])
        if not torch.is_grad_enabled():
            self._cache = (key, table)
        return table

    def responses(self, tokens):
        """[batch, length, holds, channels]: the convolution at every hold cell, for the climb up to each position."""
        batch, length = tokens.shape
        stamps = F.embedding(tokens, self.stamps()).cumsum(1)
        return stamps.view(batch, length, self.n_holds, self.channels) + self.bias

    def forward(self, tokens, hidden, output_mask=None):
        responses = self.responses(tokens)
        if output_mask is not None:
            responses = responses[output_mask]
        else:
            responses = responses.flatten(0, 1)
            hidden = hidden.flatten(0, 1)
        features = self.dropout(F.gelu(responses))                  # [n, holds, channels]
        readout = self.readout(hidden).view(-1, ROLES, self.channels)
        logits = torch.einsum("nqc,nrc->nqr", features, readout).flatten(1)
        logits = torch.cat([logits.new_zeros(len(logits), SPECIALS), logits], dim=1)
        return logits if output_mask is not None else logits.view(*tokens.shape, -1)


class ConvClimbTransformer(ClimbTransformer):
    """ClimbTransformer plus ``BodyConvolution``'s logits; exactly ClimbTransformer with no channels."""

    def __init__(self, config, hold_features, max_len, grid):
        super().__init__(config, hold_features, max_len)
        self.body = (BodyConvolution(grid, config.conv_channels, config.kernel, config.d_model, config.dropout)
                     if config.conv_channels else None)

    def hidden(self, tokens, conditions):
        """ClimbTransformer.forward up to its final norm: the state at every position, and the token table."""
        length = tokens.shape[1]
        if length > self.max_len:
            raise ValueError(f"Context {length} exceeds {self.max_len}")
        index = torch.arange(length, device=tokens.device).unsqueeze(0)
        is_sep = tokens == SEP
        segment = is_sep.long().cumsum(1).clamp(max=1)
        sep_index = (is_sep.long() * index).amax(1, keepdim=True)
        position = index - sep_index * segment
        table = self.token_table()
        x = (F.embedding(tokens, table) + self.position(position) + self.segment(segment)
             + self.condition(condition_features(conditions, self.config.null_grade)).unsqueeze(1))
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x), table

    def forward(self, tokens, conditions, output_mask=None):
        x, table = self.hidden(tokens, conditions)
        selected = x[output_mask] if output_mask is not None else x
        logits = selected @ table.T + self.output_bias
        if self.body is not None:
            logits = logits + self.body(tokens, selected if output_mask is not None else x, output_mask)
        return logits


def config_dict(config):
    return asdict(config)


def recipe(config, seed, data):
    """``null_rule_16``'s training config with this run's seed and the swept settings."""
    return replace(data["config"].train, seed=seed, learning_rate=config.learning_rate, epochs=config.epochs)


def build(config, data):
    board = data["board"]
    return ConvClimbTransformer(config, board.features(data["config"].model.coordinate_frequencies),
                                data["max_holds"] + 2, BoardGrid(board))


def identity(config, seed, data, device):
    train = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("conv_transformer", {"model": asdict(config), "train": train,
                                             "coordinate_frequencies": data["config"].model.coordinate_frequencies},
                        seed, data, device, [__file__], {"torch": torch.__version__})


def train(config, seed, data, device, run_dir, log):
    """experiments/lstm_model.py's training loop (kilter.experiment.train's), for this model."""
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
    """What experiments/generators.py needs from this script."""
    sources = (__file__,)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(config_dict)

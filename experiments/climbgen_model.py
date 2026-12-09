"""Boardsesh's climbgen writer, reimplemented to be retrained on this project's split, for
experiments/climbgen_baseline.py.

climbgen (https://github.com/FISHARMNIC/boardsesh, ml/climbgen/train.py on the feat/climb-generator-v2
branch, commit 0ec3a0e; MIT; the trained models are https://huggingface.co/fisharmnic/boardsesh-climbgen)
is the small on-device generator in the Boardsesh app: one decoder-only transformer per board layout that
writes a climb hold by hold. This file follows its v2 writer and its Kilter settings:

- the sequence ``BOS, angle, grade, [tags], SEP, holds..., EOS``, one token per (hold, role) with the
  roles in the order start, hand, finish, foot, and the holds sorted by height and then from left to
  right (``hold_order``: by (y, x)), so a climb has exactly one sequence;
- a pre-LayerNorm transformer written by hand: width 96, 3 layers, 4 heads, feed-forward 288, tanh
  GELU, no dropout, learned positions, a final LayerNorm, and the output layer tied to the token
  embedding (no bias);
- the loss is cross entropy over the holds and EOS only (the prefix up to SEP is given), averaged
  over tokens;
- AdamW (learning rate 2e-3, weight decay 0.05), batch 256, a one-cycle schedule (5% warm-up), 20
  epochs, gradients clipped at 1.0, and V8+ climbs repeated each epoch (x2 V8-V9, x3 V10-V11, x4 V12+);
  the epoch with the best validation loss is kept.

What changes:

- the data: this project's rows and split instead of climbgen's (listed climbs with at least 3
  ascents, at most 30 holds, a 5% validation split by CRC32 of the climb uuid). This allows up to
  ``max_holds`` (40) holds, so the position table has 45 rows, and grades up to V16 (climbgen stops at
  V15), so there are 17 grade tokens;
- no keyword tags. climbgen also conditions on tags, some read from the climb's name and description
  and some computed from its holds ("reachy", "traverse", "short", "long"), which would give the model
  part of the answer when scoring. Every other generator here gets only the grade and the angle, and
  so does this one. Training already drops each tag a quarter of the time, so an empty tag list is a
  prompt climbgen knows;
- the kept epoch is the one with the lowest validation nats per climb, as for GenClimb.

This file is the run identity's source (experiments/generators.py): editing it retrains.
"""
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from generators import run_identity
from kilter.data import FINISH, FOOT, HAND, START

PAD, BOS, SEP, EOS = 0, 1, 2, 3
ROLES = (START, HAND, FINISH, FOOT)  # climbgen's role order: its role index r is ROLES.index(this project's role)
GRADES = 17  # V0-V16


@dataclass(frozen=True)
class ClimbgenConfig:
    """climbgen's Kilter writer (train.py defaults)."""
    name: str
    dim: int = 96
    layers: int = 3
    heads: int = 4
    ff: int = 288
    learning_rate: float = 2e-3
    weight_decay: float = 0.05
    batch_size: int = 256
    epochs: int = 20
    warmup: float = 0.05
    grad_clip: float = 1.0
    hard_oversample: bool = True


class Vocabulary:
    """climbgen's token layout without tags: specials, angles, grades, then four tokens per hold."""

    def __init__(self, board, angles):
        self.angles = sorted(angles)
        self.angle_base = 4
        self.grade_base = self.angle_base + len(self.angles)
        self.hold_base = self.grade_base + GRADES
        self.holds = len(board.holds)
        self.size = self.hold_base + 4 * self.holds
        # Height first, then left to right: climbgen's hold_order. Every Kilter hold has its own position.
        order = sorted(range(self.holds), key=lambda h: (float(board.y[h]), float(board.x[h])))
        if len({(float(board.y[h]), float(board.x[h])) for h in order}) != self.holds:
            raise ValueError("Two holds share a position, so climbgen's order is not defined")
        self.rank = np.empty(self.holds, dtype=np.int64)
        self.rank[order] = np.arange(self.holds)

    def sequence(self, pairs, grade, angle):
        """(dense hold, this project's role) pairs as climbgen's tokens, without the final EOS."""
        holds = sorted(pairs, key=lambda pair: self.rank[pair[0]])
        return ([BOS, self.angle_base + self.angles.index(int(angle)), self.grade_base + int(grade), SEP]
                + [self.hold_base + 4 * dense + ROLES.index(role) for dense, role in holds])


def encode(data):
    """Every row as a padded tensor of climbgen sequences, built once: data["climbgen"] = (vocab, {split: tensor})."""
    if "climbgen" in data:
        return data["climbgen"]
    arrays, board = data["arrays"], data["board"]
    angles = sorted(set(np.rint(arrays["conditions"][:, 1] * 90).astype(int).tolist()))
    vocab = Vocabulary(board, angles)
    width = 4 + data["max_holds"] + 1
    out = {}
    for split, split_id in (("train", 0), ("validation", 1), ("test", 2)):
        rows = np.flatnonzero(arrays["splits"] == split_id)
        tensor = torch.full((len(rows), width), PAD, dtype=torch.long)
        grades = torch.empty(len(rows), dtype=torch.long)
        for i, row in enumerate(rows):
            tokens = arrays["tokens"][arrays["offsets"][row]:arrays["offsets"][row + 1]]
            pairs = [divmod(int(t) - 4, 4) for t in tokens]
            grade, angle = int(arrays["conditions"][row, 0]), round(float(arrays["conditions"][row, 1]) * 90)
            sequence = vocab.sequence(pairs, grade, angle) + [EOS]
            tensor[i, :len(sequence)] = torch.tensor(sequence)
            grades[i] = grade
        out[split] = (tensor, grades)
    data["climbgen"] = (vocab, out)
    return data["climbgen"]


class Block(nn.Module):
    def __init__(self, dim, heads, ff):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ff)
        self.fc2 = nn.Linear(ff, dim)

    def forward(self, x):
        batch, length, dim = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(dim, dim=2)
        shape = (batch, length, self.heads, dim // self.heads)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).reshape(batch, length, dim))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))


class ClimbGen(nn.Module):
    def __init__(self, config, vocab_size, max_len):
        super().__init__()
        self.config = config
        self.tok = nn.Embedding(vocab_size, config.dim)
        self.pos = nn.Embedding(max_len, config.dim)
        self.blocks = nn.ModuleList(Block(config.dim, config.heads, config.ff) for _ in range(config.layers))
        self.ln_f = nn.LayerNorm(config.dim)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x) @ self.tok.weight.T


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def targets(tokens):
    """Labels for ``tokens[:, :-1]``: the next token, with everything up to and including SEP set to PAD."""
    labels = tokens[:, 1:].clone()
    sep = (tokens == SEP).float().argmax(dim=1)
    labels[torch.arange(labels.shape[1], device=tokens.device)[None, :] < sep[:, None]] = PAD
    return labels


class LegalTokens:
    """The decoding rules, carried over to climbgen's order: continuations no training climb has.

    Every training climb lists its holds by increasing (height, x), has 1-2 start and 1-2 finish holds and
    at most ``max_holds`` holds, and ends with EOS. So a hold must come later in that order than the last
    one (which also rules out repeats), a third start or finish is barred, EOS needs a start and a finish,
    and, as in kilter.sampling.allowed_tokens, a hold is barred when it would leave too few later holds or
    free slots to place a missing start or finish. Only a hold or EOS can follow SEP or a hold.
    ``__call__`` gives the mask for every position of a batch of inputs.
    """

    def __init__(self, vocab, max_holds, device):
        self.vocab, self.max_holds = vocab, max_holds
        size = vocab.size
        rank = torch.full((size,), -1, dtype=torch.long)
        role = torch.full((size,), -1, dtype=torch.long)
        hold_tokens = torch.arange(vocab.hold_base, size)
        rank[hold_tokens] = torch.as_tensor(vocab.rank)[(hold_tokens - vocab.hold_base) // 4]
        role[hold_tokens] = (hold_tokens - vocab.hold_base) % 4
        self.rank, self.role = rank.to(device), role.to(device)
        self.later = torch.where(rank >= 0, vocab.holds - 1 - rank, 0).to(device)  # holds after this one in the order
        self.is_hold = (rank >= 0).to(device)
        self.start, self.finish = ROLES.index(START), ROLES.index(FINISH)

    @torch.no_grad()
    def __call__(self, tokens):
        is_hold = tokens >= self.vocab.hold_base
        rank, role = self.rank[tokens], self.role[tokens]
        last = torch.where(is_hold, rank, -1).cummax(1).values
        count = is_hold.long().cumsum(1)
        starts = (is_hold & (role == self.start)).long().cumsum(1)
        finishes = (is_hold & (role == self.finish)).long().cumsum(1)
        needed = (starts == 0).long() + (finishes == 0).long()
        after_sep = (tokens == SEP).long().cumsum(1) > 0
        r, c = self.rank[None, None, :], self.role[None, None, :]
        fills = ((c == self.start) & (starts == 0)[..., None]) | ((c == self.finish) & (finishes == 0)[..., None])
        room = torch.minimum(self.later[None, None, :], (self.max_holds - count - 1)[..., None])
        allowed = (self.is_hold[None, None, :] & (r > last[..., None]) & (count < self.max_holds)[..., None]
                   & ((c != self.start) | (starts < 2)[..., None]) & ((c != self.finish) | (finishes < 2)[..., None])
                   & (needed[..., None] - fills.long() <= room))
        allowed[..., EOS] = needed == 0
        return allowed & after_sep[..., None]


@torch.no_grad()
def nats_per_climb(model, tokens, device, legal=None, batch_size=512):
    """Mean over climbs of -log p(holds + EOS | angle, grade), without and (with ``legal``) with the rules."""
    model.eval()
    total, ruled = 0.0, 0.0
    lengths = (tokens != PAD).sum(1)
    order = torch.argsort(lengths)
    for start in range(0, len(order), batch_size):
        index = order[start:start + batch_size]
        batch = tokens[index, :int(lengths[index].max())].to(device)
        logits = model(batch[:, :-1]).float()
        labels = targets(batch)
        mask = labels != PAD
        total += F.cross_entropy(logits[mask], labels[mask], reduction="sum").item()
        if legal is not None:
            ruled_logits = logits.masked_fill(~legal(batch[:, :-1]), -torch.inf)
            ruled += F.cross_entropy(ruled_logits[mask], labels[mask], reduction="sum").item()
    result = {"nll_per_climb": total / len(tokens)}
    if legal is not None:
        result["nll_rules"] = ruled / len(tokens)
    return result


def hard_repeats(grade):
    """How many times a climb appears per epoch, as in climbgen: hard grades are rare in the data."""
    return 4 if grade >= 12 else 3 if grade >= 10 else 2 if grade >= 8 else 1


def config_dict(config):
    return asdict(config)


def identity(config, seed, data, device):
    return run_identity("climbgen", {"model": asdict(config), "max_holds": data["max_holds"]}, seed, data, device,
                        [__file__], {"torch": torch.__version__})


def build(config, vocab, data):
    return ClimbGen(config, vocab.size, 4 + data["max_holds"] + 1)


def train(config, seed, data, device, run_dir, log):
    """climbgen's training loop on this project's training rows; keeps the epoch with the best validation nats."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    vocab, splits = encode(data)
    train_tokens, train_grades = splits["train"]
    if config.hard_oversample:
        repeats = torch.tensor([hard_repeats(int(g)) for g in train_grades])
        train_tokens = train_tokens.repeat_interleave(repeats, dim=0)
    model = build(config, vocab, data).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(train_tokens) / config.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config.learning_rate,
                                                   total_steps=config.epochs * steps_per_epoch,
                                                   pct_start=config.warmup)
    lengths = (train_tokens != PAD).sum(1)
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch = math.inf, 0
    for epoch in range(1, config.epochs + 1):
        started = time.time()
        model.train()
        losses = []
        order = torch.randperm(len(train_tokens), generator=generator)
        for start in range(0, len(order), config.batch_size):
            index = order[start:start + config.batch_size]
            batch = train_tokens[index, :int(lengths[index].max())].to(device)
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets(batch).reshape(-1), ignore_index=PAD)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
        validation = nats_per_climb(model, splits["validation"][0], device)["nll_per_climb"]
        log({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()), "validation_nll_per_climb": validation,
             "seconds": round(time.time() - started, 1)})
        if validation < best:
            best, best_epoch = validation, epoch
            torch.save({"model": model.state_dict(), "config": asdict(config), "seed": seed}, run_dir / "best.pt")
    return {"parameters": parameter_count(model), "training_rows": len(train_tokens), "best_epoch": best_epoch,
            "best_validation_nll_per_climb": best}


def load(run_dir, data, device):
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    config = ClimbgenConfig(**state["config"])
    vocab, _ = encode(data)
    model = build(config, vocab, data)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), vocab


class TRAINER:
    """What experiments/generators.py needs from this module."""
    sources = (__file__,)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(config_dict)

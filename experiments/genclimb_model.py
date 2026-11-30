"""GenClimb, reimplemented to be retrained on this project's split, for experiments/genclimb_baseline.py.

GenClimb (https://github.com/dotmstfa/GenClimb, by Mustafa, "MIT License (Non-Commercial)"; the trained
model is https://huggingface.co/stfamod/genclimb-large-quantized) is a sequence-to-sequence transformer:
an encoder reads a short source sequence (the board and the grade), and a decoder writes the climb as
``p<placement> r<role>`` token pairs, in the order the Kilter database stores a climb's holds, which is
by placement id. This file follows its genClimb.py and its "large" configuration:

- ``nn.TransformerEncoder`` and ``nn.TransformerDecoder``, 5 layers each, width 512, 4 heads,
  feed-forward 1024, dropout 0.15, GELU, layer norm eps 1e-5, post-norm (``norm_first=False``);
- one ``nn.Embedding`` of ``vocab + 1`` rows shared by source and target, with the PAD row as
  ``padding_idx``, scaled by √512, plus fixed sinusoidal positions (``max_len=1024``) and dropout;
- a linear output layer over the vocabulary, a causal mask and key-padding masks, and no
  ``memory_key_padding_mask`` (the source is never padded here);
- the decoder input is ``<SOS> + target`` and the label ``target + <EOS>``; cross entropy ignores PAD;
- Adam (not AdamW), learning rate 1e-4, weight decay 0.0125 (the config spells it ``weigh_decay``,
  which the script cannot read, so its value is taken from the model card), batch 32, 8 epochs,
  no schedule, warmup or gradient clipping.

What changes is only the data and the vocabulary built from it: this project's 476 holds, its four
roles (``r12`` start, ``r13`` hand, ``r14`` finish, ``r15`` foot, the Kilter role codes), V grades
``V0``-``V16``, and the one board this project uses. ``GenClimbConfig.angle`` is the one option
that departs from GenClimb: it adds the wall angle to the source.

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

from generators import run_identity
from kilter.data import FINISH, FOOT, HAND, START

SOS, EOS, PAD = 0, 1, 2  # GenClimb's ids for its special tokens
ROLE_CODES = {START: 12, HAND: 13, FINISH: 14, FOOT: 15}  # Kilter role ids, as in GenClimb's r-tokens
BOARD = "12 x 12 with kickboard Square"  # GenClimb's name for the Kilter Board Original layout this project uses
GRADES = 17


@dataclass(frozen=True)
class GenClimbConfig:
    """GenClimb's large configuration. ``angle`` adds the wall angle to the source, as ``a<degrees>``:
    GenClimb itself has no angle input, while every other method here conditions on it."""
    name: str
    angle: bool = False
    dim: int = 512
    num_heads: int = 4
    num_layers: int = 5
    ff_dim: int = 1024
    dropout: float = 0.15
    layer_norm_eps: float = 1e-5
    learning_rate: float = 1e-4
    weight_decay: float = 0.0125
    batch_size: int = 32
    epochs: int = 8


class Vocabulary:
    """GenClimb's token layout: specials, then p-tokens, r-tokens, grades, boards, and here angles."""

    def __init__(self, board, angles):
        self.tokens = ["<SOS>", "<EOS>", "<PAD>"]
        self.tokens += [f"p{hold}" for hold in board.holds]
        self.first_hold = 3
        self.first_role = len(self.tokens)
        self.tokens += [f"r{ROLE_CODES[role]}" for role in (START, HAND, FINISH, FOOT)]
        self.role_of_token = {self.first_role + i: role for i, role in enumerate((START, HAND, FINISH, FOOT))}
        self.token_of_role = {role: token for token, role in self.role_of_token.items()}
        self.first_grade = len(self.tokens)
        self.tokens += [f"V{g}" for g in range(GRADES)]
        self.board = len(self.tokens)
        self.tokens.append(BOARD)
        self.first_angle = len(self.tokens)
        self.angles = sorted(angles)
        self.tokens += [f"a{a}" for a in self.angles]
        self.id = {token: i for i, token in enumerate(self.tokens)}
        self.holds = len(board.holds)

    def __len__(self):
        return len(self.tokens)

    def source(self, grade, angle, use_angle):
        tokens = [self.board, self.first_grade + int(grade)]
        return tokens + [self.first_angle + self.angles.index(int(angle))] if use_angle else tokens

    def target(self, pairs):
        """(dense hold, role) pairs, already in placement-id order, as p/r tokens."""
        out = []
        for dense, role in pairs:
            out += [self.first_hold + dense, self.token_of_role[role]]
        return out


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positions with dropout, as in GenClimb (and the PyTorch tutorial it follows)."""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class GenClimb(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.config, self.dim, self.vocab_size = config, config.dim, vocab_size
        layer = dict(d_model=config.dim, nhead=config.num_heads, dim_feedforward=config.ff_dim, dropout=config.dropout,
                     activation="gelu", layer_norm_eps=config.layer_norm_eps, batch_first=True, norm_first=False)
        self.Encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer), num_layers=config.num_layers,
                                             enable_nested_tensor=False)
        self.Decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), num_layers=config.num_layers)
        self.Embedding = nn.Embedding(vocab_size + 1, config.dim, padding_idx=PAD)
        self.PositionalEncoding = PositionalEncoding(config.dim, dropout=config.dropout, max_len=1024)
        self.Linear = nn.Linear(config.dim, vocab_size)

    def encode(self, src):
        return self.Encoder(self.PositionalEncoding(self.Embedding(src) * math.sqrt(self.dim)))

    def decode(self, tgt, memory):
        x = self.PositionalEncoding(self.Embedding(tgt) * math.sqrt(self.dim))
        causal = torch.triu(torch.ones(tgt.size(1), tgt.size(1), dtype=torch.bool, device=tgt.device), diagonal=1)
        return self.Linear(self.Decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tgt == PAD))

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src))


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


class LegalTokens:
    """The decoding rules, carried over to GenClimb's sequences: continuations no training climb has.

    Every training target lists its holds by increasing placement id, alternates p and r tokens, has
    1-2 start and 1-2 finish holds, at most ``max_holds`` holds, and ends with EOS. So a hold must have
    a higher id than the last one, a role must follow each hold, a third start or finish is barred, and
    EOS needs a start and a finish. Like kilter.sampling.allowed_tokens, a hold or role is also barred
    when it would leave too few higher-id holds (or too few slots) to place a missing start or finish,
    so decoding with the rules always ends. ``__call__`` gives the mask for every position of a batch
    of decoder inputs (``<SOS>`` + target), as the transformer's LegalTokens does.
    """

    def __init__(self, vocab, max_holds, device):
        self.vocab, self.max_holds, self.device = vocab, max_holds, device
        self.higher = torch.arange(vocab.holds - 1, -1, -1, device=device)  # holds with a higher id than dense hold h
        roles = torch.zeros(len(vocab), dtype=torch.long, device=device) - 1
        for token, role in vocab.role_of_token.items():
            roles[token] = role
        self.roles = roles

    @torch.no_grad()
    def __call__(self, tgt):
        v, (batch, length) = self.vocab, tgt.shape
        is_hold = (tgt >= v.first_hold) & (tgt < v.first_hold + v.holds)
        dense = torch.where(is_hold, tgt - v.first_hold, -1)
        role = self.roles[tgt.clamp(max=len(v) - 1)]
        last = dense.cummax(1).values  # the highest (= last) hold id placed so far, -1 before any
        count = is_hold.long().cumsum(1)
        starts, finishes = (role == START).long().cumsum(1), (role == FINISH).long().cumsum(1)
        needed = (starts == 0).long() + (finishes == 0).long()
        allowed = torch.zeros(batch, length, len(v), dtype=torch.bool, device=tgt.device)
        expect_role = is_hold  # after a hold token comes its role
        # Hold step: a higher id than the last hold, a free slot, and enough higher holds left for what is missing.
        ids = torch.arange(v.holds, device=tgt.device)
        room = (self.higher[None, None, :] >= (needed - 1).clamp(min=0)[..., None]) & ((self.max_holds - count) >= needed.clamp(min=1))[..., None]
        holds = (ids[None, None, :] > last[..., None]) & room & (count < self.max_holds)[..., None]
        allowed[..., v.first_hold:v.first_hold + v.holds] = holds & ~expect_role[..., None]
        allowed[..., EOS] = ~expect_role & (needed == 0)
        # Role step: no third start or finish, and no role that leaves a missing start or finish unplaceable.
        later = torch.where(dense >= 0, self.higher[dense.clamp(min=0)], 0)
        spare = torch.minimum(later, self.max_holds - count)  # holds that can still be placed after this one
        for role_id, token in v.token_of_role.items():
            fills = ((role_id == START) & (starts == 0)) | ((role_id == FINISH) & (finishes == 0))
            ok = needed - fills.long() <= spare
            if role_id == START:
                ok &= starts < 2
            if role_id == FINISH:
                ok &= finishes < 2
            allowed[..., token] = expect_role & ok
        return allowed


def batches(rows, batch_size, generator):
    order = torch.randperm(len(rows), generator=generator).tolist()
    for start in range(0, len(order), batch_size):
        yield [rows[i] for i in order[start:start + batch_size]]


def collate(examples, device):
    """(source, target) pairs to padded ``src``, decoder input ``<SOS> + target`` and label ``target + <EOS>``."""
    src = torch.tensor([s for s, _ in examples], device=device)
    longest = max(len(t) for _, t in examples) + 1
    tgt = torch.full((len(examples), longest), PAD, dtype=torch.long)
    label = torch.full((len(examples), longest), PAD, dtype=torch.long)
    for i, (_, t) in enumerate(examples):
        tgt[i, :len(t) + 1] = torch.tensor([SOS, *t])
        label[i, :len(t) + 1] = torch.tensor([*t, EOS])
    return src, tgt.to(device), label.to(device)


@torch.no_grad()
def nats_per_climb(model, examples, device, legal=None, batch_size=512):
    """Mean over climbs of -log p(target + EOS | source), without and (with ``legal``) with the rules."""
    model.eval()
    total, ruled = 0.0, 0.0
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][1]))
    for start in range(0, len(order), batch_size):
        src, tgt, label = collate([examples[i] for i in order[start:start + batch_size]], device)
        logits = model(src, tgt).float()
        mask = label != PAD
        total += nn.functional.cross_entropy(logits[mask], label[mask], reduction="sum").item()
        if legal is not None:
            ruled_logits = logits.masked_fill(~legal(tgt), -torch.inf)
            ruled += nn.functional.cross_entropy(ruled_logits[mask], label[mask], reduction="sum").item()
    result = {"nll_per_climb": total / len(examples)}
    if legal is not None:
        result["nll_rules"] = ruled / len(examples)
    return result


def config_dict(config):
    return asdict(config)


def identity(config, seed, data, device):
    return run_identity("genclimb", {"model": asdict(config), "max_holds": data["max_holds"]}, seed, data, device,
                        [__file__], {"torch": torch.__version__})


def train(config, seed, data, device, run_dir, log):
    """GenClimb's training loop on this project's training rows; keeps the epoch with the best validation nats."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    vocab, examples = data["genclimb"](config)
    model = GenClimb(config, len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch = math.inf, 0
    for epoch in range(1, config.epochs + 1):
        started = time.time()
        model.train()
        losses = []
        for batch in batches(examples["train"], config.batch_size, generator):
            src, tgt, label = collate(batch, device)
            logits = model(src, tgt)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), label.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        validation = nats_per_climb(model, examples["validation"], device)["nll_per_climb"]
        log({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()), "validation_nll_per_climb": validation,
             "seconds": round(time.time() - started, 1)})
        if validation < best:
            best, best_epoch = validation, epoch
            torch.save({"model": model.state_dict(), "config": asdict(config), "seed": seed}, run_dir / "best.pt")
    return {"parameters": parameter_count(model), "best_epoch": best_epoch, "best_validation_nll_per_climb": best}


def load(run_dir, data, device):
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    config = GenClimbConfig(**state["config"])
    vocab, _ = data["genclimb"](config)
    model = GenClimb(config, len(vocab))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), vocab


class TRAINER:
    """What experiments/generators.py needs from this module."""
    sources = (__file__,)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(config_dict)

"""One transformer for Kilter, Tension and MoonBoard climbs (docs/multi_board.md), for experiments/multiboard.py.

**Data.** The Kilter rows are exactly ``null_rule_16``'s (experiments/generators.py's ``load_data``): same
tokens, conditions, splits and excluded duplicates. The other boards' rows come from
data/training/multiboard/ (data/multiboard.py). One combined hold vocabulary holds every board's holds,
the Kilter holds first and in their own order, so every Kilter token keeps its number and the Kilter
arrays are used unchanged. A hold's position is in inches over 200 (the Aurora unit; MoonBoard is
converted), so a distance means the same on every wall; the kickboard and screw-on flags are Kilter's
and 0 elsewhere. Canonical order is still role, then height, then left to right, within each board.

The new boards are split as Kilter's historical split is: a hash of the climb UUID with seed 42,
90/5/5, then training rows whose exact hold-and-role set is also held out on the same layout are
excluded. Rows without a grade (2) are dropped, and the rules of ``kilter.data.climb_problem`` apply.

**Model.** ``null_rule_16``'s transformer and recipe. Conditions are grade, angle/90 and a one-hot of
the board layout (Kilter first), through the same condition network; the hold embeddings and their
geometry network are shared across boards.

**Decoding rules.** kilter.sampling's rules, plus: only the climb's own layout's holds, and no foot
role on a MoonBoard. ``MultiLegal`` applies them per row, in the loss (``rule_loss``) and in scoring.
Scoring runs one layout at a time through kilter.experiment.evaluate_grades, unchanged, with the rules
fixed to that layout, so Kilter's numbers come from the same code as every Kilter result here.

**The convolution** (``conv_channels`` > 0): experiments/conv_transformer_model.py's body-sized
convolution, with one set of weights for every board. Each layout gets its own picture on a 4-inch
grid (Kilter's own lattice, so a Kilter climb's picture is exactly the Kilter-only model's): a hold's
cell is its position in inches over 4, rounded, from that layout's lowest and leftmost hold. Kilter and
Tension holds sit exactly on that grid; MoonBoard holds (7.87 in apart) are placed to the nearest cell,
off by at most 2 in, and no two holds of a layout share a cell. A kernel is the same physical size, 92 x
92 in, on every board, and a climb only sees its own layout's holds. The responses are computed at each
layout's own hold cells (``MultiGrid``'s slots), then placed at that layout's tokens; other layouts'
tokens get 0, and the rules forbid them anyway.
"""
from dataclasses import asdict, replace
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from conv_transformer_model import ROLES, SPECIALS, ConvClimbTransformer, ConvTransformerConfig, recipe
from generators import ROOT, run_identity
from kilter.data import EXCLUDED, FOOT, PAD, Board, ClimbDataset, Collator, climb_problem, split_for_uuid, v_grade
from kilter.experiment import LengthBucketSampler, evaluate_grades
from kilter.identity import file_sha256
from kilter.model import NULL_GRADE, ClimbTransformer, condition_width, parameter_count, weighted_token_loss
from kilter.sampling import LegalTokens

DATA = ROOT / "data" / "training" / "multiboard"
KILTER_VOCABULARY = ROOT / "data" / "training" / "hold_vocabulary.csv"
LAYOUTS = (("kilter", 1), ("tension", 9), ("tension", 10), ("tension", 11),
           ("moonboard", 2), ("moonboard", 3), ("moonboard", 4), ("moonboard", 5))
LAYOUT_NAMES = {("kilter", 1): "Kilter Original", ("tension", 9): "Tension Board 1", ("tension", 10): "Tension Board 2 Mirror",
                ("tension", 11): "Tension Board 2 Spray", ("moonboard", 2): "MoonBoard 2016", ("moonboard", 3): "MoonBoard 2024",
                ("moonboard", 4): "MoonBoard Masters 2017", ("moonboard", 5): "MoonBoard Masters 2019"}
INCHES = 200.0
FIRST_NEW_ID = 1_000_000
CELL_INCHES = 4.0


def layout_key(board, layout):
    return f"{board}_{layout}"


def combined_board(kilter_board):
    """Every board's holds as one kilter.data.Board, Kilter's first; and each hold's layout index."""
    with KILTER_VOCABULARY.open(newline="") as file:
        kilter = {int(r["hold_token"]): r for r in csv.DictReader(file)}
    rows = [{"id": h, "x": float(kilter[h]["raw_x"]) / INCHES, "y": float(kilter[h]["raw_y"]) / INCHES,
             "kickboard": int(kilter[h]["on_kickboard"]), "set": int(kilter[h]["set_id"])} for h in kilter_board.holds]
    layout_of = [0] * len(rows)
    ids = {}
    with (DATA / "holds.csv").open(newline="") as file:
        for record in csv.DictReader(file):
            key = (record["board"], int(record["layout_id"]))
            global_id = FIRST_NEW_ID + len(ids)
            ids[(key, int(record["hold_token"]))] = global_id
            rows.append({"id": global_id, "x": float(record["x_in"]) / INCHES, "y": float(record["y_in"]) / INCHES,
                         "kickboard": 0, "set": 1})
            layout_of.append(LAYOUTS.index(key))
    board = Board(rows)
    if board.holds[:len(kilter_board.holds)] != list(kilter_board.holds):
        raise ValueError("The Kilter holds must keep their dense indices")
    order = {h: i for i, h in enumerate(board.holds)}
    layouts = np.zeros(len(board.holds), dtype=np.int64)
    for row, layout in zip(rows, layout_of):
        layouts[order[row["id"]]] = layout
    return board, layouts, ids


def data_sha256():
    digest = hashlib.sha256()
    for path in (DATA / "climbs.jsonl.gz", DATA / "holds.csv", KILTER_VOCABULARY):
        digest.update(file_sha256(path).encode())
    return digest.hexdigest()


def load_data(kilter_data):
    """``kilter_data`` (generators.load_data) with the other boards' rows appended; adds ``layouts``."""
    arrays = kilter_data["arrays"]
    board, hold_layouts, ids = combined_board(kilter_data["board"])
    split_config = SimpleNamespace(split_seed=42, train_fraction=0.9, validation_fraction=0.05)
    tokens, offsets, conditions, ascents, uuids, row_ids, splits, layouts, signatures = [], [], [], [], [], [], [], [], []
    dropped = {}
    length = len(arrays["tokens"])
    with gzip.open(DATA / "climbs.jsonl.gz", "rt") as source:
        for line in source:
            row = json.loads(line)
            key = (row["board"], row["layout_id"])
            grade = v_grade(row["grade_hueco"])
            problem = "missing_grade" if grade is None else climb_problem(row["frames"], kilter_data["max_holds"])
            if problem:
                dropped[problem] = dropped.get(problem, 0) + 1
                continue
            sequence = board.encode([(ids[(key, h["hold_token"])], h["hold_use_type"]) for h in row["frames"][0]])
            tokens.extend(sequence)
            length += len(sequence)
            offsets.append(length)
            conditions.append((grade, row["angle"] / 90.0))
            ascents.append(max(1, int(row["ascensionist_count"])))
            uuids.append(row["climb_uuid"])
            row_ids.append(f"{layout_key(*key)}:{row['climb_angle_id']}")
            splits.append(split_for_uuid(row["climb_uuid"], split_config))
            layouts.append(LAYOUTS.index(key))
            signatures.append(f"{layout_key(*key)}:" + hashlib.sha1(np.asarray(sorted(sequence), dtype=np.int32).tobytes()).hexdigest()[:16])
    splits, signatures = np.asarray(splits, dtype=np.uint8), np.asarray(signatures)
    leaked = (splits == 0) & np.isin(signatures, list(set(signatures[splits != 0])))
    splits[leaked] = EXCLUDED
    all_layouts = np.concatenate([np.zeros(len(arrays["splits"]), dtype=np.int64), np.asarray(layouts, dtype=np.int64)])
    one_hot = np.eye(len(LAYOUTS), dtype=np.float32)[all_layouts]
    base = np.concatenate([arrays["conditions"][:, :2], np.asarray(conditions, dtype=np.float32)])
    combined = {
        "tokens": np.concatenate([arrays["tokens"], np.asarray(tokens, dtype=np.int32)]),
        "offsets": np.concatenate([arrays["offsets"], np.asarray(offsets, dtype=np.int64)]),
        "conditions": np.concatenate([base, one_hot], axis=1).astype(np.float32),
        "ascents": np.concatenate([arrays["ascents"], np.asarray(ascents, dtype=np.int32)]),
        "uuids": np.concatenate([arrays["uuids"], np.asarray(uuids)]),
        "row_ids": np.concatenate([arrays["row_ids"], np.asarray(row_ids)]),
        "splits": np.concatenate([arrays["splits"], splits]),
        "layouts": all_layouts,
    }
    counts = {layout_key(*key): {name: int(((combined["layouts"] == i) & (combined["splits"] == s)).sum())
                                 for s, name in ((0, "train"), (1, "validation"), (2, "test"), (EXCLUDED, "excluded"))}
              for i, key in enumerate(LAYOUTS)}
    return {**kilter_data, "arrays": combined, "board": board, "hold_layouts": hold_layouts,
            "multiboard": {"sha256": data_sha256(), "dropped": dropped, "rows": counts, "excluded_as_leaked": int(leaked.sum())}}


class MultiLegal:
    """kilter.sampling.LegalTokens, limited to each row's own layout's holds and, on a MoonBoard, to roles other than foot."""

    def __init__(self, board, hold_layouts, max_holds, device):
        self.base = LegalTokens(board, max_holds, device)
        allowed = np.ones((len(LAYOUTS), board.vocab_size), dtype=bool)
        token_layout = np.repeat(hold_layouts, 4)
        token_role = np.tile(np.arange(4), len(hold_layouts))
        for i, (board_name, _) in enumerate(LAYOUTS):
            ok = token_layout == i
            if board_name == "moonboard":
                ok &= token_role != FOOT
            allowed[i, 4:] = ok
        self.allowed = torch.as_tensor(allowed, device=device)

    @torch.no_grad()
    def __call__(self, tokens, layouts):
        return self.base(tokens) & self.allowed[layouts][:, None, :]

    def fixed(self, layout):
        """A callable(tokens) for one layout, as kilter.experiment.evaluate expects."""
        return lambda tokens: self(tokens, torch.full((len(tokens),), layout, dtype=torch.long, device=tokens.device))


class MultiBoardTransformer(ClimbTransformer):
    """ClimbTransformer whose conditions end with a one-hot of the board layout."""

    def __init__(self, config, hold_features, max_len):
        super().__init__(config, hold_features, max_len)
        d = config.d_model
        self.condition = nn.Sequential(nn.Linear(condition_width(config) + len(LAYOUTS), d), nn.GELU(), nn.Linear(d, d))
        self.condition.apply(self._initialize)

    def forward(self, tokens, conditions, output_mask=None):
        if conditions.shape[1] != 2 + len(LAYOUTS):
            raise ValueError("Conditions must be (grade, angle/90, layout one-hot)")
        return super().forward(tokens, conditions, output_mask)


class MultiGrid:
    """Each hold's cell on its own layout's 4-inch grid, and its slot (index among its layout's holds, in board order)."""

    def __init__(self, board, hold_layouts):
        inches = np.stack([np.asarray(board.y, dtype=np.float64), np.asarray(board.x, dtype=np.float64)], axis=1) * INCHES
        self.hold_layouts = np.asarray(hold_layouts)
        self.n_layouts = len(LAYOUTS)
        self.row = np.zeros(len(inches), dtype=np.int64)
        self.column = np.zeros(len(inches), dtype=np.int64)
        self.slot = np.zeros(len(inches), dtype=np.int64)
        self.holds = []                                              # per layout, its holds' dense indices
        for i in range(self.n_layouts):
            holds = np.flatnonzero(self.hold_layouts == i)
            cells = np.round((inches[holds] - inches[holds].min(0)) / CELL_INCHES).astype(np.int64)
            if len({tuple(c) for c in cells}) != len(holds):
                raise ValueError(f"Two holds of {layout_key(*LAYOUTS[i])} share a cell")
            self.row[holds], self.column[holds] = cells[:, 0], cells[:, 1]
            self.slot[holds] = np.arange(len(holds))
            self.holds.append(holds)
        self.slots = max(len(h) for h in self.holds)

    def kernel_index(self, kernel):
        """[vocabulary, slots] -> index into the flattened [roles, kernel * kernel + 1] weight of each token's hold seen
        from each slot of the same layout; the zero column (``kernel**2``) outside the kernel, past the layout's
        holds, and for special tokens.
        """
        k, size = kernel // 2, kernel * kernel + 1
        n_holds = len(self.row)
        index = np.full((SPECIALS + ROLES * n_holds, self.slots), kernel * kernel, dtype=np.int64)
        for holds in self.holds:
            dr = self.row[holds][:, None] - self.row[holds][None, :] + k
            dc = self.column[holds][:, None] - self.column[holds][None, :] + k
            inside = (dr >= 0) & (dr < kernel) & (dc >= 0) & (dc < kernel)
            offsets = np.where(inside, dr * kernel + dc, kernel * kernel)   # [p, q] for this layout
            for role in range(ROLES):
                index[SPECIALS + ROLES * holds + role, :len(holds)] = role * size + offsets
        return index

    def slot_tokens(self):
        """[layouts, slots * roles] -> the token of (slot, role) on that layout; past a layout's holds, a distinct
        column after the vocabulary, which is dropped."""
        vocabulary = SPECIALS + ROLES * len(self.row)
        out = vocabulary + np.arange(self.slots * ROLES)[None, :].repeat(self.n_layouts, 0)
        for i, holds in enumerate(self.holds):
            out[i, :len(holds) * ROLES] = (SPECIALS + ROLES * holds[:, None] + np.arange(ROLES)).ravel()
        return out


class MultiBodyConvolution(nn.Module):
    """conv_transformer_model.BodyConvolution over each climb's own layout, with weights shared by every layout.

    The parameters are BodyConvolution's. Instead of a [vocabulary, holds * channels] table of stamps, each
    token's stamp is gathered from the weight through ``MultiGrid.kernel_index``, which keeps memory to the
    slots of one layout.
    """

    def __init__(self, grid, channels, kernel, d_model, dropout):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("The kernel needs an odd side to center on a cell")
        self.channels, self.kernel = channels, kernel
        self.register_buffer("index", torch.as_tensor(grid.kernel_index(kernel)), persistent=False)
        self.register_buffer("slot_tokens", torch.as_tensor(grid.slot_tokens()), persistent=False)
        self.vocabulary, self.slots = self.index.shape
        self.weight = nn.Parameter(torch.randn(channels, ROLES, kernel * kernel) * 0.1)
        self.bias = nn.Parameter(torch.zeros(channels))
        self.readout = nn.Linear(d_model, ROLES * channels)
        nn.init.normal_(self.readout.weight, std=0.02)
        nn.init.zeros_(self.readout.bias)
        self.dropout = nn.Dropout(dropout)

    def responses(self, tokens):
        """[batch, length, slots, channels]: the convolution at every slot of the climb's layout, for each prefix."""
        padded = torch.cat([self.weight, self.weight.new_zeros(self.channels, ROLES, 1)], dim=2)
        table = padded.reshape(self.channels, -1).T                    # [roles * (kernel**2 + 1), channels]
        return F.embedding(self.index[tokens], table).cumsum(1) + self.bias

    def forward(self, tokens, hidden, layouts, output_mask=None):
        responses = self.responses(tokens)
        layouts = layouts[:, None].expand(tokens.shape)
        if output_mask is not None:
            responses, layouts = responses[output_mask], layouts[output_mask]
        else:
            responses, layouts, hidden = responses.flatten(0, 1), layouts.flatten(), hidden.flatten(0, 1)
        features = self.dropout(F.gelu(responses))                      # [n, slots, channels]
        readout = self.readout(hidden).view(-1, ROLES, self.channels)
        local = torch.einsum("nqc,nrc->nqr", features, readout).flatten(1)
        logits = local.new_zeros(len(local), self.vocabulary + self.slots * ROLES)
        logits = logits.scatter(1, self.slot_tokens[layouts], local)[:, :self.vocabulary]
        return logits if output_mask is not None else logits.view(*tokens.shape, -1)


class MultiBoardConvTransformer(ConvClimbTransformer):
    """MultiBoardTransformer plus ``MultiBodyConvolution``'s logits."""

    def __init__(self, config, hold_features, max_len, grid):
        super().__init__(replace(config, conv_channels=0), hold_features, max_len, None)
        self.config = config
        d = config.d_model
        self.condition = nn.Sequential(nn.Linear(condition_width(config) + len(LAYOUTS), d), nn.GELU(), nn.Linear(d, d))
        self.condition.apply(self._initialize)
        self.body = MultiBodyConvolution(grid, config.conv_channels, config.kernel, d, config.dropout)

    def forward(self, tokens, conditions, output_mask=None):
        if conditions.shape[1] != 2 + len(LAYOUTS):
            raise ValueError("Conditions must be (grade, angle/90, layout one-hot)")
        x, table = self.hidden(tokens, conditions)
        selected = x[output_mask] if output_mask is not None else x
        logits = selected @ table.T + self.output_bias
        return logits + self.body(tokens, selected, layouts_of(conditions), output_mask)


def layouts_of(conditions):
    return conditions[:, 2:].argmax(1)


def score(model, data, split_id, device, legal, p_null_grade):
    """kilter.experiment.evaluate_grades on each layout's rows of ``split_id`` alone, with that layout's rules."""
    arrays = data["arrays"]
    out = {}
    for i, key in enumerate(LAYOUTS):
        rows = (arrays["layouts"] == i) & (arrays["splits"] == split_id)
        if rows.any():
            subset = {**arrays, "splits": np.where(rows, split_id, 254).astype(np.uint8)}
            out[layout_key(*key)] = {"rows": int(rows.sum()),
                                     **evaluate_grades(model, subset, split_id, device, p_null_grade, legal=legal.fixed(i))}
    return out


def build(config, data):
    features = data["board"].features(data["config"].model.coordinate_frequencies)
    if config.conv_channels:
        return MultiBoardConvTransformer(config, features, data["max_holds"] + 2, MultiGrid(data["board"], data["hold_layouts"]))
    return MultiBoardTransformer(config, features, data["max_holds"] + 2)


def identity(config, seed, data, device):
    train = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        train.pop(key)
    return run_identity("multiboard", {"model": asdict(config), "train": train, "multiboard_data_sha256": data["multiboard"]["sha256"],
                                       "layouts": [layout_key(*k) for k in LAYOUTS],
                                       "coordinate_frequencies": data["config"].model.coordinate_frequencies},
                        seed, data, device, [__file__], {"torch": torch.__version__})


def train(config, seed, data, device, run_dir, log):
    """conv_transformer_model.train's loop (kilter.experiment.train's), with per-row layout rules.

    The checkpoint and early stopping follow Kilter validation selection_nll_rules, the primary score.
    """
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
        kilter = (arrays["layouts"] == 0) & (arrays["splits"] == 1)
        validation = evaluate_grades(model, {**arrays, "splits": np.where(kilter, 1, 254).astype(np.uint8)}, 1, device,
                                     t.p_null_grade, legal=legal.fixed(0))
        score_ = validation["selection_nll_rules"]
        log({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()), "validation_selection_nll_rules": score_,
             "learning_rate": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - started, 1)})
        if score_ < best:
            best, best_epoch, stale = score_, epoch, 0
            torch.save({"model": model.state_dict(), "config": asdict(config), "seed": seed}, run_dir / "best.pt")
        else:
            stale += 1
            if stale >= t.patience:
                break
    return {"parameters": parameter_count(model), "best_epoch": best_epoch, "epochs_completed": epoch,
            "best_kilter_validation_selection_nll_rules": best}


def load(run_dir, data, device):
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    model = build(ConvTransformerConfig(**state["config"]), data)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class TRAINER:
    sources = (__file__,)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(asdict)

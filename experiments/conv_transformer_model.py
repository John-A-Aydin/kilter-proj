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
from kilter.data import BOS, EOS, PAD, SEP, ClimbDataset, Collator
from kilter.experiment import LengthBucketSampler, evaluate_grades
from kilter.model import (NULL_GRADE, ClimbTransformer, condition_features, parameter_count,
                          weighted_token_loss)
from kilter.sampling import LegalTokens

ROLES = 4
SPECIALS = 4
CELL_INCHES = 4.0
META_DIM = 10
BOARD_FEATURE_MULTIPLIER = ROLES + 4  # per-role occupied mean (4) + overall occupied (mean, max) + empty (mean, max)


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


def _raw_basis_blocks(dx, dy, half_span):
    """Multi-scale L-R symmetric (even) and antisymmetric (odd) 2D Gaussian RBFs over metric (dx, dy) in inches."""
    s = half_span / 46.0
    scales = (
        (5.5 * s, (0.0, 7.0 * s, 14.0 * s), (-14.0 * s, -7.0 * s, 0.0, 7.0 * s, 14.0 * s)),
        (11.0 * s, (0.0, 16.0 * s, 30.0 * s), (-30.0 * s, -15.0 * s, 0.0, 15.0 * s, 30.0 * s)),
        (17.0 * s, (0.0, 24.0 * s, 42.0 * s), (-42.0 * s, -22.0 * s, 0.0, 22.0 * s, 42.0 * s)),
    )
    cols_sym, cols_anti = [], []
    for sigma, cxs, cys in scales:
        inv2 = 1.0 / (2.0 * sigma * sigma)
        for cx in cxs:
            for cy in cys:
                g_pos = np.exp(-((dx - cx) ** 2 + (dy - cy) ** 2) * inv2)
                if cx == 0.0:
                    cols_sym.append(g_pos)
                else:
                    g_neg = np.exp(-((-dx - cx) ** 2 + (dy - cy) ** 2) * inv2)
                    cols_sym.append(0.5 * (g_pos + g_neg))
                    cols_anti.append(0.5 * (g_pos - g_neg))
    b_sym = np.stack(cols_sym, axis=-1)
    b_anti = np.stack(cols_anti, axis=-1) if cols_anti else np.zeros((len(dx), 0), dtype=np.float64)
    d_inf = np.maximum(np.abs(dx), np.abs(dy)) / max(half_span, 1e-6)
    taper = np.where(d_inf <= 0.90, 1.0, np.where(d_inf >= 1.0, 0.0, 0.5 * (1.0 + np.cos(np.pi * (d_inf - 0.90) / 0.10))))
    return b_sym * taper[:, None], b_anti * taper[:, None]


def spatial_whitening(half_span):
    """Fixed SVD-whitening transforms per L-R symmetry sector over [-half_span, half_span]^2."""
    u = np.linspace(-half_span, half_span, 65)
    gx, gy = np.meshgrid(u, u, indexing="xy")
    bs, ba = _raw_basis_blocks(gx.ravel(), gy.ravel(), half_span)

    def ortho(block):
        if block.shape[1] == 0:
            return np.zeros((0, 0), dtype=np.float64)
        _, svals, vt = np.linalg.svd(block / np.sqrt(len(block)), full_matrices=False)
        keep = svals > svals[0] * 0.015
        return vt[keep].T / svals[keep]

    return ortho(bs), ortho(ba)


def evaluate_spatial_basis(dx, dy, half_span, transforms=None):
    """Evaluate whitened (L-R symmetric, L-R antisymmetric) continuous spatial basis at metric (dx, dy)."""
    t_sym, t_anti = spatial_whitening(half_span) if transforms is None else transforms
    bs, ba = _raw_basis_blocks(np.asarray(dx, dtype=np.float64), np.asarray(dy, dtype=np.float64), half_span)
    return (bs @ t_sym).astype(np.float32), (ba @ t_anti).astype(np.float32)


def build_metric_geometry(x_in, y_in, kickboard, screw_on, layout_holds, kernel, cell_inches=CELL_INCHES):
    """Deduplicated continuous-metric offset basis, token/slot lookup buffers, and per-hold boundary metadata.

    Shared by single-board ``BoardGrid`` and multi-board ``MultiGrid``. Eliminates checkerboard dead cells,
    explicitly excludes self-pairs (p == q), avoids coordinate quantization across boards, and captures
    each hold's wall-edge margins and local neighbor density.
    """
    half_span = ((kernel - 1) // 2 + 0.5) * cell_inches
    n_holds = len(x_in)
    n_layouts = len(layout_holds)
    slots = max(len(h) for h in layout_holds)
    vocabulary = SPECIALS + ROLES * n_holds

    pair_records = []
    pair_coords = []
    hold_meta = np.zeros((n_holds + 1, META_DIM), dtype=np.float32)
    slot_meta = np.zeros((n_layouts, slots, META_DIM), dtype=np.float32)
    slot_mask = np.zeros((n_layouts, slots), dtype=bool)
    slot_tokens = vocabulary + np.arange(slots * ROLES, dtype=np.int64)[None, :].repeat(n_layouts, 0)
    hold_slot = np.zeros(vocabulary, dtype=np.int64)

    for layout_id, holds in enumerate(layout_holds):
        holds = np.asarray(holds, dtype=np.int64)
        n_layout = len(holds)
        hx, hy = x_in[holds], y_in[holds]
        dx = hx[:, None] - hx[None, :]
        dy = hy[:, None] - hy[None, :]
        inside = (np.abs(dx) <= half_span + 1e-4) & (np.abs(dy) <= half_span + 1e-4)
        np.fill_diagonal(inside, False)
        p_idx, q_idx = np.nonzero(inside)
        pair_records.append((holds[p_idx], np.arange(n_layout)[q_idx]))
        pair_coords.append(np.stack([np.round(dx[p_idx, q_idx], 3), np.round(dy[p_idx, q_idx], 3)], axis=1))

        # Per-layout bounding-box margins & neighbor coverage (shift-invariant across coordinate origins).
        min_x, max_x = float(hx.min()), float(hx.max())
        min_y, max_y = float(hy.min()), float(hy.max())
        width, height = max(max_x - min_x, 1.0), max(max_y - min_y, 1.0)
        x_norm = (hx - min_x) / width
        y_norm = (hy - min_y) / height
        center_off = np.abs(2.0 * x_norm - 1.0)
        edge_x = np.clip(np.minimum(hx - min_x, max_x - hx) / half_span, 0.0, 1.0)
        edge_bottom = np.clip((hy - min_y) / half_span, 0.0, 1.0)
        edge_top = np.clip((max_y - hy) / half_span, 0.0, 1.0)
        clip_w = np.maximum(0.0, np.minimum(hx + half_span, max_x) - np.maximum(hx - half_span, min_x))
        clip_h = np.maximum(0.0, np.minimum(hy + half_span, max_y) - np.maximum(hy - half_span, min_y))
        box_coverage = (clip_w * clip_h) / max((2.0 * half_span) ** 2, 1.0)
        neighbor_counts = inside.sum(axis=0).astype(np.float64)
        neighbor_density = neighbor_counts / max(float(neighbor_counts.max()), 1.0)
        meta = np.stack([
            x_norm, y_norm, center_off, edge_x, edge_bottom, edge_top,
            box_coverage, neighbor_density, kickboard[holds], screw_on[holds],
        ], axis=1).astype(np.float32)
        hold_meta[holds] = meta
        slot_meta[layout_id, :n_layout] = meta
        slot_mask[layout_id, :n_layout] = True
        slot_tokens[layout_id, :n_layout * ROLES] = (SPECIALS + ROLES * holds[:, None] + np.arange(ROLES)).ravel()
        for slot_idx, h in enumerate(holds):
            hold_slot[SPECIALS + ROLES * h:SPECIALS + ROLES * (h + 1)] = slot_idx

    all_coords = np.concatenate(pair_coords, axis=0) if pair_coords else np.zeros((0, 2), dtype=np.float64)
    if len(all_coords):
        unique_offsets, inverse = np.unique(all_coords, axis=0, return_inverse=True)
    else:
        unique_offsets, inverse = np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.int64)
    n_unique = len(unique_offsets)
    index = np.full((vocabulary, slots), ROLES * n_unique, dtype=np.int32)
    pos = 0
    for p_holds, q_slots in pair_records:
        count = len(p_holds)
        if count:
            uids = inverse[pos:pos + count]
            for role in range(ROLES):
                index[SPECIALS + ROLES * p_holds + role, q_slots] = role * n_unique + uids
            pos += count

    basis_sym, basis_anti = evaluate_spatial_basis(unique_offsets[:, 0], unique_offsets[:, 1], half_span)
    return {
        "basis_sym": basis_sym,
        "basis_anti": basis_anti,
        "unique_offsets": unique_offsets.astype(np.float32),
        "index": index,
        "slot_tokens": slot_tokens,
        "slot_mask": slot_mask,
        "slot_meta": slot_meta,
        "hold_meta": hold_meta,
        "hold_slot": hold_slot,
        "half_span": float(half_span),
    }


def angle_features(angle):
    """Normalized wall angle/90 with sinusoidal features, matching ``condition_features``'s angle encoding."""
    scaled = angle.unsqueeze(-1) * (torch.pi * 2.0 ** torch.arange(4, device=angle.device, dtype=angle.dtype))
    return torch.cat([angle.unsqueeze(-1), scaled.sin(), scaled.cos()], dim=-1)


class BoardGrid:
    """Each hold's (row, column) cell on the board lattice: 38 rows (bottom first) by 35 columns."""

    def __init__(self, board):
        self.row, self.rows = lattice(np.asarray(board.y, dtype=np.float64))
        self.column, self.columns = lattice(np.asarray(board.x, dtype=np.float64))
        cells = self.row * self.columns + self.column
        if len(np.unique(cells)) != len(cells):
            raise ValueError("Two holds share a lattice cell")
        self.x_in = self.column.astype(np.float64) * CELL_INCHES
        self.y_in = self.row.astype(np.float64) * CELL_INCHES
        self.kickboard = np.asarray(board.kickboard, dtype=np.float32)
        self.screw_on = np.asarray(board.screw_on, dtype=np.float32)
        self.holds = [np.arange(len(self.row), dtype=np.int64)]
        self.slots = len(self.row)
        self.slot = np.arange(self.slots, dtype=np.int64)

    def offsets(self, kernel):
        """[source hold p, target hold q] -> flat kernel index of p seen from q, or kernel**2 when p is outside it."""
        k = kernel // 2
        dr = self.row[:, None] - self.row[None, :] + k
        dc = self.column[:, None] - self.column[None, :] + k
        inside = (dr >= 0) & (dr < kernel) & (dc >= 0) & (dc < kernel)
        return np.where(inside, dr * kernel + dc, kernel * kernel)

    def metric_geometry(self, kernel):
        return build_metric_geometry(self.x_in, self.y_in, self.kickboard, self.screw_on, self.holds, kernel)

    def picture(self, tokens):
        """The 4 x rows x columns board picture of hold tokens: 1 at each used hold's cell in its role's channel."""
        image = np.zeros((ROLES, self.rows, self.columns), dtype=np.float32)
        for t in tokens:
            if t >= SPECIALS:
                hold, role = divmod(int(t) - SPECIALS, ROLES)
                image[role, self.row[hold], self.column[hold]] = 1.0
        return image


class BodyConvolution(nn.Module):
    """Continuous metric body-sized convolutions with L-R symmetry factorization, boundary/angle conditioning,
    nonlinear post-accumulation cell mixing, EOS scoring, and causal Transformer feedback.
    """

    def __init__(self, grid, channels, kernel, d_model, dropout, multi_layout=False):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("The kernel needs an odd side to center on a cell")
        self.channels, self.kernel = channels, kernel
        self.multi_layout = multi_layout
        geom = grid.metric_geometry(kernel)
        self.register_buffer("basis_sym", torch.as_tensor(geom["basis_sym"]), persistent=False)
        self.register_buffer("basis_anti", torch.as_tensor(geom["basis_anti"]), persistent=False)
        self.register_buffer("unique_offsets", torch.as_tensor(geom["unique_offsets"]), persistent=False)
        self.register_buffer("index", torch.as_tensor(geom["index"]), persistent=False)
        self.register_buffer("slot_tokens", torch.as_tensor(geom["slot_tokens"]), persistent=False)
        self.register_buffer("slot_mask", torch.as_tensor(geom["slot_mask"]), persistent=False)
        self.register_buffer("slot_meta", torch.as_tensor(geom["slot_meta"]), persistent=False)
        self.register_buffer("hold_meta", torch.as_tensor(geom["hold_meta"]), persistent=False)
        self.register_buffer("hold_slot", torch.as_tensor(geom["hold_slot"]), persistent=False)

        self.vocabulary, self.slots = self.index.shape
        self.n_holds = (self.vocabulary - SPECIALS) // ROLES
        self.n_unique = self.basis_sym.shape[0]
        k_sym, k_anti = self.basis_sym.shape[1], self.basis_anti.shape[1]

        if channels == 1 or k_anti == 0:
            self.n_sym, self.n_anti = channels, 0
            self.weight_sym = nn.Parameter(torch.randn(k_sym, ROLES * channels) * (0.03 / math.sqrt(max(1, k_sym))))
            self.weight_anti = nn.Parameter(torch.zeros(k_anti, 0))
        else:
            self.n_sym = max(1, channels - max(1, channels // 4))
            self.n_anti = channels - self.n_sym
            self.weight_sym = nn.Parameter(torch.randn(k_sym, ROLES * self.n_sym) * (0.03 / math.sqrt(max(1, k_sym))))
            self.weight_anti = nn.Parameter(torch.randn(k_anti, ROLES * self.n_anti) * (0.03 / math.sqrt(max(1, k_anti))))

        self.meta_proj = nn.Linear(META_DIM, channels)
        nn.init.normal_(self.meta_proj.weight, std=0.02)
        nn.init.zeros_(self.meta_proj.bias)

        self.angle_film = nn.Linear(9, 2 * channels)
        nn.init.zeros_(self.angle_film.weight)
        nn.init.zeros_(self.angle_film.bias)

        self.cell_norm = nn.LayerNorm(channels)
        self.cell_mlp = nn.Sequential(
            nn.Linear(2 * channels, 2 * channels),
            nn.GELU(),
            nn.Linear(2 * channels, channels),
        )
        for mod in self.cell_mlp:
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, std=0.02)
                nn.init.zeros_(mod.bias)

        self.readout = nn.Linear(d_model, ROLES * channels)
        nn.init.normal_(self.readout.weight, std=0.02)
        nn.init.zeros_(self.readout.bias)

        self.eos_readout = nn.Linear(d_model, 2 * channels)
        nn.init.normal_(self.eos_readout.weight, std=0.02)
        nn.init.zeros_(self.eos_readout.bias)

        self.feedback_norm = nn.LayerNorm(channels)
        self.feedback_proj = nn.Linear(channels, d_model)
        nn.init.normal_(self.feedback_proj.weight, std=0.02)
        nn.init.zeros_(self.feedback_proj.bias)

        self.dropout = nn.Dropout(dropout)
        self._table_cache = None
        self._stamp_cache = None

    @property
    def board_feature_width(self):
        return BOARD_FEATURE_MULTIPLIER * self.channels

    def _cache_key(self):
        return (
            (self.weight_sym._version, self.weight_sym.data_ptr(), self.weight_sym.device),
            (self.weight_anti._version, self.weight_anti.data_ptr(), self.weight_anti.device),
        )

    def kernel_table(self):
        """[ROLES * n_unique + 1, channels]: active spatial weights per (role, metric offset), plus trailing zero row."""
        key = self._cache_key()
        if not torch.is_grad_enabled() and self._table_cache is not None and self._table_cache[0] == key:
            return self._table_cache[1]
        sym = (self.basis_sym @ self.weight_sym).view(self.n_unique, ROLES, self.n_sym)
        if self.n_anti > 0:
            anti = (self.basis_anti @ self.weight_anti).view(self.n_unique, ROLES, self.n_anti)
            active = torch.cat([sym, anti], dim=-1)                       # [U, ROLES, C]
        else:
            active = sym
        table = torch.cat([active.transpose(0, 1).reshape(ROLES * self.n_unique, self.channels),
                           active.new_zeros(1, self.channels)], dim=0)
        if not torch.is_grad_enabled():
            self._table_cache = (key, table)
        return table

    def stamps(self):
        """[vocabulary, slots * channels]: materialized stamp table for compatibility and inspection."""
        key = self._cache_key()
        if not torch.is_grad_enabled() and self._stamp_cache is not None and self._stamp_cache[0] == key:
            return self._stamp_cache[1]
        table = F.embedding(self.index.long(), self.kernel_table()).reshape(self.vocabulary, self.slots * self.channels)
        if not torch.is_grad_enabled():
            self._stamp_cache = (key, table)
        return table

    def raw_responses(self, tokens):
        """[batch, length, slots, channels]: prefix sums of placed-hold stamps without per-hold bias."""
        return F.embedding(self.index[tokens].long(), self.kernel_table()).cumsum(1)

    def last_raw_responses(self, tokens, tok_indices=None):
        """[batch, slots, channels]: sum of stamps across the whole sequence without CumSum."""
        idx = self.index[tokens] if tok_indices is None else tok_indices
        return F.embedding(idx.long(), self.kernel_table()).sum(1)

    def _apply_meta(self, raw, layouts=None):
        bias = self.meta_proj(self.slot_meta)                              # [n_layouts, slots, C]
        if raw.ndim == 4:
            if layouts is None:
                return raw + bias[0]
            return raw + bias[layouts][:, None]
        if layouts is None:
            return raw + bias[0]
        return raw + bias[layouts]

    def responses(self, tokens, layouts=None):
        """[batch, length, slots, channels]: raw spatial responses plus hold/edge baseline bias."""
        return self._apply_meta(self.raw_responses(tokens), layouts)

    def pair_responses(self, tokens, tok_indices=None):
        """[batch, length, channels]: causal local spatial response at each token's own hold without CumSum."""
        length = tokens.shape[1]
        idx = self.index[tokens] if tok_indices is None else tok_indices  # [B, L, slots]
        target_slots = self.hold_slot[tokens]                              # [B, L]
        pair_ids = idx.gather(2, target_slots[:, None, :].expand(-1, length, -1))
        vecs = F.embedding(pair_ids.long(), self.kernel_table())           # [B, L, L, C]
        pos = torch.arange(length, device=tokens.device)
        causal = (pos[:, None] <= pos[None, :]).to(vecs.dtype)[None, :, :, None]
        local = (vecs * causal).sum(1)
        tok_holds = ((tokens - SPECIALS) // ROLES).clamp(min=0).masked_fill(tokens < SPECIALS, self.n_holds)
        return (local + self.meta_proj(self.hold_meta[tok_holds])) * (tokens >= SPECIALS).unsqueeze(-1).to(local.dtype)

    def token_feedback(self, tokens, responses=None, layouts=None, tok_indices=None):
        """[batch, length, d_model]: strictly causal spatial neighborhood context at each hold token."""
        is_hold = (tokens >= SPECIALS).unsqueeze(-1)
        if responses is None:
            local = self.pair_responses(tokens, tok_indices=tok_indices)
        else:
            slots = self.hold_slot[tokens]
            local = responses.gather(2, slots[:, :, None, None].expand(-1, -1, 1, self.channels)).squeeze(2)
            local = local * is_hold.to(local.dtype)
        return self.feedback_proj(self.feedback_norm(local)) * is_hold.to(local.dtype)

    def cell_features(self, resp, conditions=None, layouts=None):
        """[*, slots, channels]: angle-conditioned, length-normalized, saturated, nonlinear spatial detectors."""
        h = resp
        if conditions is not None:
            af = angle_features(conditions[:, 1].to(h.dtype))
            gamma, beta = self.angle_film(af).unsqueeze(1).chunk(2, dim=-1)
            h = h * (1.0 + gamma) + beta
        base = F.gelu(h)
        mixed = self.cell_mlp(torch.cat([self.cell_norm(h), torch.tanh(h)], dim=-1))
        features = base + mixed
        if self.multi_layout and layouts is not None:
            features = features * self.slot_mask[layouts].unsqueeze(-1).to(features.dtype)
        return self.dropout(features)

    def _eos_logits(self, features, hidden, layouts=None):
        if self.multi_layout and layouts is not None:
            mask = self.slot_mask[layouts]
            counts = mask.sum(1, keepdim=True).clamp(min=1).to(features.dtype)
            mean_feat = (features * mask.unsqueeze(-1).to(features.dtype)).sum(1) / counts
            max_feat = features.masked_fill(~mask.unsqueeze(-1), -1e4).amax(1)
        else:
            mean_feat = features.mean(1)
            max_feat = features.amax(1)
        pooled = torch.cat([mean_feat, max_feat], dim=-1)                 # [n, 2 * C]
        eos_vec = self.eos_readout(hidden)                                 # [n, 2 * C]
        return (pooled * eos_vec).sum(-1)

    def _score_flat(self, resp, hidden, conditions=None, layouts=None):
        if not torch.jit.is_tracing() and hidden.shape[0] == 0:
            return hidden.new_zeros(0, self.vocabulary)
        features = self.cell_features(resp, conditions, layouts)           # [n, slots, C]
        readout = self.readout(hidden).unflatten(-1, (ROLES, self.channels))
        local = torch.einsum("nqc,nrc->nqr", features, readout).flatten(1)
        eos_logit = self._eos_logits(features, hidden, layouts)
        if self.multi_layout and layouts is not None:
            logits = local.new_zeros(len(local), self.vocabulary + self.slots * ROLES)
            logits = logits.scatter(1, self.slot_tokens[layouts], local)[:, :self.vocabulary]
        else:
            logits = F.pad(local, (SPECIALS, 0))
        special_eos = F.pad(eos_logit.unsqueeze(1), (EOS, self.vocabulary - EOS - 1))
        return logits + special_eos

    def forward(self, tokens, hidden, conditions=None, layouts=None, output_mask=None, responses=None):
        resp = self.responses(tokens, layouts) if responses is None else responses
        if output_mask is not None:
            resp = resp[output_mask]
            flat_hidden = hidden[output_mask] if hidden.ndim == 3 else hidden
            flat_cond = conditions.unsqueeze(1).expand(*tokens.shape, -1)[output_mask] if conditions is not None else None
            flat_layouts = layouts.unsqueeze(1).expand(*tokens.shape)[output_mask] if layouts is not None else None
            return self._score_flat(resp, flat_hidden, flat_cond, flat_layouts)
        if hidden.ndim == 2:
            # Compatibility if caller passed [B*L, d_model] without mask.
            flat_hidden = hidden
            flat_cond = conditions.unsqueeze(1).expand(*tokens.shape, -1).flatten(0, 1) if conditions is not None else None
            flat_layouts = layouts.unsqueeze(1).expand(*tokens.shape).flatten() if layouts is not None else None
            return self._score_flat(resp.flatten(0, 1), flat_hidden, flat_cond, flat_layouts)
        batch, length = tokens.shape
        flat_cond = conditions.unsqueeze(1).expand(batch, length, -1).flatten(0, 1) if conditions is not None else None
        flat_layouts = layouts.unsqueeze(1).expand(batch, length).flatten() if layouts is not None else None
        flat = self._score_flat(resp.flatten(0, 1), hidden.flatten(0, 1), flat_cond, flat_layouts)
        return flat.unflatten(0, (batch, length))

    def forward_last(self, tokens, last_hidden, conditions=None, layouts=None, tok_indices=None):
        """Fast last-step scoring without CumSum, matching ``forward(..., output_mask=None)[:, -1, :]``."""
        resp = self._apply_meta(self.last_raw_responses(tokens, tok_indices=tok_indices), layouts)
        return self._score_flat(resp, last_hidden, conditions, layouts)

    def board_features(self, tokens, conditions=None, layouts=None):
        """[batch, (ROLES + 4) * C]: role-grouped occupied hold means, overall occupied [mean, max], and empty [mean, max]."""
        resp = self._apply_meta(self.last_raw_responses(tokens), layouts)
        features = self.cell_features(resp, conditions, layouts)           # [B, slots, C]
        batch, slots, channels = features.shape
        is_hold = tokens >= SPECIALS
        tok_roles = (tokens - SPECIALS) % ROLES
        tok_slots = self.hold_slot[tokens]

        role_pools = []
        occ_any = torch.zeros((batch, slots), dtype=torch.bool, device=features.device)
        for role in range(ROLES):
            rmask = is_hold & (tok_roles == role)
            slot_counts = torch.zeros((batch, slots), dtype=torch.long, device=features.device)
            slot_counts.scatter_add_(1, tok_slots, rmask.long())
            slot_rmask = slot_counts > 0
            if self.multi_layout and layouts is not None:
                slot_rmask &= self.slot_mask[layouts]
            occ_any |= slot_rmask
            cnt = slot_rmask.sum(1, keepdim=True).clamp(min=1).to(features.dtype)
            role_pools.append((features * slot_rmask.unsqueeze(-1).to(features.dtype)).sum(1) / cnt)

        valid = self.slot_mask[layouts] if (self.multi_layout and layouts is not None) else torch.ones((batch, slots), dtype=torch.bool, device=features.device)
        empty = valid & ~occ_any

        def mean_max(mask):
            has = mask.any(1, keepdim=True)
            cnt = mask.sum(1, keepdim=True).clamp(min=1).to(features.dtype)
            m = (features * mask.unsqueeze(-1).to(features.dtype)).sum(1) / cnt
            mx = features.masked_fill(~mask.unsqueeze(-1), -1e4).amax(1)
            mx = torch.where(has, mx, features.new_zeros(1))
            return m, mx

        occ_mean, occ_max = mean_max(occ_any)
        emp_mean, emp_max = mean_max(empty)
        return torch.cat([*role_pools, occ_mean, occ_max, emp_mean, emp_max], dim=-1)


class ConvClimbTransformer(ClimbTransformer):
    """ClimbTransformer plus ``BodyConvolution`` with causal spatial feedback and EOS scoring; control when conv_channels=0."""

    def __init__(self, config, hold_features, max_len, grid):
        super().__init__(config, hold_features, max_len)
        self.body = (BodyConvolution(grid, config.conv_channels, config.kernel, config.d_model, config.dropout)
                     if config.conv_channels else None)

    def _full_conditions(self, conditions):
        return conditions

    def _layouts(self, conditions):
        return None

    def _encode(self, tokens, conditions, responses=None, use_pair_feedback=False, tok_indices=None):
        length = tokens.shape[1]
        if length > self.max_len:
            raise ValueError(f"Context {length} exceeds {self.max_len}")
        index = torch.arange(length, device=tokens.device).unsqueeze(0)
        is_sep = tokens == SEP
        segment = is_sep.long().cumsum(1).clamp(max=1)
        sep_index = (is_sep.long() * index).amax(1, keepdim=True)
        position = index - sep_index * segment
        table = self.token_table()
        full_cond = self._full_conditions(conditions)
        layouts = self._layouts(conditions)
        x = (F.embedding(tokens, table) + self.position(position) + self.segment(segment)
             + self.condition(condition_features(full_cond, self.config.null_grade)).unsqueeze(1))
        if self.body is not None:
            if use_pair_feedback:
                x = x + self.body.token_feedback(tokens, responses=None, layouts=layouts, tok_indices=tok_indices)
            else:
                if responses is None:
                    responses = self.body.responses(tokens, layouts=layouts)
                x = x + self.body.token_feedback(tokens, responses=responses, layouts=layouts)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x), table, responses

    def hidden(self, tokens, conditions):
        """ClimbTransformer.forward up to its final norm: the state at every position, and the token table."""
        x, table, _ = self._encode(tokens, conditions, use_pair_feedback=True)
        return x, table

    def forward(self, tokens, conditions, output_mask=None):
        if self.body is None:
            x, table, _ = self._encode(tokens, conditions)
            selected = x[output_mask] if output_mask is not None else x
            return selected @ table.T + self.output_bias
        if output_mask is not None and not bool(output_mask.any()):
            x, table, _ = self._encode(tokens, conditions, use_pair_feedback=True)
            return x[output_mask] @ table.T + self.output_bias
        x, table, responses = self._encode(tokens, conditions)
        selected = x[output_mask] if output_mask is not None else x
        logits = selected @ table.T + self.output_bias
        return logits + self.body(tokens, selected, conditions=conditions, layouts=self._layouts(conditions),
                                  output_mask=output_mask, responses=responses)

    def next_token_logits(self, tokens, conditions):
        """Last-position next-token logits without CumSum; matches ``forward(tokens, conditions)[:, -1, :]``."""
        tok_indices = self.body.index[tokens] if self.body is not None else None
        x, table, _ = self._encode(tokens, conditions, use_pair_feedback=True, tok_indices=tok_indices)
        last_hidden = x[:, -1, :]
        logits = last_hidden @ table.T + self.output_bias
        if self.body is not None:
            logits = logits + self.body.forward_last(tokens, last_hidden, conditions=conditions,
                                                     layouts=self._layouts(conditions), tok_indices=tok_indices)
        return logits


def optimizer_for(model, lr, betas, weight_decay):
    """AdamW decaying matrix/embedding parameters only, exempting 1D biases, norms, and scalars."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=betas)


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
    optimizer = optimizer_for(model, t.learning_rate, (t.beta1, t.beta2), t.weight_decay)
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

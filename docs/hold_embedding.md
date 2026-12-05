# How a hold becomes a vector

This walks through everything that happens between "a climber used hold 1,234 as a hand" and the
vector the first transformer layer sees. It covers Figure 1(a) of the paper. Code references are to
`kilter/data.py` (`Board`), `kilter/model.py` (`ClimbTransformer`), `experiments/multiboard_model.py`
and `experiments/conv_transformer_model.py`.

The short version: **a token is a (hold, role) pair, and its vector is**

```
token vector = hold identity vector + MLP(hold's fixed features) + role vector
```

**and the vector fed to the transformer at a position in the sequence is**

```
input = token vector + position vector + segment vector + MLP(grade, angle, board)
```

The rest of this page explains each piece.

---

## 1. Holds and roles become token ids

A climb is a set of holds, each used in one of four roles:

| Role id | Role   |
|---------|--------|
| 0       | hand   |
| 1       | foot   |
| 2       | start  |
| 3       | finish |

Every physical hold on the board gets a **dense index** `h` (0, 1, 2, …, sorted by the hold's id). Each
(hold, role) pair becomes one token:

```
token = 4 + 4·h + role          (Board.token)
```

Ids 0–3 are the special tokens `PAD`, `BOS`, `EOS`, `SEP`. So with 476 Kilter holds the vocabulary is
4 + 4 × 476 = 1,908 tokens, and the same hold used as a hand and as a foot are two different tokens
that share most of their vector (step 3).

*Example:* the hold with dense index 10, used as a finish, is token 4 + 40 + 3 = **47**.

The tokens of a climb are sorted into a **canonical order**: by role (start, hand, finish, foot), then
bottom to top, then left to right. A climb is then written as

```
BOS  <given holds>  SEP  <remaining holds>  EOS
```

where "given" holds are the ones the user supplies for completion (none for generation from nothing).
The model only predicts what comes after `SEP`.

## 2. Each hold's fixed features (no learning)

Before training, every hold gets a fixed row of 28 numbers (`Board.features`, with
`coordinate_frequencies = 6`):

| Columns | What | Notes |
|---|---|---|
| 1–2 | `x`, `y` | Position on the wall. Kilter-only models: scaled to 0–1 between the board's edges (`data/prepare.py`). Multi-board models: inches ÷ 200 on every board, so the same distance means the same on every wall. |
| 3 | `kickboard` | 1 if the hold is on the kickboard (Kilter only; 0 on other boards) |
| 4 | `screw_on` | 1 if it is a small screw-on foothold (Kilter only; 0 on other boards) |
| 5–28 | Fourier features | `sin(2^k·π·x)`, `cos(2^k·π·x)`, `sin(2^k·π·y)`, `cos(2^k·π·y)` for k = 0, …, 5 |

The Fourier features give the network position at several scales at once, from the whole wall
(k = 0) down to a few inches (k = 5), which a single raw `x` makes hard to learn. MoonBoard
positions are converted from their grid to inches before this step.

*Example:* a Kilter hold halfway across the board has `x = 0.5` in the Kilter-only model, so for
k = 0 its x features are `sin(π·0.5) = 1.0` and `cos(π·0.5) = 0.0`, and for k = 1 they are
`sin(π) = 0.0` and `cos(π) = −1.0`.

These numbers never change during training. They are the only place geometry enters the hold
embedding.

## 3. The token table (learned)

The model has three learned pieces for holds and roles (`ClimbTransformer.__init__`), each of width
`d` (`d = 192` in the chosen model):

| Piece | Shape | What it is |
|---|---|---|
| `hold` | one `d`-vector per hold | A free vector per physical hold: anything about the hold that its position does not explain (shape, quality, how setters use it) |
| `geometry` | `Linear(28 → d) → GELU → Linear(d → d)` | One small MLP shared by **all** holds, applied to the fixed features from step 2 |
| `role` | one `d`-vector per role (4) | What it means to be a hand, foot, start or finish |
| `special` | one `d`-vector per special token (4) | `PAD`, `BOS`, `EOS`, `SEP` |

From these the model builds the full **token table**, one row per token (`token_table`):

```
hold vector(h)        = hold[h] + geometry(features[h])
token vector(h, role) = hold vector(h) + role[role]
table                 = [special vectors ; token vector for every (h, role) in token-id order]
```

The table is rebuilt from these pieces on every forward pass, so all three train together. Two
consequences:

- **Nearby holds get similar vectors.** Because `geometry` is one shared function of position, two
  holds a few inches apart get nearly the same geometry vector. What one hold learns about its
  position carries over to its neighbours, and `hold[h]` only has to capture how a hold *differs*
  from what its position predicts. This matters most for rarely used holds.
- **The same hold in different roles shares almost everything.** Hold 10 as a hand and hold 10 as a
  foot differ only by `role[hand] − role[foot]`.

"Hold vector" here (`hold[h] + geometry(features[h])`, without a role) is exactly what the paper's
linear probes call the **hold vector** (§ "What the hold representations encode").

## 4. From token to transformer input (per position)

Looking up a token in the table gives its token vector. Three more vectors are added, which depend
on *where* the token is in the sequence and *which climb* it belongs to, not on the hold
(`ClimbTransformer.forward`):

```
input[i] = table[token_i] + position[p_i] + segment[s_i] + condition(climb)
```

- **Segment** `s_i`: 0 for `BOS` and the given holds, 1 from `SEP` on. Tells the model which holds were
  supplied and which it is generating.
- **Position** `p_i`: the index within the segment. It **restarts at 0 at `SEP`**, so the first
  generated hold has the same position whether the user gave 0 or 10 holds.
- **Condition**: the climb's grade and wall angle, turned into 18 numbers (each value plus its sin and
  cos at 4 frequencies), plus a "grade unknown" flag (half of training rows have their grade hidden,
  so one model works with or without a grade), plus, in the multi-board model, a one-hot of the 8
  board layouts. These go through their own MLP and the result is added at **every** position.

Then dropout (0.1), and the six transformer blocks.

*Example:* the climb `BOS, 47, SEP, 91, 12, EOS` at V5 on 40° gives, at the position of token 91,

```
table[91] + position[1] + segment[1] + condition(V5, 40°)
```

## 5. The same table is the output layer

The transformer's final state at each position is multiplied by the **same token table** to score
every possible next token (`x @ table.T + output_bias`; "tied" embeddings). So the embedding of a
(hold, role) is both how the model reads that hold and how it scores proposing it next: a hold whose
vector points the same way as the current state gets a high score. Because the table contains the
geometry MLP, holds near a likely hold also start with high scores.

## 6. What is *not* part of the hold embedding

- **The convolution** (`body23_c32` models, `experiments/conv_transformer_model.py`) does not change
  the input. It works on the *output* side: it draws the holds placed so far on a picture of the
  board, runs a body-sized (23 × 23 cell) convolution, and adds an extra score to each candidate
  (hold, role), weighted by the transformer's final state. Figure 1(c) shows this.
- **The decoding rules** (no repeated holds, at most two starts and two finishes, and so on) mask
  scores after the output layer and never touch the embeddings.
- **Grade and angle** are not mixed into the token table; they are added per position (step 4).

## 7. Multi-board differences

The multi-board model uses the same recipe with one combined vocabulary:

- Every board's holds are listed in one hold list, **Kilter first and in its own order**, so every
  Kilter token keeps the same id as in the Kilter-only model. Each hold has its own `hold[h]`; holds
  on different boards never share an identity vector.
- `geometry`, `role`, the transformer and the output layer are **shared by all boards**, and positions
  are in inches ÷ 200 everywhere. So "two holds 20 inches apart" produces the same geometry difference
  on a Kilter, Tension or MoonBoard wall; this is what lets one board's training help another's.
- `kickboard` and `screw_on` are 0 for non-Kilter holds.
- The board layout enters only through the condition MLP (step 4) and the decoding rules (which
  restrict each climb to its own board's holds, and forbid the foot role on MoonBoards).

## Diagram

```
                    fixed, per hold                       learned
                 ┌──────────────────────┐
 hold h ───────▶ │ x, y, kickboard,      │──▶ geometry MLP ──┐
                 │ screw-on, 24 Fourier  │   (shared)        │
                 └──────────────────────┘                    ▼
 hold h ─────────────────────────────────▶ hold[h] ─────▶ (+) ── hold vector
                                                             │
 role r ─────────────────────────────────▶ role[r] ─────▶ (+) ── token vector = table[4+4h+r]
                                                             │
 index in segment ───────────────────────▶ position[p] ──▶ (+)
 before / after SEP ─────────────────────▶ segment[s] ───▶ (+)
 grade, angle, (board) ─▶ sin/cos ─▶ condition MLP ─────▶ (+)
                                                             │
                                                          dropout
                                                             ▼
                                                  6 transformer blocks
                                                             ▼
                                         final state · tableᵀ ─▶ next-token scores
                                         (+ convolution scores in body23_c32)
```

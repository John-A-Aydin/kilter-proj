# One model for Kilter, Tension and MoonBoard climbs

Status: **done** (2026-12-02). Results in [experiments/README.md](../experiments/README.md#one-model-for-kilter-tension-and-moonboard)
and `results/multiboard/`: trained on every board, the Kilter score improves by about 0.2 nats per
climb on all three seeds, for the transformer (36.81 test, against 37.00) and the convolution model
(36.61, against 36.78), which is the best generator here. The plan below is as written before training;
the convolution was added to the model afterwards.

## Why

Every Kilter model here overfits by epoch 10 to 12: training loss keeps falling while validation
flattens, and a wider transformer (`null_rule_16_d256`) is no better. The models have more capacity
than 303,547 Kilter training rows can fill. Tension and MoonBoard climbs are the same task (choose
holds and roles on a wall for a grade and angle) on other walls, and add roughly 450,000 climbs.

## The data (checked on 2026-12-01)

Every source is [Boardsesh's public nightly snapshots](https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json),
the source `data/download.py` already uses for Kilter. Each board and layout is one SQLite file with
`board_climbs` (frames as `p<placement>r<role>`), `board_climb_stats` (per angle: ascents and
`display_difficulty`), and a separate grade table.

| Board | Layout | Climbs | Geometry from | Roles |
| --- | --- | ---: | --- | --- |
| Kilter | 1 Original (used now) | 394,233 | Kilter app database (BoardLib), as now | start, hand, finish, foot |
| Kilter | 8 Homewall | 34,869 | Kilter app database | start, hand, finish, foot |
| Tension | 9 Tension Board 1 | 73,294 | Tension app database (BoardLib `tensionboard2`): 303 placements | start, middle, finish, foot |
| Tension | 10 Tension Board 2 Mirror | 59,528 | Tension app database: 690 placements | same |
| Tension | 11 Tension Board 2 Spray | 36,220 | Tension app database: 690 placements | same |
| MoonBoard | 2 (2016) | 95,640 | the 11 x 18 grid | 42 start, 43 hand, 44 finish; no foot role |
| MoonBoard | 3 (2024) | 43,217 | grid | same |
| MoonBoard | 4 (Masters 2017) | 75,654 | grid | same |
| MoonBoard | 5 (Masters 2019) | 59,586 | grid | same |
| MoonBoard | 6, 7 (Minis) | 8,009 and 5,245 | 12-row grids | same |

Climb counts are all listed climbs; requiring at least one ascent at an angle, as the Kilter data
does, will lower them. Facts checked against the data rather than assumed:

- **MoonBoard placement = grid cell.** `p = row * 11 + column + 1`, row 0 at the bottom: in layout 2
  every finish hold (role 44) is in row 17, the top, and start holds average row 3.7.
- **One grade scale.** All three use the Aurora difficulty numbers: 16 = 6a/V3, 19 = 6b+/V4,
  22 = 7a/V6, 26 = 7c/V9, in both the Kilter and Tension app tables. MoonBoard's most common value is
  19 (6B+), as expected for the 2016 set.
- **Angles.** Kilter and Tension climbs are logged at many angles. MoonBoard is 40 degrees (91,250 of
  layout 2's climbs) or 25 degrees (1,250), and 1,732 have none.
- **Units.** Aurora coordinates are inches for both Kilter and Tension (Tension Board 1 is 96 wide,
  Tension Board 2 up to 184, Kilter Original 144). MoonBoard's hole spacing still has to be checked
  from a primary source to put it in inches too.

Prior work: [fisharmnic/boardsesh-climbgen](https://huggingface.co/fisharmnic/boardsesh-climbgen)
trains one small generator and grader **per board layout** on these snapshots; it does not share a
model across boards.

## The model

One transformer, the `null_rule_16` recipe, over every board:

- **Tokens** are (board, layout, hold, role), with roles unified to start, hand, finish, foot.
  MoonBoard never uses foot; the decoding rules forbid it there.
- **Hold embeddings** are per physical hold, plus the shared geometry network over each hold's
  position in inches, so "a hold 30 inches above the last hand" means the same on every wall.
- **Conditions** gain the board and layout, next to grade and angle.
- **Decoding rules** come from each board's own training climbs (start and finish counts, the hold
  budget), as `allowed_tokens` does for Kilter.
- The body-sized convolution (`body23_c32`) can follow once the plain model works: its kernel is in
  grid cells, so each board needs its own lattice and a kernel of the same size in inches.

## How it is judged

- **Primary: Kilter test nats per climb**, on the historical split, against `null_rule_16`
  (37.01 test, 37.14 validation) and `body23_c32` (36.78, 36.90). Kilter rows keep their split, so
  the comparison is exact. This answers whether the other boards help Kilter.
- Per board: validation nats per climb against a model trained on that board alone.
- Grading the same way as now, per board.
- New boards get a UUID-hash split (90/5/5). Training climbs whose exact hold set is also held out
  are dropped, as for Kilter.

## Steps

1. Download and pin the Tension and MoonBoard snapshots and the Tension app database
   (`data/snapshot-lock.json` gains entries).
2. Convert each board to the Kilter row format, with its own hold vocabulary in inches; validate
   holds, roles, grades and angles per board.
3. Generalize `kilter.data.Board` and the decoding rules to many boards; one combined dataset with a
   board column.
4. Train `null_rule_16` on everything; compare on Kilter test and per board.
5. If it helps: the convolution, more seeds, the website.

## Decisions (2026-12-01)

- **Goal: a better Kilter model.** Judged first on Kilter test nats per climb against `null_rule_16`
  and `body23_c32`; per-board scores are reported too.
- **Boards: all main layouts.** Kilter Original, Tension 1, Tension 2 Mirror and Spray, MoonBoard
  2016, 2024, Masters 2017 and Masters 2019. Not the MoonBoard Minis or Kilter Homewall.
- **Base: `null_rule_16` first**; the convolution afterwards, if multi-board training helps.
- Still open: how much of each board per batch (proportional to size, or equal).

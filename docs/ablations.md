# Ablations of the main method

The main method is the multi-board convolution model: `body23_c32` (a 6-layer, width-192 transformer
plus the body-sized convolution) trained on Kilter, Tension and MoonBoard climbs together, with
`null_rule_16`'s recipe. That's `experiments/multiboard.py --conv --no-early-stopping`, and its results
are in `results/multiboard/summary_conv_nostop.json`.

Each ablation removes or changes one thing and keeps everything else the same:
- the data and splits
- 16 epochs, every epoch trained
- the checkpoint at the lowest Kilter validation score
- seeds 42, 43 and 44

**Metric:** held-out test `selection_nll_rules` for each of the 8 layouts. That's nats per climb with
the decoding rules and the climb's real grade, averaged over three prompts: from scratch, given the
start holds, and given the start and foot holds. Results are reported as the mean ± std over the 3
seeds, and as the difference from the full model (lower is better). Validation is reported too, but
only test is used for the conclusions.

**Code:** `experiments/ablations.py` writes `results/ablations/<name>.json` for each ablation and
`results/ablations/summary.json` for the combined table.

## Full model, test (3 seeds)

| Kilter | Tension 1 | Tension 2 Mirror | Tension 2 Spray | MoonBoard 2016 | MoonBoard 2024 | Masters 2017 | Masters 2019 |
|---|---|---|---|---|---|---|---|
| 36.61 | 28.96 | 32.46 | 32.52 | 17.93 | 21.83 | 19.75 | 20.04 |

## The ablations

| # | Ablation | What changes | Question it answers | Status |
|---|---|---|---|---|
| 1 | No convolution | Remove the body convolution. | Does the convolution help, and on which boards? | **Done**: main's `summary_nostop.json`, same seeds and schedule |
| 2 | No null grades | `p_null_grade` 0 instead of 0.5: the grade is never hidden in training. | Does training with the grade sometimes hidden help or hurt the grade-conditioned likelihood? | **Done**: no meaningful difference (below) |
| 3 | No hold geometry | Hold position features are zeroed in the transformer's hold embeddings, leaving only a learned ID per hold. The convolution still uses positions to place holds. | How much do position features help, and do they carry the sharing between boards, whose holds are otherwise separate tokens? | **Done** |
| 4 | Each board alone | One model per layout, trained only on that layout's climbs, with the same architecture and recipe, every epoch trained, and the checkpoint chosen on that layout's own validation rows. | Does training on every board together help each board? | **Done** |
| 5 | No rule loss | `rule_loss` off: illegal tokens aren't masked in the training loss. Scoring still applies the rules. | Does training under the decoding rules help? | **Done** |
| 6 | Scratch prompts only | `p_scratch` 1, `p_starts` 0, `p_random` 0: training never gives starting holds. | Does the prompt mixture help, especially on the start-prompted scores? | **Done** |

### Notes for each

- **No convolution (1).** Already trained on the same seeds, so nothing new to run.
  - Test: Kilter 36.81, Tension 29.14 / 32.66 / 32.72, MoonBoard 17.96 / 21.91 / 19.80 / 20.11.
  - Every layout is worse without the convolution: by 0.2 on Kilter and Tension, and by 0.03–0.08 on
    the MoonBoards.
- **No null grades (2).** The model keeps its null-grade input, which is always 0, so only training
  changes. The metric uses real grades, so it doesn't test what null grades are for: generating
  without a grade, as the website does for "any grade". A model trained this way can't do that well.
  Report that limit alongside the number.
  - Result, test, 3 seeds: Kilter 36.60 (−0.01), Tension 28.93 / 32.46 / 32.60 (−0.03 / +0.01 /
    +0.08), MoonBoard 17.91 / 21.82 / 19.75 / 20.01 (−0.02 / −0.01 / 0.00 / −0.03).
  - Every difference except Tension 2 Spray is within ±0.03, the size of the seed-to-seed spread.
    Tension 2 Spray's +0.08 comes with a spread of 0.09 across seeds. The scratch, starts and
    starts-and-feet prompts move the same way.
  - So hiding the grade for half the rows costs nothing on grade-conditioned scores, and it's what
    makes any-grade generation possible. Keep it.
- **No hold geometry (3).** `experiments/ablation_models.py` zeroes the transformer's hold features. This removes positions from the transformer only; the convolution still has its grid.
  Removing both would be the no-convolution model without geometry, a different question.
- **Each board alone (4).** `experiments/ablation_models.py` trains one model per layout and picks
  each checkpoint on that layout's own validation rows. Kilter is trained this way too, rather than
  reusing the Kilter-only `body23_c32` runs: seeds 43 and 44 of those stopped early, at 15 and 14
  epochs. The full model picks on Kilter validation for every layout, which slightly favours
  the per-board models on the non-Kilter layouts; note that when comparing.
  - Cost: 8 models per seed. Their training rows add up to the full model's, so about the same time.
- **No rule loss (5)** and **scratch prompts only (6)** are one-line recipe changes in
  `experiments/ablations.py` (`RECIPE`).
  - Scratch-only will clearly lose on the starts and starts-and-feet prompts. Report all three
    prompts separately, as well as their mean.

## Results, test (3 seeds)

Nats per climb (lower is better). Each cell is the mean, then the difference from the full model.
Seed-to-seed standard deviations are 0.01–0.09, except scratch only (0.08–0.24).

| Ablation | Kilter | Tension 1 | Tension 2 Mirror | Tension 2 Spray | MoonBoard 2016 | MoonBoard 2024 | Masters 2017 | Masters 2019 |
|---|---|---|---|---|---|---|---|---|
| Full model | 36.61 | 28.96 | 32.46 | 32.52 | 17.93 | 21.83 | 19.75 | 20.04 |
| No null grades | 36.60 (−0.01) | 28.93 (−0.03) | 32.46 (+0.01) | 32.60 (+0.08) | 17.91 (−0.02) | 21.82 (−0.01) | 19.75 (0.00) | 20.01 (−0.03) |
| No rule loss | 36.65 (+0.05) | 28.95 (−0.02) | 32.59 (+0.13) | 32.70 (+0.18) | 17.92 (0.00) | 21.85 (+0.02) | 19.77 (+0.02) | 20.05 (+0.01) |
| No hold geometry | 36.67 (+0.07) | 29.08 (+0.11) | 32.61 (+0.15) | 32.71 (+0.19) | 17.95 (+0.02) | 21.93 (+0.10) | 19.80 (+0.05) | 20.08 (+0.05) |
| No convolution | 36.81 (+0.20) | 29.14 (+0.18) | 32.66 (+0.20) | 32.72 (+0.20) | 17.96 (+0.03) | 21.91 (+0.07) | 19.80 (+0.05) | 20.11 (+0.07) |
| Each board alone | 36.77 (+0.16) | 29.66 (+0.70) | 33.50 (+1.04) | 34.04 (+1.52) | 18.45 (+0.52) | 23.35 (+1.52) | 20.39 (+0.64) | 20.92 (+0.88) |
| Scratch prompts only | 39.35 (+2.75) | 31.23 (+2.27) | 35.28 (+2.82) | 35.50 (+2.98) | 19.31 (+1.39) | 23.06 (+1.23) | 21.00 (+1.25) | 21.35 (+1.31) |

- **Prompt mixture** matters most. Scratch-only training loses 2–3 nats on Kilter and Tension, mostly on
  the prompted scores (Kilter starts-and-feet 33.92 against 28.63). It's also slightly worse from
  scratch (44.50 against 44.13), so training on prompts doesn't cost anything when generating from
  scratch.
- **Training on every board** comes next. It helps every layout, most of all the small ones: 1.0–1.5
  nats on Tension 2 and MoonBoard 2024, 0.16 on Kilter. The per-board models train for the same 16
  epochs over far fewer rows, so they take far fewer steps. Most picked epoch 15 or 16, so they may
  still have been improving. Some of the gap could be undertraining rather than the missing boards.
  Kilter alone (36.77) matches the earlier Kilter-only `body23_c32` (36.78).
- **The convolution** is worth about 0.2 on Kilter and Tension, and 0.03–0.07 on MoonBoard.
- **Hold geometry** is worth 0.07–0.19 on Kilter and Tension, and up to 0.10 on MoonBoard 2024.
- **The rule loss** helps on Tension 2 (0.13–0.18) and a little on Kilter (0.05). Elsewhere it's
  within noise.
- **Null grades** cost nothing (all within noise) and enable any-grade generation.

## Cost

Measured on the no-null-grades ablation: about 1 hour per seed with one run on the GPU (RTX A4500).
Running two seeds at once gave no gain, so runs go one at a time: about 3 hours per ablation, about 12
hours for the four that are left.

## Order

1. No null grades, then look at the result before continuing.
2. No rule loss and scratch prompts only (recipe changes, no new code).
3. No hold geometry.
4. Each board alone.

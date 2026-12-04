# Write-up plan

Working outline for the project write-up. Each section lists what it has to say, the numbers it
rests on, and where those numbers live. Anything marked **TODO** is not done yet; anything marked
**check** is written from memory and has to be confirmed against `results/` before it goes in.

Style for the final text: say what was done and what came out, give the number, say how sure we
are. No claims a result does not support. Negative results stay in.

---

## 1. Problem

- Generate a Kilter Board (Original, 12 x 12) climb for a requested V grade and wall angle, either
  from nothing or by completing holds the user picks (starts, some feet).
- Secondary task: predict a climb's grade.
- Why it is a sequence problem: a climb is a set of (hold, role) pairs; written in a fixed order it
  becomes a token sequence a language model can learn.
- What "good" means here, and what we can and cannot measure: likelihood of real held-out climbs
  (measurable), structural validity of samples (measurable), whether a climb is climbable and fits
  its grade (not measured; see §10).

## 2. Data

- Source: Kilter catalogue via the Boardsesh snapshots (`data/`). One row per climb and angle with
  at least one ascent. Counts: 303,547 train / 16,936 validation / 16,897 test rows on the
  historical split (**check** climb counts and the date of the snapshot).
- Split: by climb, hashed, 90/5/5; training rows whose hold set repeats a held-out climb removed.
  A family-separated split exists (`data/splits/family_v1`); its test set has never been opened.
  Say which split every number uses (all of them: historical).
- Grades: V scale from the Aurora difficulty number; the label is the displayed (consensus) grade.
- Hand-labelled hold types and grip directions for all 476 holds (`data/hold_labels.csv`), used
  only for probing and one ablation.
- Style tags read from climb names and descriptions (21 tags).
- Other boards, for §6: Tension 1, 2 Mirror, 2 Spray; MoonBoard 2016, 2024, Masters 2017, 2019.
  355,481 extra training rows. Geometry sources and the MoonBoard grid approximation.

## 3. Representation and evaluation

- Tokens: four specials plus one token per (hold, role); canonical order role, then height, then
  left to right. Sequence `BOS given SEP rest EOS`.
- Decoding rules (`kilter/sampling.py`): no repeated hold, 1-2 starts and finishes, canonical
  order, length limit. Applied in sampling, in scoring, and (for the chosen recipe) in the loss.
- Main metric: nats per held-out climb with the rules, averaged over three tasks (from nothing,
  given starts, given starts and feet). Explain what a difference of 0.2 nats means (about 1.2x as
  likely, geometric mean over climbs). Why the rules-on numbers are the honest ones and that they
  are a valid likelihood.
- Sample checks: structural validity, holds by grade, foot counts. Their limits.
- Every result: three seeds (42, 43, 44) unless stated; checkpoint chosen on validation; test
  reported once.

## 4. Baselines

- Original baseline transformer (`docs/baseline.md`): 50.45 nats from nothing, no rules; 11% of
  completions structurally valid.
- LSTM, same tokens, task and rules: 37.39 test.
- XGBoost next-token model: 40.38 test.
- GenClimb (published Kilter generator) retrained on this split: 55.7 nats from nothing vs 44.6.
- Table: one row per method, validation and test, mean of three seeds (have it; see the
  all-methods table in this conversation's history / regenerate from results).

## 5. The transformer and what changed it

Short section per change, each with its number against the one before. Keep the ones that did not
help.

| Change | Effect (validation, nats/climb) | Kept? |
| --- | --- | --- |
| Geometry-aware tied embeddings, given-hold mixture (v2) | large vs baseline | yes |
| Half the grades hidden in training (null grade) | **check** | yes |
| Rules in the loss, 16 epochs (`null_rule_16`) | 37.14 | yes |
| Wider (d_model 256) | worse (37.30) | no |
| Ascent-weighted rows | worse (38.14) | no |
| Hand-labelled hold features | 37.12 (within noise) | no |
| Style tags as conditions | 37.06 (needs tags at generation) | served for a while |
| No-match flag | -0.01 to -0.02, within noise | no |

- Training dynamics: models overfit by epoch 11-15; training curves figure.

## 6. Two changes that worked

### 6.1 Body-sized convolutions

- What it is: a 23 x 23-cell (2.34 m) convolution over a picture of the board, computed exactly at
  the hold cells, read out per role by the transformer state.
- Result: 37.15 -> 36.90 validation, 37.00 -> 36.78 test; every seed. Half-body kernel gets most of
  it, so "body size" is not shown to matter.
- Cost: 3% more parameters, about 3x slower per step.

### 6.2 Training on every board

- One model for Kilter, Tension and MoonBoard: separate hold tokens per board, the board as a
  condition, rules restricted to the climb's board, shared geometry/transformer/convolution.
- Result on Kilter: transformer 37.15 -> 36.95; convolution 36.90 -> 36.74 (test 36.61). Every seed,
  p = 0.03.
- The early-stopping trap: first run stopped at epoch 10 and looked worse; trained to the end of
  the schedule it was better. Worth a paragraph.
- Per-board scores, and that we have no single-board Tension/MoonBoard models to compare with.

### 6.3 What did not add to it

- Longer schedules: 24 and 32 epochs worse every time.
- Model size: nine sizes from 1.3 M to 7.3 M parameters; the served size (3.4 M) best; larger ones
  overfit, smaller underfit. Regularization was not retuned for larger sizes.
- Cross-board sharing losses (board dropout, identity dropout, board adversary, cross-board
  alignment, shared grade head): none helped; forcing reliance on the position network hurt.
- Seed ensembles: 3-seed average gains 0.33-0.38 nats, more than either change above; not served
  (3x slower).

## 7. What the representations learned

- Hold-label probes: hold type and grip direction are linearly decodable from hold embeddings
  well above controls; the convolution model's are better; the LSTM's grip directions best. Full
  table exists (`experiments/README.md`, hold labels section).
- Attention on example climbs (website widget). Optional for the write-up.

## 8. Grading

- Setup: same split; RMSE/MAE in grades; subsets by ascent count; climb-level bootstrap and
  sign-flip tests with Holm adjustment.
- Frozen generator + head, Bayes grader from the likelihood, models trained for grading (BERT-style,
  LightGBM, CNN from the literature), and fine-tuned generators.
- Result: fine-tuned generators best. Multi-board convolution model fine-tuned 1.242 test RMSE;
  BERT 1.265; best frozen read 1.282. Differences among the fine-tuned models are small.
- **TODO**: decide whether to restrict the grading report to V0-V12 (said earlier; needs the
  null_rule_16 and LSTM checkpoints on the other machine).

### 8.1 MoonBoard 2016 against PointGrade

- PointGrade (arXiv 2609.17770): 54.18% exact, 88.01% within one, F1 0.275 on 10 classes V4-V13.
- Ours, same board and classes, our split and consensus grades: 55.4% / 90.4% / 0.324, every seed
  above theirs. Pretraining on all boards worth about 2 points over the same model from scratch.
- Caveats in full: different problems and split, different labels, they use 3D hold scans and we
  do not, we train on about 3x more problems. Not a replication.

### 8.2 Grading with output tokens

- **TODO** (running): one model that generates and grades, the grade as a token after
  `<start_grading>`. Seed 42: Kilter generation unchanged or slightly better, Kilter grading 1.254,
  MoonBoard 55.5% / 89.1% / 0.268. Fill in three seeds, cross-entropy vs MSE.

## 9. The website

- What it does: runs the served model in the browser (ONNX), completes picked holds, lights the
  climb on a real board over Bluetooth, finds the nearest real climb, shows the experiments.
- Served model: multi-board convolution model, seed 42, restricted to Kilter; checked to give the
  same validation score as training. Style tags dropped with it.
- Keep this short; it is a demo, not a result.

## 10. Limitations

- Likelihood is not quality. No human judged a generated climb. The sample checks did not move
  for gains of this size.
- One split (historical); the family split's test set is unopened.
- Single seeds for the size sweep and the sharing losses; smaller effects cannot be ruled out.
- Grades are consensus labels with their own noise; the top grades have very few climbs.
- MoonBoard comparison is not on the paper's data.
- Training curves for some methods (LSTM, GenClimb, XGBoost, BERT, null_rule_16 fine-tuned, CNN)
  are on another machine (**TODO**).

## 11. What to do next

- Blind human comparison of generated climbs (old vs served model).
- Open the family split's test set once, for the chosen models.
- Regularization sweep for larger models on the multi-board data.

---

## Figures and tables to produce

| # | What | Source | Status |
| --- | --- | --- | --- |
| T1 | All generators, validation and test, mean of 3 seeds | results/*/summary | have numbers |
| T2 | Transformer changes, one at a time | results/compare_models | have |
| T3 | Convolution and multi-board, 2 x 2, with per-mode test | results/multiboard, conv_transformer | have |
| T4 | Model-size sweep | results/multiboard/summary_conv_*nostop | have |
| T5 | Sharing losses | results/board_sharing | have, not on site |
| T6 | Grading leaderboard (RMSE, MAE) | results/conv_grading, grade_climbs | have |
| T7 | MoonBoard vs PointGrade | results/moonboard_grading | have, not on site |
| T8 | Grade tokens, CE vs MSE | results/grade_tokens(_mse) | **TODO** |
| F1 | Example climbs: real vs generated, same grade and angle | website / sampling | **TODO** |
| F2 | Validation by epoch, Kilter-only vs every board | experiments page chart | have |
| F3 | Probe scores by representation and model | experiments page | have |
| F4 | Grading confusion matrix, best grader | experiments page | have |
| F5 | Sequence format and model diagram | how.html | have, needs updating for the conv + board condition |

## Open questions for the author

- Who is the reader (course report, paper-style, blog)? That decides length and how much of §5 to
  keep.
- Report test numbers for everything, or validation in the body and test in one final table?
- Include the website section at all?

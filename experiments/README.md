# Experiments

Each experiment is one script in [`experiments/`](.). It writes its results to
`results/<script name>/`, which is committed. Checkpoints stay in the git-ignored
`runs/` folder; [`results/compare_models/checkpoints.json`](../results/compare_models/checkpoints.json)
records which run each result came from and its checksum. Run scripts from the
repository root.

| Script | Question | Results |
| --- | --- | --- |
| [`compare_models.py`](compare_models.py) | How do the baseline and each model variant compare over three seeds, on validation? | [`results/model_selection/`](../results/model_selection/), and the historical [`results/compare_models/`](../results/compare_models/) |
| [`final_test.py`](final_test.py) | How do the models chosen on validation score on test? Opens a test set once, on record. | `results/final_test/` |
| [`lstm_generator.py`](lstm_generator.py) | How well does an LSTM generate climbs, with the transformer's task, data, recipe and decoding rules? | [`results/lstm_generator/`](../results/lstm_generator/) |
| [`xgboost_generator.py`](xgboost_generator.py) | How well do gradient-boosted trees generate climbs, on the same task and data and with the same decoding rules? | [`results/xgboost_generator/`](../results/xgboost_generator/) |
| [`genclimb_baseline.py`](genclimb_baseline.py) | How does GenClimb, a published Kilter climb generator, do when retrained on the same split and scored the same way? | [`results/genclimb_baseline/`](../results/genclimb_baseline/) |
| [`conv_transformer.py`](conv_transformer.py) | Does adding body-sized convolutions over a picture of the board to the transformer help it generate climbs? | [`results/conv_transformer/`](../results/conv_transformer/) |
| [`conv_finetune_grader.py`](conv_finetune_grader.py) | Fine-tuned end to end for grading, does the convolution model still grade better than the same transformer without it? | [`results/conv_finetune_grader/`](../results/conv_finetune_grader/) |
| [`conv_grading.py`](conv_grading.py) | Does the convolution model grade climbs better than the same transformer without it? | [`results/conv_grading/`](../results/conv_grading/) |
| [`multiboard.py`](multiboard.py) | Does training on Tension and MoonBoard climbs too make a better Kilter generator, with and without the convolution? | [`results/multiboard/`](../results/multiboard/) |
| [`multiboard_finetune_grader.py`](multiboard_finetune_grader.py) | Fine-tuned end to end for grading, does the multi-board convolution model grade Kilter climbs better than the Kilter-only one? | [`results/conv_finetune_grader/multiboard/`](../results/conv_finetune_grader/multiboard/) |
| [`generation_baselines.py`](generation_baselines.py) | How do these baselines compare with the transformer, scored by the same code? | [`results/generation_baselines/`](../results/generation_baselines/) |
| [`hold_embeddings.py`](hold_embeddings.py) | What does the chosen model learn about holds in each role? | [`results/hold_embeddings/`](../results/hold_embeddings/) |
| [`tag_conditioning.py`](tag_conditioning.py) | Does conditioning on style tags from climb names and descriptions help the model, and does turning a tag on change what it sets? | [`results/tag_conditioning/`](../results/tag_conditioning/) |
| [`attention_climb.py`](attention_climb.py) | Where does the website's model look when it reads a climb: Drawing the Priest, and Digital Discomfort, set after the training data was collected? | [`results/attention_climb/`](../results/attention_climb/) |
| [`hold_label_probes.py`](hold_label_probes.py) | Do the chosen model's hold representations already encode the hand-labeled hold types and grip directions? And the LSTM generator's? | [`results/hold_label_probes/`](../results/hold_label_probes/), [`results/hold_label_probes_lstm/`](../results/hold_label_probes_lstm/) |
| [`training_curves.py`](training_curves.py) | How do training and validation loss move, epoch by epoch, for every trained model? | [`results/training_curves/`](../results/training_curves/) |
| [`grade_climbs.py`](grade_climbs.py) | Does the model help predict a climb's grade? | [`results/grade_climbs/`](../results/grade_climbs/) |
| [`bert_grader.py`](bert_grader.py) | How well does a BERT-style encoder trained only for grading do, on the same split? | [`results/bert_grader/`](../results/bert_grader/) |
| [`finetune_grader.py`](finetune_grader.py) | How much does freezing the model cost for grading, against fine-tuning it end to end? | [`results/finetune_grader/`](../results/finetune_grader/) |
| [`lightgbm_grader.py`](lightgbm_grader.py) | How well do gradient-boosted trees on the bag of holds plus geometry features grade? | [`results/lightgbm_grader/`](../results/lightgbm_grader/) |

To add an experiment, add a script to `experiments/` with a docstring that says what it measures
and how to run it, write its outputs to `results/<script name>/`, and add a row above
and a section below. New model settings go in [`configs/`](../configs/) or as
`--set` overrides, so every experiment trains through the same `python -m kilter train`.

## Model comparison

```bash
# Which runs would be reused or trained, and why.
.venv/bin/python experiments/compare_models.py --status
# Train what is missing and score on validation, on the historical or the family split.
.venv/bin/python experiments/compare_models.py --models climb_v2_null_grade null_rule_16
.venv/bin/python experiments/compare_models.py --split-manifest data/splits/family_v1.json --skip ar_transformer
# After choosing on validation: write down why, then open test once.
.venv/bin/python experiments/final_test.py --split-manifest data/splits/family_v1.json \
  --models null_rule_16 --criteria "Lowest mean validation selection_nll_rules over seeds 42-44"
```

`compare_models.py` trains the baseline, the default and large models, the null-grade
models, and the variants below on seeds 42, 43 and 44. It scores each on **validation
only**, and samples 50 climbs per grade and angle cell. `--models`, `--skip`, and
`--seeds` choose what to run. `--set section.key=value` applies to every model, for
example a few batches to check the pipeline; it changes the identity, so such runs are
never reused for real ones. The baseline supports only the historical split.

**Reuse is by identity** ([`kilter/identity.py`](../kilter/identity.py)). Training writes
`identity.json` into each run: the resolved config, a hash of each training source file,
the dataset fingerprint (input contents, preprocessing code, filters, and split), the
label and tag files, and the device type. A run is reused only when that identity
matches the request exactly. Each evaluation file records an `"evaluation"` identity: the
checkpoint hash, evaluator version and code, split, dataset, and every sampling setting.
It is rerun when that identity does not match. `--status` lists what differs. Runs made
before identities existed have none, so they are never reused.

**Test is a separate, recorded step.** `final_test.py` never trains. Every requested
run must already be scored on validation. Before it scores anything, it appends the
time, commit, run identities, and your `--criteria` to
`results/final_test/<split>/access.jsonl`, and it refuses to open a split's test set
again without `--reopen`. The family split's test set has not been opened.

Outputs go to `results/model_selection/<split>/` and `results/final_test/<split>/`:
`all_metrics.csv` (every number for every run), `summary.csv` (mean, standard deviation,
minimum and maximum over seeds), `epochs.csv`, `samples_by_grade.csv`, `runs.json` (run
and evaluation identities), and `sweep.json`. On a family split, `likelihood_distant`,
`likelihood_related`, and `likelihood_near_duplicate` give the same numbers per
[similarity band](../data/README.md#splits).

### Historical results

Everything below and in [`results/compare_models/`](../results/compare_models/) was
made before this workflow existed. It used the historical split, quality evaluator
version 1, and scored validation and test together. Variants were then chosen with test
results available, so treat its test numbers as **development evidence**, not a sealed
benchmark. Version 1's `valid` is the conjunction now called `legacy_valid_v1`. It
requires starts below finishes and at least one foot, which the decoding rules do not
guarantee, so campus-style climbs fail it. Its `novel` counted rows removed from
training (split 255) as training climbs ([details](../docs/model.md#evaluation-modes)).

The baseline's three-seed means are 3.721 validation and 3.740 test loss per token,
and 50.59 validation and 50.45 test nats per climb.

Real climbs get shorter as they get harder. From V2 to V11, real held-out climbs
lose 2.2 holds on average. The large model's samples lose 2.2 with decoding rules
and 1.9 without, and the baseline's lose 0.9. Each grade has about 50 samples per seed:

<!-- chart: holds-by-grade -->

### Null grade

All runs use the large model and 8 epochs (see [null grade](../docs/model.md#model)).
Test nats per climb, mean over seeds 42, 43 and 44 (standard deviations are 0.03 to 0.07):

| Null share | Grade given | Scratch | Starts | Starts + feet | Mean |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0% (`climb_v2_d192`) | real | 45.31 | 38.06 | 29.72 | 37.70 |
| 50% (`climb_v2_null_grade`) | real | 45.37 | 38.10 | 29.76 | 37.74 |
| 50% (`climb_v2_null_grade`) | null | 45.98 | 38.57 | 30.16 | 38.23 |
| 100% (`climb_v2_no_grade`) | null | 45.96 | 38.55 | 30.13 | 38.21 |

The 50% model almost matches each specialist in its own mode, so one model can do
both. Knowing the grade is worth only about 0.5 nats per climb.

### Improving the 50% null model

The first three-seed runs always picked their last epoch, so the learning rate ran
out before the model did. About 10% of samples with rules off repeated a hold, and
42% of training rows have a single ascent. Each change below tests one of those
findings, from `climb_v2_null_grade`:

| Model | Change |
| --- | --- |
| `null_16_epochs` | `train.epochs = 16` |
| `null_d256` | width 256, 8 layers, 8 heads (6.6M parameters) |
| `null_ascent_weighted` | `train.ascent_weighting = "log"` |
| `null_rule_loss` | `train.rule_loss = true` |
| `null_rule_16` (chosen) | rule loss and 16 epochs |
| `null_rule_16_d256` | rule loss, 16 epochs, width 256, 8 layers, 8 heads |

Rule-loss models are scored with the same mask (`nll_rules`), which is how all of them
are compared here. Mean nats per climb over seeds 42, 43 and 44, with rules applied:

"Rules-on valid" is version 1's `valid` (`legacy_valid_v1`), not schema validity, which the rules guarantee.

| Model | Validation mean | Test scratch | Test starts | Test starts + feet | Test mean | Rules-on valid (test) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `climb_v2_null_grade` | 37.60 | 45.06 | 37.83 | 29.50 | 37.46 | 96.1% |
| `null_ascent_weighted` | 38.14 | 45.67 | 38.41 | 30.00 | 38.03 | 96.9% |
| `null_d256` | 37.44 | 44.90 | 37.68 | 29.34 | 37.31 | 95.9% |
| `null_16_epochs` | 37.37 | 44.83 | 37.66 | 29.26 | 37.25 | 94.1% |
| `null_rule_loss` | 37.36 | 44.75 | 37.54 | 29.24 | 37.18 | 95.3% |
| `null_rule_16_d256` | 37.30 | 44.77 | 37.58 | 29.16 | 37.17 | 95.9% |
| `null_rule_16` | 37.14 | 44.58 | 37.43 | 29.01 | 37.01 | 94.0% |

`null_rule_16` was chosen on validation, and the website served its best validation
seed, 43, until it moved to the same recipe with [style tags](#style-tags-from-climb-names-and-descriptions)
(`null_rule_16_tags`, also seed 43). It scores 0.46 nats better than `climb_v2_null_grade` on test, but about 2
points fewer of its samples pass the validity checks. Most of its runs stopped
improving between epochs 12 and 15, so more epochs alone are unlikely to help much.
`null_rule_16_d256` stopped early at 11 or 12 epochs, with its best at 9 or 10. It
fits worse than the smaller model, so the extra size stops helping once training is
long enough.

### Hand-labeled hold features

Every hold was labeled by hand in the website's hold labeler
([`data/hold_labels.csv`](../data/hold_labels.csv)): its type and one grip direction.
For most holds the direction is the way you pull. For pinches it is 90° to the
pulling force, either way. `null_rule_16_labels` is `null_rule_16` with those labels added to
each hold's features (`model.hold_labels = "data/hold_labels.csv"`), and nothing else
changed. Only the `type`, `grip` and `on_kickboard` columns are read. Type becomes a
one-hot over 7 types and grip a multi-hot over 16 compass directions, so a hold's
features grow from 28 to 51 columns. `on_kickboard` was already a feature, so it is
only checked against the vocabulary. All 476 holds have a type and exactly one direction:
195 edges, 170 foot chips, 80 jugs, 22 pinches and 9 slopers.

Until 2026-11-26, 53 holds had several directions (every pinch among them, usually two
opposite sides). Each now has one. The old runs also predate the relabeling of holds
1283 and 1298 from edge to pinch. Both versions were trained and are shown below, with
`null_rule_16` retrained under the current code as the control. It reproduced the
historical runs to every digit. The model choice is made on validation, so the table is
validation. Test scratch comes from the [style tag experiment](#tags-make-real-climbs-more-predictable),
which scores the historical test split (development numbers). Mean over seeds 42, 43 and 44,
nats per climb, with rules applied:

| Model | Grip labels | Validation mean | Scratch | Starts | Starts + feet | Rules-on valid | Test scratch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `null_rule_16` | none | 37.14 | 44.70 | 37.60 | 29.14 | 95.0% | 44.58 |
| `null_rule_16_labels` | several directions (old) | 37.12 | 44.67 | 37.57 | 29.12 | 94.3% | 44.56 |
| `null_rule_16_labels` | one direction (2026-11-26) | 37.13 | 44.68 | 37.58 | 29.13 | 94.2% | 44.56 |

The labels make no measurable difference, with either grip scheme. The validation mean
improves by 0.01 nats per climb (0.03 with the old labels). Seed for seed, it is 0.01 and
0.03 worse on seeds 42 and 43 and 0.08 better on seed 44, whose `null_rule_16` run is the
weakest of the three. The spread between seeds is 0.02 to 0.05. Validity is 0.8 points
lower, and its sign changes from seed to seed. Best epochs are the same, 12 to 15. A likely reason is that every hold
already has its own learned embedding, trained on about 300,000 climb rows, so anything
fixed about a hold, such as its type or grip, can already be learned from how it is used.
Labels like these would matter more for holds with few climbs, or for a board
the model has not seen. The labels model was not served. The next section
tests the explanation directly: [`null_rule_16`'s hold representations already
encode most of the labels](#hold-labels-in-the-learned-representations).

## Generation baselines: an LSTM and gradient-boosted trees

```bash
.venv/bin/python experiments/lstm_generator.py        # sweep on validation, then the chosen one on three seeds
.venv/bin/python experiments/xgboost_generator.py     # needs the experiments extra: uv pip install --python .venv/bin/python -e ".[experiments]"
.venv/bin/python experiments/generation_baselines.py  # scores null_rule_16 the same way and compares all three
```

How much of `null_rule_16`'s performance comes from the transformer itself? These two baselines
change only the model. Everything else is the transformer's:

- **Task and data.** The same 303,547 training and 16,936 validation rows (checked against
  `null_rule_16`'s data fingerprint), the same `BOS <given> SEP <rest> EOS` sequences in canonical
  order, the given set drawn from the same mixture by kilter's own `Collator`, and half the rows
  with a null grade.
- **Decoding constraints and scoring.** Each baseline is a next-token model over the transformer's
  vocabulary, `model(tokens, conditions) → logits`, so kilter's own code scores it unchanged:
  `kilter.experiment.evaluate` for nats per climb, with the decoding rules (`nll_rules`) and without,
  and `kilter.sampling.generate`, whose decoding rules are `allowed_tokens`, for samples, checked by
  `kilter.quality`. The samples use the grade and angle cells and prompts of the quality report,
  50 per cell. To check that the sampling loop is the same one, `generation_baselines.py` scores
  `null_rule_16` with it and requires that every check of every sample method equals its run's own
  `quality_validation.json`. All three seeds match exactly.
- **Protocol.** As for the [grading baselines](#models-trained-for-grading): every configuration in
  the script's sweep is trained on seed 42, the one with the lowest validation
  `selection_nll_rules` (the criterion `null_rule_16` was chosen by) is trained on seeds 43 and 44,
  and only then is test scored. Each round of the sweep was chosen after reading the previous
  round's validation scores. On the historical split, test numbers are development numbers, as
  elsewhere on this page.

The two models:

- **LSTM** ([`lstm_model.py`](lstm_model.py)). The transformer with its attention blocks replaced by
  a stacked LSTM: the same tied token embeddings (hold embedding + MLP of the hold's geometry +
  role), the same segment embedding and condition network, and no position embedding. It trains
  with `null_rule_16`'s whole recipe, read from its config: the decoding rules in the loss, AdamW,
  warmup and cosine decay, batch 256, and the checkpoint with the best validation score.
- **XGBoost** ([`xgboost_model.py`](xgboost_model.py)). Trees cannot read a sequence, so each next
  token is predicted from 29 hand-made features of the context (grade, angle, holds per role given
  and placed, where the hands and feet placed so far are, the last placed hold) plus a bag of the
  context's 1,904 (hold, role) tokens. The next token is factored exactly into two classifiers,
  `p(token) = p(role or EOS) × p(hold | role)`: a 5-class role head and a 476-class hold head that
  takes the role as a feature. The hold head uses vector-leaf trees, one tree per round whose leaves
  hold all 476 scores. On a 40,000-climb pilot, one tree per class reached 3.70 nats per hold after
  120 rounds against 3.77 for vector leaves, but scored 10 to 40 times slower, and scoring a
  position needs the hold head for all four roles.

The training rows of the trees come from the same `Collator`, one given set and one null-grade
draw per climb (the transformer draws new ones every epoch). The role head trains on every
training climb. The hold head trains on 80,000 of them (765,000 rows), because its gradients take
476 numbers per row: 100,000 climbs fill a 16 GB GPU, and that configuration ran out of memory at
round 2,000, still improving. Unlike the two neural models, the trees are not trained with the
decoding rules in the loss; they are only scored with them.

### Sweeps

Validation `selection_nll_rules` on seed 42, nats per climb; every row is in
`results/<script>/sweep.csv`:

| Model | Step | Validation |
| --- | --- | ---: |
| LSTM | Start: width 384, 2 layers (2.87M parameters, the transformer has 2.86M), `null_rule_16`'s 16 epochs | 37.71 |
| | Width 512; learning rate 2e-3 | 37.80; 37.87 |
| | Width 320, 3 layers (2.84M) | 37.62 |
| | Every run overfit and stopped early (best epoch 6 to 10 of 16), so: dropout 0.25, or width 512 with dropout 0.3 | 37.69; 37.83 |
| | 10 epochs, so the schedule anneals by the best epoch; with dropout 0.25 too | 37.54; 37.87 |
| | From 10 epochs: 8 epochs, dropout 0.05, width 256 with 4 layers | 37.53 to 37.78 |
| | From 10 epochs: width 384, 3 layers (4.05M) (**chosen**) | 37.49 |
| XGBoost | Tried first: 100,000 climbs, learning rate 0.1. Ran out of GPU memory at round 2,000 | |
| | Start: 80,000 climbs, depth 6, learning rate 0.2 (961 rounds) | 40.74 |
| | Learning rate 0.1 (2,014 rounds) (**chosen**) | 40.44 |
| | Learning rate 0.2, half the features per tree | 40.78 |

The LSTM overfits sooner than the transformer, whose best epochs were 12 to 15 of 16. A shorter
schedule helped and more dropout did not. The last LSTM rounds moved validation by about 0.05 nats,
which is the spread between seeds. The trees gained 0.3 nats from the slower learning rate, at
twice the rounds; a further round was not tried, since each hold head takes about 50 minutes and
the gap to the neural models is ten times larger.

### Results

Nats per held-out climb with the decoding rules (`nll_rules`), real grade unless noted. Mean over
seeds 42, 43 and 44, ± standard deviation:

| Model | Validation mean | Test scratch | Test starts | Test starts + feet | Test mean | Test mean, null grade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `null_rule_16` (transformer) | 37.14 ± 0.05 | 44.58 | 37.43 | 29.01 | 37.01 ± 0.04 | 37.52 |
| LSTM | 37.53 ± 0.04 | 44.96 | 37.71 | 29.50 | 37.39 ± 0.04 | 37.86 |
| XGBoost | 40.47 ± 0.03 | 48.01 | 40.73 | 32.39 | 40.38 ± 0.02 | 40.77 |

**The transformer is best in every mode, by a small margin over the LSTM.** The LSTM is 0.38 nats
per climb behind on test, and every one of its seeds is behind every transformer seed (37.36 to
37.44 against 36.99 to 37.05). The gap is largest when completing a climb from its starts and
some feet (0.49 nats), where the model has to fit holds around given ones later in the canonical
order. One likely reason: attention can look straight back at any given hold, while the LSTM has
to carry them in its state. With a null grade the gap is 0.34.

**The trees are 3.4 nats per climb behind the transformer.** From nothing and without rules they
score 48.36, 2.1 better than the [original baseline](../docs/baseline.md) (50.45). Their features
say where the climb is, but likely too little about how its holds relate, beyond the bag of tokens. Trained without the
rules, they need them less: the rules improve their test mean by only 0.3 nats (40.68 without),
and 91% of their samples from nothing are schema-valid without rules. The transformer and the
LSTM are trained with the rules in the loss, so their rules-off scores (64 and 69 nats) and
rules-off samples (under 1% schema-valid) mean nothing.

Samples on test, 50 per grade and angle cell (459 climbs per seed), with the decoding rules. Shares
are means over seeds; "Holds drop" is mean holds at V2 minus at V11:

| | Real test climbs | Transformer | LSTM | XGBoost |
| --- | ---: | ---: | ---: | ---: |
| From nothing: `legacy_valid_v1` | 96.1% | 94.0% | 94.4% | 96.3% |
| From nothing: starts below finishes | 99.2% | 99.1% | 98.9% | 99.6% |
| From nothing: a foot-only hold | 96.7% | 94.5% | 95.3% | 96.5% |
| From nothing: hand holds new to training | 95.2% | 98.8% | 98.3% | 99.8% |
| From nothing: holds drop, V2 to V11 | 2.18 | 2.68 | 2.71 | 1.45 |
| Completing starts + feet: `legacy_valid_v1` | | 97.6% | 96.7% | 97.7% |

Every sample of all three is schema-valid and finished with EOS, which the decoding rules
guarantee, and almost every one (99.9% or more) is new to training. On the structural checks the
three are alike, and close to real climbs. Where they differ is how the climb responds to the
grade. Real climbs lose 2.2 holds from V2 to V11; the neural models' samples lose 2.7 and the
trees' 1.5, varying from 1.1 to 2.0 between seeds. The largest vertical gap between hand holds
behaves the same way: from V2 to V11 it grows from 0.17 to 0.23 of the board's height in real
climbs, 0.16 to 0.22 for both neural models, and only 0.18 to 0.21 for the trees.

<!-- chart: generation-holds-by-grade -->

<!-- chart: generation-feet-by-grade -->

So the transformer's lead over the LSTM is small and consistent, and both are well ahead of a
model that sees the context only through hand-made features. Most of what `null_rule_16` gets
right comes from the task, the data and the training recipe it shares with the LSTM; the
transformer's architecture adds the last 0.4 nats per climb, with fewer parameters.

**Compute**, on one RTX 4060 Ti:

| Model | Whole sweep | Chosen configuration, per seed |
| --- | ---: | ---: |
| Transformer (`null_rule_16`) | | 25 minutes (16 epochs) |
| LSTM | 2.3 hours (12 runs, four at a time on the GPU) | 7 to 11 minutes (10 epochs, two or four at a time) |
| XGBoost | 2.4 hours (4 runs, one failed), one at a time | 50 minutes, almost all of it the hold head (about 2,200 rounds) |

Scoring one seed on one split, likelihood and samples together, takes 1 to 3 minutes for each model.

### GenClimb, a published generator, retrained on this split

```bash
.venv/bin/python experiments/genclimb_baseline.py   # trains both versions on seeds 42-44, then scores them
```

[GenClimb](https://github.com/dotmstfa/GenClimb) is a published Kilter climb generator (by Mustafa,
under a non-commercial MIT license; its trained model is
[on Hugging Face](https://huggingface.co/stfamod/genclimb-large-quantized)). It is a
sequence-to-sequence transformer: an encoder reads the board and the grade, and a decoder writes the
climb as `p<placement> r<role>` token pairs, in the order the Kilter database stores a climb's holds
(by placement id). The published model was trained on a different set of climbs (at least 5
ascents, quality 2.6 or more, several board sizes, with each climb repeated once per size), with the
first 90% in database order for training, and it is quantized to 8 bits. So its own weights cannot
be scored on this split; [`genclimb_model.py`](genclimb_model.py) reimplements it from its training
script and [`genclimb_baseline.py`](genclimb_baseline.py) retrains it on exactly the rows and split of
`null_rule_16`.

Everything about the model and its training is GenClimb's "large" configuration, with no search:
5 encoder and 5 decoder layers, width 512, 4 heads, feed-forward 1024, dropout 0.15, post-norm, one
shared embedding scaled by √512 with sinusoidal positions, Adam (not AdamW) at learning rate 1e-4
with weight decay 0.0125, batch 32, 8 epochs, no schedule (26.8M parameters). Its published configs
spell the weight decay key `weigh_decay`, which its script cannot read, so the value comes from its
model card. Only the vocabulary is this project's: its 476 holds, the four Kilter role codes, V
grades V0 to V16, and its one board. As for every model here, each run keeps the epoch with the
lowest validation nats per climb (GenClimb keeps its last epoch). Two versions are trained:

- **`genclimb`**, as published: the source is the board and the V grade. GenClimb has no angle input.
- **`genclimb_angle`**: the wall angle added to the source as one more token, so it is conditioned
  like every other model here.

**The same decoding rules, carried over.** GenClimb's own site samples with no rules and retries
when a climb fails a check. Here the transformer's rules are carried over to GenClimb's sequences:
holds by increasing placement id (the counterpart of canonical order, which every GenClimb training
climb follows), a role after each hold, at most 2 starts and 2 finishes, EOS only after a start and a
finish, at most 40 holds, and the same lookahead that keeps a missing start or finish placeable. All
303,547 training climbs pass these rules, so like the transformer's they remove only continuations
that no training climb has. GenClimb cannot be given part of a climb, so only the from-nothing mode
is scored.

Test, from nothing, mean ± standard deviation over seeds 42, 43 and 44. Likelihood is nats per
climb; the samples are 459 per seed at kilter.quality's grade and angle cells, with the decoding
rules except in the last column. "Holds drop" is mean holds at V2 minus at V11:

| Model | With rules | Without rules | `legacy_valid_v1` | Starts below finishes | A foot-only hold | Holds drop | Schema-valid without rules |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real test climbs | | | 96.1% | 99.2% | 96.7% | 2.18 | |
| Transformer (`null_rule_16`) | 44.58 ± 0.07 | — | 94.0% | 99.1% | 94.5% | 2.68 | — |
| LSTM | 44.96 ± 0.02 | — | 94.4% | 98.9% | 95.3% | 2.71 | — |
| XGBoost | 48.01 ± 0.02 | 48.36 ± 0.03 | 96.3% | 99.6% | 96.5% | 1.45 | 91.1% |
| GenClimb, as published | 55.66 ± 0.26 | 58.18 ± 0.47 | 93.3% | 97.1% | 95.7% | 0.57 | 59.7% |
| GenClimb with the angle | 55.91 ± 0.49 | 58.46 ± 0.60 | 95.3% | 97.5% | 97.4% | 0.01 | 61.0% |

The transformer and the LSTM are trained with the rules in the loss, so their rules-off numbers
mean nothing (see [above](#results)).

**GenClimb is far behind every other generator here.** With the decoding rules it scores 55.7 nats
per climb, 11.1 behind the transformer and 7.7 behind the trees. Without them it scores 58.2, also
behind the original small [baseline](../docs/baseline.md) (50.45 without rules), which reads holds in
the same order. Its samples are structurally sound with the rules: 93% to 95% pass the version 1
checks, against 96% of real climbs. Without them, 89% are well formed and 60% schema-valid; its own
site rejects such climbs and samples again.

**It barely responds to the grade.** Real climbs lose 2.2 holds from V2 to V11; the transformer's
samples lose 2.7, GenClimb's 0.6, and the version with the angle none. The model does read its
source: on 6,000 validation climbs (seed 43), giving every climb a grade 6 off costs 0.9 nats per
climb (1.2 with the angle), and the encoder's output differs strongly between V2 and V11. A wrong
angle costs only 0.15 nats, which is why adding the angle changes nothing.

**Why it falls short is not tested here.** Validation stops improving by epoch 3 or 4, at 58 to 59.5
nats without rules, with the training loss level with it, so more epochs would not close the gap.
Likely causes are its recipe (a constant learning rate of 1e-4 with no warmup or decay, on a 10-layer
post-norm encoder-decoder) and its format (a hold and its role as two tokens, no hold geometry, and
an output layer not tied to the embeddings), against the transformer's 2.86M parameters, geometry
features, rule loss and schedule.

Caveats:

- This is GenClimb's method retrained on this data, not its published weights, which were trained on
  other climbs and board sizes and are quantized.
- Weight decay 0.0125 comes from the model card, since the published configs misspell the key.
- GenClimb keeps its last epoch; here, as for every model, the best validation epoch is kept.
- The best epochs vary a lot between seeds (4 to 8), and the seed spread is larger than for the
  other models (0.26 to 0.49 nats).

### Caveats

- The LSTM chosen has 4.05M parameters, against the transformer's 2.86M. The best one of the
  transformer's size, `d320_l3_epochs_10_dropout_0.05` (2.84M), scored 0.05 nats worse on validation.
- The trees' hold head sees about a quarter of the training climbs (80,000 of 303,547), and one
  given set per climb, where the neural models draw a new one every epoch (16 for the
  transformer, 10 for the LSTM). A larger GPU, or training on the CPU, would let them
  use more; the round-2,000 loss of the 100,000-climb run (3.565 nats per hold, against 3.586 at
  80,000) suggests more data helps them a little.
- As everywhere on the historical split, the test set was open during the transformer's
  development, so test numbers are development numbers. Both baselines were chosen on validation.
- `summary.json` in [`results/generation_baselines/`](../results/generation_baselines/) has every
  number for every seed; `results/lstm_generator/` and `results/xgboost_generator/` have each
  sweep and the chosen runs.

## Body-sized convolutions over the board

```bash
.venv/bin/python experiments/conv_transformer.py   # control and sweep on seed 42, then three seeds
```

The transformer reads a climb as a sequence; nothing in it says which holds lie near each other
except what it learns from their coordinates. [`conv_transformer.py`](conv_transformer.py) adds
convolution kernels the size of a climber to `null_rule_16`
([`conv_transformer_model.py`](conv_transformer_model.py) has the model):

- **The board picture.** Holds sit on a lattice of 4 raw units, and a unit is an inch (the 12 x 12
  board is 144 units wide), so a cell is 10.16 cm. The picture is 35 columns (the bolt-on holds and
  the screw-on footholds between them) by 38 rows (the two kickboard rows included), with one
  channel per role. Three rows have no holds; every cell without a used hold is 0.
- **The kernel.** Toe to fingertip, fully extended, is about 1.33 x stature plus about 10 cm for
  pointed toes: about 2.4 m for a 1.75 m climber. Kernels are square (arm span is about stature)
  and odd, to center on a cell: 23 x 23 cells, 2.34 m.
- **Combining them.** At each step the convolution reads the climb so far and gives C detector
  values for a body-sized window around each hold. The transformer's state reads them out per role,
  and the result is added to that hold's logits. So the convolutions say what the climb looks like
  around each candidate, and the transformer, which knows the order, grade, angle and what is still
  needed, says which patterns to favor. The convolution is computed exactly, as a running sum of
  each hold's response, only at the 476 hold cells; a test checks it against `F.conv2d` on the picture.
- **Control.** `transformer` is the same model and training loop with no convolution: exactly
  `ClimbTransformer`, `null_rule_16`'s 2,856,372 parameters. On seed 42 it reproduces `null_rule_16`
  epoch for epoch (best 37.13 at epoch 15, against 37.14).

Everything else is the generation baselines' protocol (above): `null_rule_16`'s rows, split, task
and recipe, the decoding rules in the loss, chosen on seed 42 by validation `selection_nll_rules`.

**Sweep**, seed 42, validation nats per climb with the rules:

| Configuration | Kernel | Channels | Parameters | Best epoch | Validation mean |
| --- | --- | ---: | ---: | ---: | ---: |
| `transformer` (control) | none | | 2,856,372 | 15 | 37.13 |
| `local11_c32` | 11 x 11 (1.1 m) | 32 | 2,896,596 | 15 | 36.96 |
| `body23_c64` | 23 x 23 (2.34 m) | 64 | 3,041,268 | 11 | 36.94 |
| **`body23_c32`** (chosen) | 23 x 23 (2.34 m) | 32 | 2,948,820 | 15 | **36.90** |

The convolution's lead is largest early (a full nat after the first epoch) and settles at about
0.25 from epoch 5 on. `body23_c64` is left out of the chart because it stopped early, at epoch 13:

<!-- chart: conv-validation-by-epoch -->

**Three seeds**, nats per climb with the rules, mean over seeds 42-44 ± standard deviation:

| Model | Validation mean | Test scratch | Test starts | Test starts + feet | Test mean | Test mean, null grade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control (`ClimbTransformer`) | 37.15 ± 0.03 | 44.57 | 37.43 | 29.01 | 37.00 ± 0.03 | 37.52 |
| **`body23_c32`** | **36.90 ± 0.02** | **44.32** | **37.24** | **28.78** | **36.78 ± 0.03** | **37.30** |

**The convolutions help, by 0.22 nats per climb on test and 0.25 on validation**, in every mode
and with a null grade, and every seed of `body23_c32` beats every seed of the control (test 36.75
to 36.81, against 36.97 to 37.04). It was the best generator on this split until the [multi-board models](#one-model-for-kilter-tension-and-moonboard): `null_rule_16`
scores 37.01 ± 0.04 and the style-tag model 37.06 on validation, which this model beats without tags.

**Body size is not shown to matter.** The half-body kernel gets most of the gain (0.17 of 0.23 on
seed 42), and its 0.06 behind the body-sized one is about the spread between seeds. Doubling the
channels did not help either. Some of the gain may be the kernel's sense of which holds are near
each other, at any size up to half a body.

**Samples look the same.** On test, 50 per grade and angle cell, the structural checks are within
seed noise of the control (from nothing: `legacy_valid_v1` 94.1% against 93.5%, a foot-only hold
94.9% against 93.9%). The largest vertical gap between hand holds at V11 is 0.23 of the board's
height for this model on every seed, as for real climbs (0.23), against 0.21-0.23 for the control.
Completing starts and feet, its climbs lose 2.5 holds from V2 to V11 on every seed, against 2.0-2.3
for the control and 2.2 for real climbs. A likelihood gain of this size (about 0.016 nats per scored
token) was not expected to show in these checks: the LSTM is 0.38 nats behind the transformer and
its samples look the same too.

**Cost.** The convolution adds 92,448 parameters (3%) and makes a training step about 3x slower
(0.067 s against 0.021 s alone on an RTX A4500): 51-63 minutes per seed, sharing the GPU, against
26-36 for the control. The website could not serve it as it is: `web/` runs `ClimbTransformer`, and
would need the convolution added to its model and export.

### Hold labels and grading with the convolution model

```bash
.venv/bin/python experiments/hold_label_probes.py --model conv          # and --model conv_control
.venv/bin/python experiments/conv_grading.py
```

Both read `body23_c32` and its control on seeds 42-44, so each difference is the convolution's.
The `null_rule_16` and LSTM rows are the committed results of the same scripts.

**Its hold representations encode the hand-labeled hold types and grip directions much better**
([hold label probes](#hold-labels-in-the-learned-representations), same probes, folds and nulls).
Neither model saw the labels. Mean over seeds ± standard deviation:

| Representation | `null_rule_16` | LSTM | Control | `body23_c32` |
| --- | ---: | ---: | ---: | ---: |
| Type, balanced accuracy: `identity` | 0.729 ± 0.017 | 0.749 ± 0.010 | 0.736 ± 0.007 | **0.800 ± 0.008** |
| Type: `hold_vector` | 0.817 ± 0.013 | 0.762 ± 0.009 | 0.810 ± 0.008 | **0.850 ± 0.012** |
| Type: `context` | 0.605 ± 0.044 | 0.636 ± 0.022 | 0.585 ± 0.041 | **0.703 ± 0.006** |
| Hand type: `hold_vector` | 0.782 ± 0.011 | 0.712 ± 0.011 | 0.756 ± 0.011 | **0.816 ± 0.002** |
| Grip error, degrees: `identity` | 26.5 ± 0.5 | **18.6 ± 0.1** | 27.2 ± 1.4 | 22.3 ± 0.8 |
| Grip: `hold_vector` | 30.4 ± 0.4 | **19.4 ± 0.8** | 30.4 ± 0.2 | 25.0 ± 0.9 |
| Grip: `context` | 31.0 ± 1.4 | 37.5 ± 0.5 | 32.2 ± 2.4 | **23.2 ± 0.6** |

The position and usage controls are the same for every model, and the untrained networks of the
control and `body23_c32` are identical, as they should be. Every seed of `body23_c32` beats every
seed of the control on each row above: type from `context` 0.70-0.71 against 0.55-0.63, and grip
from `context` 23-24 degrees against 30-35. The context read also varies much less between seeds.
The convolution's weights describe offsets between cells, not holds, so this is a change in what the
transformer learned alongside it. One reading, not tested here: with the convolution supplying
where holds sit relative to each other, the hold embeddings carry more of what each hold is. The
LSTM still encodes grip direction best in its embeddings. The figures in
[Hold labels in the learned representations](#hold-labels-in-the-learned-representations) show it
as a third model, next to the transformer and the LSTM.

**It grades slightly better, too** ([`conv_grading.py`](conv_grading.py): `grade_climbs.py`'s
heads, Bayes grader and tests, imported unchanged). The control's MLP read (1.307) reproduces
`null_rule_16`'s (1.303). `conv_board_*` adds the convolution's own view of the finished climb, its
32 detectors averaged and maxed over the hold cells, to the hidden state, which comes before the
convolution. Test RMSE in grades, mean over seeds; differences are against the control, with a 95%
climb-bootstrap interval and Holm-adjusted permutation p-value:

| Read | Control | `body23_c32` | Difference | p (Holm) |
| --- | ---: | ---: | ---: | ---: |
| Ridge on the hidden state | 1.362 | 1.351 | -0.011 [-0.017, -0.004] | 0.011 |
| MLP on the hidden state | 1.307 | 1.298 | -0.009 [-0.015, -0.003] | 0.027 |
| Bayes, from the likelihood | 1.354 | 1.334 | -0.020 [-0.029, -0.012] | 0.0003 |
| MLP on the hidden state and the board read | | **1.292** | -0.014 [-0.020, -0.008] | 0.0003 |

Every read improves on every seed. `conv_board_mlp` was the best frozen-generator grader until the
[multi-board model](#hold-labels-and-grading-with-the-multi-board-model):
level with LightGBM (1.295, p = 1.0), better than the CNN (1.318), and behind the graders trained
for grading, BERT (1.265) and the fine-tuned generator (1.252). The gains are about 1% of the error,
and on climbs with more than 25 ascents none of the differences from the control is significant.
The heatmap in [Grading as a downstream task](#grading-as-a-downstream-task) includes its Bayes
grader and its MLP with the board read.

```bash
.venv/bin/python experiments/conv_finetune_grader.py   # then conv_grading.py again
```

**Fine-tuned end to end, it was the best grader here** until the [multi-board model](#hold-labels-and-grading-with-the-multi-board-model).
[`conv_finetune_grader.py`](conv_finetune_grader.py) fine-tunes `body23_c32` and the control with
[`finetune_grader.py`](finetune_grader.py)'s chosen recipe, unchanged (`ce_wd_0.05`: a distribution
over grades, 10 epochs, the generator at a tenth of the head's learning rate). That script's sweep
of 11 configurations moved validation MSE by at most 2%, so there is no new sweep. Its training,
selection and prediction code ([`graders.py`](graders.py)) is imported unchanged. The head reads
what `finetuned`'s head reads, plus the board read for `body23_c32`, so gradients reach the
convolution too. Test RMSE in grades, mean over seeds, with the same tests (p-values Holm-adjusted
over all 23 comparisons, which include the multi-board model's):

| Grader | Test RMSE | Seeds | Difference from `conv_finetuned` | p (Holm) |
| --- | ---: | --- | ---: | ---: |
| **`body23_c32`, fine-tuned (`conv_finetuned`)** | **1.246** | 1.246, 1.249, 1.242 | | |
| Control, fine-tuned (`control_finetuned`) | 1.251 | 1.254, 1.249, 1.250 | -0.005 [-0.010, -0.001] | 0.043 |
| `null_rule_16`, fine-tuned (`finetuned`) | 1.252 | 1.252, 1.252, 1.251 | -0.006 [-0.010, -0.002] | 0.025 |
| BERT-style encoder, trained for grading | 1.265 | | -0.019 [-0.027, -0.012] | 0.0002 |
| `body23_c32`, frozen, MLP with the board read | 1.292 | | -0.047 [-0.056, -0.036] | 0.0002 |

The control fine-tuned reproduces `null_rule_16` fine-tuned (difference 0.001, p = 1.0), so the
recipe carries over. Against it, the convolution model is better on seeds 42 and 44 and level on
seed 43 (+0.0003): fine-tuning closes about two thirds of the frozen lead (0.005 of 0.014), as the
transformer adapts to grading itself. On climbs with more than 25 ascents it scores 0.993 against
1.008 for the control and 1.013 for `finetuned` (p = 0.10 and 0.009). It costs more to train:
about 16 minutes per seed against 6 for the control, on an RTX A4500 with three runs sharing it.

## One model for Kilter, Tension and MoonBoard

```bash
.venv/bin/python data/multiboard.py download --lock data/multiboard-lock.json   # the pinned snapshots
.venv/bin/python data/multiboard.py prepare
.venv/bin/python experiments/multiboard.py --no-early-stopping --seeds 42 43 44          # transformer
.venv/bin/python experiments/multiboard.py --conv --no-early-stopping --seeds 42 43 44   # with the convolution
```

Every Kilter model here stops improving by epoch 11 to 15 while its training loss keeps falling, and
a wider one is no better: there is more capacity than 303,547 Kilter climbs can fill. Tension and
MoonBoard climbs are the same task on other walls. [`multiboard.py`](multiboard.py) trains one model
on all of them ([`multiboard_model.py`](multiboard_model.py) has the data, model and rules;
[`docs/multi_board.md`](../docs/multi_board.md) the sources and decisions):

- **Data.** [Boardsesh's public snapshots](https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json),
  read by [`data/multiboard.py`](../data/multiboard.py): Tension Board 1, 2 Mirror and 2 Spray, and
  MoonBoard 2016, 2024, Masters 2017 and Masters 2019. They add 355,481 training climbs to Kilter's
  303,547 (659,028 in all), split as Kilter's are: 90/5/5 by a hash of the climb, with training
  climbs whose holds and roles repeat a held-out one on the same layout left out.
- **The Kilter rows are unchanged**: the same tokens, split, duplicates left out and decoding
  rules, checked by [`tests/test_multiboard.py`](../tests/test_multiboard.py), so the Kilter scores
  compare exactly with every other model here.
- **How the boards are told apart.** Each board's holds are their own tokens (Kilter's first, so
  every Kilter token keeps its number). The layout is a condition next to grade and angle. The
  decoding rules allow only the climb's own layout's holds, and no foot role on a MoonBoard, whose
  climbs list no feet.
- **What is shared.** Each hold's embedding is its own vector plus a shared network over its
  position in inches, so a height means the same on every wall; the transformer and output are shared.
- **The convolution** (`--conv`) is `body23_c32`'s, one set of weights for every board. Each climb is
  drawn on its own layout's 4-inch grid: Kilter's own lattice, so a Kilter climb's picture is exactly
  the Kilter-only model's, and Tension's. MoonBoard holds, 7.87 in apart, go to the nearest cell, at
  most 2 in off. A kernel is 92 x 92 in on every board. Tests check it against the Kilter-only
  convolution on Kilter climbs and against `F.conv2d` of the picture on Tension and MoonBoard.
- **Recipe.** `null_rule_16`'s, 16 epochs, keeping the epoch with the lowest Kilter validation
  `selection_nll_rules`. Every run trains all 16 epochs (`--no-early-stopping`), as every Kilter-only
  run here did. The first run, with early stopping, stopped at epoch 10, two epochs after a low at epoch 8, and
  looked 0.07 worse than Kilter alone; trained to the end of the schedule, the same seed is 0.21 better.

**Kilter climbs**, nats per climb with the rules, mean over seeds 42-44 ± standard deviation. The
Kilter-only rows are the [convolution experiment's](#body-sized-convolutions-over-the-board), on the same seeds:

| Model | Trained on | Validation mean | Test scratch | Test starts | Test starts + feet | Test mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Transformer | Kilter | 37.15 ± 0.03 | 44.57 | 37.43 | 29.01 | 37.00 ± 0.03 |
| Transformer | every board | 36.95 ± 0.04 | 44.36 | 37.22 | 28.84 | 36.81 ± 0.03 |
| `body23_c32` | Kilter | 36.90 ± 0.02 | 44.32 | 37.24 | 28.78 | 36.78 ± 0.03 |
| **`body23_c32`** | **every board** | **36.74 ± 0.04** | **44.13** | **37.06** | **28.63** | **36.61 ± 0.02** |

<!-- chart: multiboard-validation-by-epoch -->

**The other boards make a better Kilter model, by about 0.2 nats per climb, with or without the
convolution.** Every seed improves on validation and test: the transformer by 0.13 to 0.26 (paired
over seeds, p = 0.03 on both), `body23_c32` by 0.10 to 0.21 (p = 0.03 on both). The two gains
nearly add: the convolution is worth 0.20 to 0.25 on either data, so the best model, `body23_c32` on
every board, is 0.39 below the Kilter-only transformer on test, and real test climbs are about 1.5
times as likely under it (a geometric mean over climbs). It is the best generator on this split.
Every scratch, starts and starts + feet score moves the same way.

**Longer training does not help.** With the schedule stretched to 24 epochs (`--epochs 24`), Kilter
gets worse on every seed: 37.01 and 36.89 for the transformer, 36.83 and 36.69 for `body23_c32`
(validation and test), 0.06 to 0.09 behind 16 epochs, though still ahead of Kilter alone. Tension
gets worse by 0.16 to 0.50, since the checkpoint follows Kilter validation alone and the smaller
Tension sets overfit first. 32-epoch runs of the Kilter-only convolution model did the same.

**Every layout**, mean over three seeds, nats per climb with the rules. Scores do not compare across
boards: a board whose climbs have more holds scores higher, and MoonBoard climbs have no feet.

| Layout | Training climbs | Transformer, validation | Transformer, test | `body23_c32`, validation | `body23_c32`, test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kilter Original | 303,547 | 36.95 | 36.81 | 36.74 | 36.61 |
| Tension Board 1 | 70,578 | 29.48 | 29.14 | 29.33 | 28.96 |
| Tension Board 2 Mirror | 53,027 | 33.44 | 32.66 | 33.28 | 32.46 |
| Tension Board 2 Spray | 37,746 | 32.51 | 32.72 | 32.34 | 32.52 |
| MoonBoard 2016 | 67,194 | 17.85 | 17.96 | 17.82 | 17.93 |
| MoonBoard 2024 | 26,136 | 21.97 | 21.91 | 21.95 | 21.83 |
| MoonBoard Masters 2017 | 57,700 | 19.78 | 19.80 | 19.71 | 19.75 |
| MoonBoard Masters 2019 | 43,100 | 20.35 | 20.11 | 20.30 | 20.04 |

The convolution helps on every layout: 0.15 to 0.20 on Tension, where holds sit on the same 4-inch
grid as Kilter's, and 0.02 to 0.08 on MoonBoard, whose holds are only placed to the nearest cell.
There is no single-board model for Tension or MoonBoard, so these rows do not say whether sharing
helped those boards.

**Cost.** The other boards' holds add 475,464 parameters (17%), almost all hold embeddings:
3,331,836 for the transformer and 3,424,284 with the convolution. An epoch is 2.2 times the rows, so
training takes about twice as long: 105 minutes per transformer seed and 150 to 190 per
convolution seed, four runs sharing an RTX A4500. The website could not serve these models as they
are: `web/` serves the Kilter-only transformer.

**Caveats.** One recipe, untuned for the larger data: a wider model may now pay. The checkpoint is
chosen on Kilter alone. MoonBoard's grid is approximate in the convolution. The new boards' split is
by climb only, as Kilter's historical split is; the family split was not used here.

### Model size

```bash
.venv/bin/python experiments/multiboard.py --conv --no-early-stopping --d-model 256 --heads 8   # and the other sizes below
```

Every Kilter-only model stopped improving while its training loss kept falling, and a wider one was no
better, so twice the data might let a larger model pay. It does not, and a smaller one does not either.
`body23_c32` on every board at nine sizes, seed 42, the 16-epoch recipe, every epoch trained; nats per
Kilter climb with the rules:

| d_model | Layers | Heads | Parameters | Best epoch | Validation | Test |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 4 | 1,306,588 | 15 | 36.97 | 36.80 |
| 128 | 6 | 4 | 1,703,132 | 15 | 36.83 | 36.67 |
| 192 | 3 | 6 | 2,089,692 | 15 | 36.87 | 36.71 |
| 160 | 6 | 5 | 2,487,932 | 15 | 36.78 | 36.61 |
| 192 | 4 | 6 | 2,534,556 | 15 | 36.78 | 36.63 |
| **192** | **6** | **6** | **3,424,284** | 14 | **36.72** | **36.59** |
| 192 | 8 | 6 | 4,314,012 | 14 | 36.75 | 36.63 |
| 256 | 6 | 8 | 5,751,644 | 14 | 36.81 | 36.69 |
| 256 | 8 | 8 | 7,331,164 | 8 | 36.81 | 36.68 |

The served size, `null_rule_16`'s, is best, and the scores rise either way from it: by 0.06 to 0.25
for smaller models, which underfit (they keep improving to epoch 15), and by 0.03 to 0.10 for larger
ones, which learn faster early (40.1 after one epoch, against 40.5) and then overfit (the largest is
best at epoch 8). The differences near the top, 0.03 to 0.06, are within the spread between seeds
(about 0.07), so sizes from 2.5 to 4.3 million parameters are about level; smaller and larger ones are
clearly worse. The larger models might gain with more regularization than this recipe's,
which was chosen for the served size on Kilter alone; that was not tried. One seed per size, so
no size was run on seeds 43 and 44. Each took about an hour alone on an RTX A4500.

### Hold labels and grading with the multi-board model

```bash
.venv/bin/python experiments/hold_label_probes.py --model multiboard_conv
.venv/bin/python experiments/multiboard_finetune_grader.py
.venv/bin/python experiments/conv_grading.py          # adds the multi-board model to its saved predictions
```

The same scripts as for the [Kilter-only convolution model](#hold-labels-and-grading-with-the-convolution-model),
run on `body23_c32` trained on every board, seeds 42-44, read on the Kilter board through the model the
website serves ([`multiboard_kilter.py`](multiboard_kilter.py): Kilter's tokens, the Kilter layout
fixed). Each comparison is with the Kilter-only `body23_c32` on the same seeds, so each difference is
the other boards'. [`multiboard_finetune_grader.py`](multiboard_finetune_grader.py) fine-tunes it with
`conv_finetune_grader.py`'s recipe, read and code, imported unchanged, and grades Kilter climbs only.

**Hold labels: about the same, with a better context read.** Mean over seeds ± standard deviation:

| Representation | `body23_c32`, Kilter only | `body23_c32`, every board |
| --- | ---: | ---: |
| Type, balanced accuracy: `identity` | **0.800 ± 0.008** | 0.792 ± 0.021 |
| Type: `hold_vector` | **0.850 ± 0.012** | 0.835 ± 0.017 |
| Type: `context` | 0.703 ± 0.006 | **0.740 ± 0.006** |
| Hand type: `hold_vector` | **0.816 ± 0.002** | 0.803 ± 0.024 |
| Grip error, degrees: `identity` | 22.3 ± 0.8 | **21.6 ± 2.9** |
| Grip: `hold_vector` | 25.0 ± 0.9 | **22.2 ± 3.9** |
| Grip: `context` | **23.2 ± 0.6** | 24.6 ± 2.4 |

Only the type read from `context` moves clearly: every seed of the multi-board model (0.735 to
0.747) beats every seed of the Kilter-only one (0.698 to 0.709). The embedding reads differ by less
than the spread between seeds, which is wider for the multi-board model, and grip goes either way.
The `position` and untrained controls differ (type 0.43 and 0.27, against 0.37 and 0.21) because the
multi-board model's position features are in inches over 200, the unit shared by every board, not
the Kilter-only models' units; the `usage` control is the same.

**Grading: better frozen, level fine-tuned.** Test RMSE in grades, mean over seeds; differences are
against the Kilter-only `body23_c32` read the same way, with a 95% climb-bootstrap interval and
Holm-adjusted permutation p-value over all 23 comparisons:

| Read | Kilter only | Every board | Difference | p (Holm) |
| --- | ---: | ---: | ---: | ---: |
| MLP on the hidden state | 1.298 | 1.287 | -0.010 [-0.017, -0.003] | 0.020 |
| Bayes, from the likelihood | 1.334 | 1.319 | -0.015 [-0.023, -0.007] | 0.0015 |
| MLP on the hidden state and the board read | 1.292 | 1.282 | -0.010 [-0.015, -0.005] | 0.0011 |
| Fine-tuned end to end | 1.246 | **1.242** | -0.004 [-0.008, 0.001] | 0.34 |

Frozen, every read improves on every seed, by about as much again as the convolution added
(0.009 to 0.020). The board read with an MLP (1.282) is now the best frozen-generator grader, ahead
of LightGBM (1.295). Fine-tuned, the multi-board model is the best grader here, 0.023 better than
BERT (p = 0.0002), but its lead over the Kilter-only model is within noise: -0.003 and -0.008 on
seeds 42 and 43, level on seed 44, and validation RMSE is the same for both (1.260). Fine-tuning
again closes most of the frozen gap, as the transformer adapts to grading itself. On climbs with
more than 25 ascents only the Bayes grader still differs (-0.032, p = 0.03); fine-tuned, both score
0.993. Fine-tuning took about 5 minutes per seed, sharing the GPU with the probes.

## Hold representations

```bash
.venv/bin/python experiments/hold_embeddings.py
```

Asks what `null_rule_16` learned about holds in each role. Token embeddings are
`hold + geometry + role`, so a projection of the table separates the roles for any
model. Every measure is therefore repeated on an untrained copy. Means over three seeds:

| Measure | Untrained | Trained |
| --- | ---: | ---: |
| Role recognized on unseen holds, position removed | 86% | 78% |
| Same hold in different roles, hidden-state cosine | 0.86 | 0.46 |
| Same role, wall distance vs similarity (Spearman) | -0.21 | -0.65 |
| Hold and role preferences vs real usage (Spearman) | 0.23 | 0.89 |
| Foot share explained by the hold vector (held-out R²) | 0.30 | 0.94 |

Role separation is not learned. What training adds is that a hold's representation
comes to depend on its role, nearby holds grow similar, and foot use is stored in the
hold vectors, mostly through the learned geometry network. The foot share comes from
the training climbs, so this shows what the model stored, not that it generalizes.

## Attention on a climb

```bash
.venv/bin/python experiments/attention_climb.py                                  # Drawing the Priest, 40°
.venv/bin/python experiments/attention_climb.py --name "Drawing the Priest" --angle 45
# A climb set after the training data was collected, read from a newer snapshot kept outside data/raw:
.venv/bin/python data/download.py --latest --raw-dir ~/kilter-latest
.venv/bin/python experiments/attention_climb.py --name "Digital Discomfort" --angle 45 --snapshot ~/kilter-latest
```

What does the model look at when it reads a climb? The widget below shows the attention of
`null_rule_16_tags` (seed 43), the model this website runs, on two climbs; a switch at the top
picks one. The script finds that checkpoint by the hash the website's model was exported from.

- **Drawing the Priest** at 40° (V6, 76,158 ascents) is in the historical split's test set, so the
  model never trained on it.
- **Digital Discomfort** at 45° (V6, 1 ascent) was set on November 22, 2026, a month after the
  catalogue snapshot the model's data comes from (October 21), so it is in none of the splits.
  The script reads it from Boardsesh's November 28 snapshot, kept outside `data/raw` so the
  project's data stays as it is, and selects, decodes and grades it with `data/prepare.py`'s own
  query and functions. It passes every filter the encoded dataset applies, and no climb in the
  data has the same holds.

Each climb is read with its real grade and its style tags (neither has any) in the three
given-hold modes the model is scored in: from nothing, given the starts, and given the starts plus
every other foot.

The model has 6 layers of 6 heads. In each head, every token spreads one unit of attention over
itself and the tokens before it, `softmax(Q Kᵀ / √d)` with the causal mask, and mixes their values
by those weights. The script recomputes the weights from each layer's input and checks that they
rebuild the layer's real output, so they are exactly what the model uses.

How to read it:

- **Heatmap.** Row *i* is the token just read; its cells are how much it attends to each earlier
  token. The model then predicts token *i* + 1. The color uses a square-root scale, so small weights
  stay visible. Underlined tokens are given; the model predicts only after SEP.
- **Board.** The selected row on the climb: the hold just read is ringed, and each hold it
  attends to gets a line and a halo sized by the weight. Attention to BOS and SEP, which are not
  holds, is listed under the board. Below it, the real next token and the model's probability for it.
- **Every layer and head.** The grid shows all 36 heads at once; click one to show it, or pick
  "All" or "Mean" to average.

<!-- chart: attention-climb -->

From nothing, the model gives Drawing the Priest 26.2 nats, against 44.5 for the average test
climb; given the starts, 19.2, and given the starts and two of its feet, 17.3. A few patterns stand
out, for this climb:

- **Layer 1 is local.** Heads 3 and 4 put 85% to 88% of each hold's attention on the hold itself,
  and head 2 puts 58% on the hold just before it (in canonical order, the previous hold of the same
  role, or the last one of the role before).
- **Later layers lean on BOS.** From layer 2 on, many heads send a large share of their attention
  to BOS, up to 55% in some heads. Transformers often use the first token as a resting place
  when a head has nothing useful to add, so a large weight on BOS is better read as "this head is
  mostly idle here" than as information about BOS.
- **Given holds are read.** With the starts and two feet given, the holds the model places spend
  16% to 27% of their attention on the given holds, depending on the layer.

Digital Discomfort is harder for the model: 44.0 nats from nothing, about the average test climb;
30.6 given the starts, and 26.3 given the starts and two of its feet. Most of the gap is its
start. The second start, hold 1492 at the left edge of the board, gets 0.02% (8.5 nats); the
training climbs use that hold as a start in 269 of 339,659 rows, and as a foot in 3,041. The
attention patterns are much the same as for Drawing the Priest:

- **Layer 1 is local.** Heads 3 and 4 put 79% and 88% of each hold's attention on the hold itself.
  Head 2 puts 37% on the token just before it, less than on Drawing the Priest.
- **Later layers lean on BOS** in much the same heads: over the 30 heads of layers 2 to 6, the
  share of each hold's attention on BOS ranks the heads almost the same way for both climbs
  (Spearman 0.92, from nothing).
- **Given holds are read.** With the starts and two feet given, the holds the model places spend
  16% to 23% of their attention on the given holds, depending on the layer.

Attention weights show where information can flow, not what the model does with it: each head's
values are mixed and passed through the rest of the network, so a large weight does not mean that
hold decided the prediction. These are two climbs' patterns, not averages over many climbs.

## Hold labels in the learned representations

```bash
.venv/bin/python experiments/hold_label_probes.py               # the transformer, null_rule_16
.venv/bin/python experiments/hold_label_probes.py --model lstm  # the LSTM generator
```

Adding the hand labels as features did not improve `null_rule_16`
([above](#hand-labeled-hold-features)). This experiment asks whether that is because
the model already knows them. It probes two generators trained on climbs only, which never
saw [`data/hold_labels.csv`](../data/hold_labels.csv): the transformer `null_rule_16`, and
the [LSTM](#generation-baselines-an-lstm-and-gradient-boosted-trees) trained on the same
task. For each of their hold representations, a simple model called a *probe* is fit to
predict the labels from the representation, and then scored on holds it was not fit on. If a
probe beats chance and the controls below, the representation contains that label.

The probes are deliberately linear and small, so a high score means the label can be
read straight out of the representation, not computed by a powerful probe. All three
seeds (42, 43 and 44) of each model are probed, and every number is their mean.

### What is predicted

| Task | Holds | Target | Score |
| --- | ---: | --- | --- |
| Hand-hold type | 306 | edge, jug, pinch or sloper | balanced accuracy (chance 25%) and macro-F1 |
| All five types | 476 | the four above or foot chip | balanced accuracy (chance 20%) and macro-F1 |
| Grip direction | 441 | each hold's one labeled direction, kickboard left out | mean angle between predicted and labeled direction |

Hand-hold type is the main test. A foot chip is easy to find without learning anything,
because 153 of the 170 are screw-on holds and the screw-on flag is one of the models'
position inputs.

Both type scores count each type equally, so the 9 slopers weigh as much as the 195 edges.
**Balanced accuracy** is the mean over types of the share of that type predicted correctly
(its recall); always guessing "edge" scores exactly chance. **Macro-F1** also charges for
false alarms. A type's F1 is `2 TP / (2 TP + FP + FN)`, the harmonic mean of its recall and
its precision (how many holds predicted as that type are that type), and macro-F1 is the
mean over types. Guessing "sloper" for many holds finds the slopers, which balanced accuracy
rewards, but costs precision. Macro-F1 has no fixed chance level, since it depends on the
class sizes and on how often a probe guesses each type, so its baseline is the shuffled-label
probe below.

The angle between two directions is `|((p − l + 180) mod 360) − 180|` degrees, so it
runs from 0° (exact) to 180° (opposite). Every hold has exactly one labeled direction.
For edges, jugs, slopers and foot chips it is the direction you pull. For the 22 pinches
it is 90° to the pulling force, either way, so a pinch's direction is really an axis: 0°
and 180° mean the same pinch. The error does not know that, so a pinch predicted
exactly backwards scores 180° when it is right. The 35 kickboard holds, both rows of foot
chips at the bottom of the board, are left out of the grip task: they are pushed with the feet
against a near-vertical board, and their labeled directions scatter (10 of them point straight
down).

### What is probed

Each representation is one vector per hold. Both models build a hold's token the same way,
from a learned per-hold embedding, a learned geometry network and a role vector, and both
end in a layer norm, so every representation below exists in both. The first three are
controls: they contain position or simple counts, but nothing the model learned. Position
and usage counts do not depend on the model at all.

| Representation | Width | What it is |
| --- | ---: | --- |
| Position | 28 | The models' fixed input features for the hold: x, y, kickboard flag, screw-on flag, and sin/cos of x and y at 6 frequencies. |
| Usage counts | 8 | How many training climbs use the hold as hand, foot, start and finish: `log(1 + count)` for each role, and each role's share of the hold's uses. |
| Untrained model | 192 or 384 | The hold vector below, computed by the same network re-initialized to random weights, as at the start of training. It is a random function of position. |
| Hold embedding | 192 or 384 | The learned per-hold vector, `hold_embedding[h]`. It has no position input, so anything it encodes was learned from the climbs. |
| Hold vector | 192 or 384 | `hold_embedding[h] + geometry(position features of h)`, where `geometry` is the learned two-layer network (linear, GELU, linear). Every token for the hold is this vector plus a role vector, so this is the model's whole static picture of the hold. |
| In-context state | 192 or 384 | The model's final hidden state (after the last layer norm) at each place the hold appears, over 60,000 training climbs read from scratch with their real grade. Each sequence position's mean state is subtracted first, since starts come first and feet last. The states are averaged per hold over all its roles. |

The transformer is 192 wide and the LSTM 384; both are cut to 20 dimensions before probing.

### How the probes work

[How the hold-type probes work](https://claude.ai/artifact/SYvidXFYzoMhqfXR6BkRdw) walks
through the pipeline below in more depth, with a diagram of where each representation is
read from the transformer, every tensor shape, and how the holds are split for fitting
and scoring.

1. **Prepare the features.** Each representation is centered. The wide ones (192 or 384
   columns) are cut to their top 20 principal components (by singular value decomposition,
   which uses no labels). Position and usage counts keep every column: a projection would
   drop low-variance columns such as the screw-on flag. Every column is then scaled to unit
   variance.
2. **Type probe: multinomial logistic regression.** One weight vector per type and a
   bias. The probabilities are `softmax(z · W + b)`, and the fit minimizes
   cross-entropy plus an L2 penalty `λ · ‖W‖² / n`. Each type's examples are weighted
   by `n / (types × count of that type)`, so rare types are not ignored. It is fit with
   L-BFGS (up to 200 iterations, strong Wolfe line search) in double precision.
3. **Grip probe: ridge regression onto a unit vector.** The labeled direction `θ` is
   turned into `(cos θ, sin θ)`, so 350° and 10° are close. Ridge regression predicts
   both numbers with the closed form `W = (ZᵀZ + λI)⁻¹ Zᵀ (Y − mean Y)`, and the
   predicted direction is `atan2` of the two predictions.
4. **Score on held-out holds: cross-validation.** The holds are split into 5 folds.
   Each fold is predicted by a probe fit on the other 4. Type folds are stratified, so
   every fold has the same mix of types. The whole 5-fold run is repeated 5 times with
   new random folds. Each repeat's held-out predictions are scored, by balanced accuracy and
   macro-F1 for type, and the scores are averaged.
5. **Choose the penalty without the test fold: nested cross-validation.** For every
   outer fold, `λ` is picked from 0.01, 0.1, 1, 10 and 100 by a 4-fold
   cross-validation on that fold's training holds only. The pick maximizes balanced
   accuracy for type and minimizes mean angle error for grip. The held-out fold never
   influences its own probe.
6. **Nulls.** The hold-vector probe is refit 20 times per seed on labels shuffled
   across holds, which shows what a probe scores when there is nothing to find. For
   grip there is also a constant guess: always predict the labels' average direction.

### Results

Mean ± standard deviation over the three seeds of each model. The transformer with convolutions,
trained on Kilter alone and on every board, is compared in
[Hold labels and grading with the convolution model](#hold-labels-and-grading-with-the-convolution-model)
and [with the multi-board model](#hold-labels-and-grading-with-the-multi-board-model). Position
differs only for the every-board model, whose hold coordinates are in inches over 200, the unit
shared by every board:

| Representation | Model | Hand-hold type | Hand-hold macro-F1 | All five types | All five macro-F1 | Grip error | Grip within 45° |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Position | Kilter-only models | 21.6 ± 0.6% | 20.0 ± 0.5% | 36.7 ± 0.8% | 35.7 ± 0.6% | 40.8 ± 0.2° | 63.0% |
|  | every board | 28.3 ± 0.5% | 22.2 ± 0.1% | 43.1 ± 0.7% | 38.4 ± 0.8% | 40.8 ± 0.1° | 65.0% |
| Usage counts | every model | 52.9 ± 0.6% | 34.1 ± 0.5% | 61.1 ± 0.2% | 44.8 ± 0.3% | 38.0 ± 0.3° | 62.3% |
| Untrained model | transformer | 22.4 ± 4.9% | 21.3 ± 1.9% | 21.2 ± 3.6% | 21.2 ± 1.7% | 40.5 ± 0.2° | 63.0% |
|  | LSTM | 22.8 ± 2.2% | 21.6 ± 1.3% | 26.4 ± 2.7% | 25.5 ± 1.6% | 40.5 ± 0.3° | 63.5% |
|  | transformer + convolution | 20.2 ± 2.7% | 20.3 ± 0.9% | 21.4 ± 2.6% | 21.6 ± 1.3% | 40.7 ± 0.3° | 63.0% |
|  | transformer + convolution, every board | 25.9 ± 0.7% | 21.9 ± 0.3% | 27.0 ± 1.9% | 24.7 ± 1.5% | 40.6 ± 0.6° | 63.8% |
| Hold embedding | transformer | 75.9 ± 2.6% | 67.3 ± 2.7% | 72.9 ± 1.7% | 65.1 ± 1.7% | 26.5 ± 0.5° | 80.8% |
|  | LSTM | 73.3 ± 1.4% | 65.1 ± 2.1% | 74.9 ± 1.0% | 68.1 ± 1.0% | 18.6 ± 0.1° | 91.7% |
|  | transformer + convolution | 82.1 ± 1.3% | 70.2 ± 1.4% | 80.0 ± 0.8% | 69.6 ± 0.6% | 22.3 ± 0.8° | 86.6% |
|  | transformer + convolution, every board | 81.0 ± 3.9% | 69.2 ± 2.2% | 79.2 ± 2.1% | 68.3 ± 0.4% | 21.6 ± 2.8° | 87.3% |
| Hold vector | transformer | 78.2 ± 1.1% | 67.7 ± 1.3% | 81.7 ± 1.3% | 72.8 ± 0.8% | 30.4 ± 0.4° | 75.8% |
|  | LSTM | 71.2 ± 1.1% | 63.3 ± 2.2% | 76.2 ± 0.9% | 69.6 ± 2.6% | 19.4 ± 0.8° | 90.8% |
|  | transformer + convolution | 81.6 ± 0.2% | 71.3 ± 1.5% | 85.0 ± 1.2% | 76.1 ± 1.2% | 25.0 ± 0.9° | 83.2% |
|  | transformer + convolution, every board | 80.3 ± 2.4% | 68.7 ± 1.6% | 83.5 ± 1.7% | 74.0 ± 1.1% | 22.2 ± 3.9° | 86.7% |
| In-context state | transformer | 51.2 ± 6.6% | 40.9 ± 6.2% | 60.5 ± 4.4% | 52.0 ± 4.3% | 31.0 ± 1.4° | 75.2% |
|  | LSTM | 56.4 ± 0.7% | 46.8 ± 1.1% | 63.6 ± 2.2% | 54.5 ± 1.2% | 37.5 ± 0.5° | 69.3% |
|  | transformer + convolution | 62.7 ± 2.5% | 54.2 ± 3.5% | 70.3 ± 0.6% | 63.2 ± 2.3% | 23.2 ± 0.6° | 86.9% |
|  | transformer + convolution, every board | 66.8 ± 3.4% | 61.2 ± 4.0% | 74.0 ± 0.6% | 69.0 ± 1.4% | 24.6 ± 2.4° | 84.5% |
| Chance | | 25% | | 20% | | | |
| Shuffled labels, mean (95th percentile) | transformer | 25.9% (33.9%) | 21.3% (25.2%) | 20.9% (29.1%) | 16.4% (20.2%) | 40.5° | |
|  | LSTM | 25.4% (33.7%) | 21.1% (25.5%) | 20.9% (29.1%) | 16.5% (20.2%) | 40.5° | |
|  | transformer + convolution | 25.4% (33.7%) | 21.1% (25.4%) | 20.4% (27.9%) | 16.4% (20.2%) | 40.5° | |
|  | transformer + convolution, every board | 25.8% (34.3%) | 21.3% (26.5%) | 19.9% (27.3%) | 16.3% (19.9%) | 40.5° | |
| Constant average direction | every model | | | | | 38.5° | |

<!-- chart: probe-scores -->

**Type is encoded, about equally in both models.** From position alone a probe cannot
tell the hand-hold types apart (22%, chance is 25%), and the untrained networks do no
better. The learned hold embedding reaches 76% for the transformer and 73% for the LSTM,
and the hold vector 78% and 71%, far above the shuffled-label null. They also beat usage
counts (53%), the strongest control. So both models store more than how often each hold is
used in each role, likely which holds are used together, at what grades and angles, and in
what order.

The hold embedding, which has no position input, does about as well as the full hold
vector. The information sits in what each hold learned for itself, not in the geometry
network. The in-context state is weaker and varies more: after the position average is
removed, it mixes the hold with whatever surrounds it. It is 2.5 to 6 points better in the
LSTM than in the transformer, and varies much less between the LSTM's seeds.

Macro-F1 ranks the representations the same way, but every score is lower, mostly
because of slopers. The type weights make the probes guess sloper often, so they find most
of the 9 slopers but raise many false alarms: the transformer's hold vector has a sloper F1
of 35%, against 83% for edges and 87% for pinches. Usage counts lose the most (from 53% to
34% for hand-hold type), since their good sloper recall came mostly from guessing sloper.

On the boards below, each hold on the right is colored by the probe's prediction made
while that hold was held out, for seed 43 of the chosen model. Ringed holds are wrong.
Switch between the models and representations, or to grip to compare labeled and predicted
directions. The model switches on the figures below move together.

<!-- chart: probe-boards -->

Pinches are the easiest hand-hold type: the hold vector recovers 98% of them in the
transformer and 94% in the LSTM, against 55% from usage counts. Edges and jugs are
recovered 69% to 76% of the time by both and are mostly mistaken for each other. Slopers
are the hardest (70% for the transformer, 46% for the LSTM, though with 9 slopers that is
about two holds). Usage counts find slopers well (77%), probably because they are used in
their own way. Holds 1283 and 1298 were labeled edge until they were checked again. Before
that, the transformer's hold-vector, in-context and usage probes had already predicted pinch
for both, which was scored as wrong. They are now labeled pinch.

<!-- chart: probe-confusion -->

The projection below is the hold vector's top two principal components, found
without labels. The first one partly tracks how often a hold is used as a foot. In
two dimensions the types overlap, so this view shows the shape of the space, while
the probes, using 20 dimensions, are the test.

<!-- chart: probe-projection -->

**Grip direction is partly encoded, and much better by the LSTM.** A third of the 441 holds
in the grip task (153) are labeled straight up, and always guessing the average direction is
off by 38.5° on average. The transformer's hold embedding is off by 26.5°, and the LSTM's by
18.6°, with 92% of holds within 45° of the labeled direction against 81%; the LSTM's three
seeds agree to within a degree. Usage counts are off by 38.0°. A likely reason for the gap: the
LSTM can pass what it knows about a hold forward only through its running state, so more of
how the hold is used has to be stored in its own vector, while attention can look back at
the hold when it needs to. The LSTM's in-context state, on the other hand, carries little
direction (37.5°, against 31.0° for the transformer's). Pinches are scored as if their direction were a pull direction (see
[what is predicted](#what-is-predicted)), so these errors slightly understate what the
representations hold.

<!-- chart: probe-grip -->

So the 0.4 nats per climb the LSTM gives up to the transformer do not show up as missing
knowledge about holds. In grading they show up only as a small gap
([The LSTM generator as a grader](#the-lstm-generator-as-a-grader)).

### Caveats

- The labels are one person's, made while looking at the board artwork. The models
  never see images, so whatever they know about type came from the climbs.
- A linear probe finds information that is linearly readable. A score near chance
  does not prove the information is absent, only that it is not stored that simply.
- Slopers (9) and pinches (22) are few, so their per-type scores move by several
  points between seeds.
- The chosen LSTM is the larger model (4.05M parameters and 384 wide, against 2.86M and
  192), though both are cut to the same 20 dimensions.
- Usage counts and the models all come from the same training climbs, and the labels
  were made after training. Nothing about the labels leaked into the models.
- These results use the labels of 2026-11-26, with one grip direction for every hold.
  Before then, 53 holds with several directions (every pinch among them) were left out of
  the grip task, which had 423 holds; the transformer's scores there were 30.6° for the hold
  embedding and 40.0° for usage counts.
- Until 2026-11-28 the grip task also included the 35 kickboard foot chips (476 holds). With
  them every grip error was 3 to 5° larger: 30.4° for the transformer's hold embedding, 23.4°
  for the LSTM's, 41.6° for usage counts and 41.9° for the constant guess. Leaving them out
  changes the random folds of the probes scored after the grip task, so the type scores also
  moved, by up to 1.4 points, within the spread between seeds.

The script writes `summary.json` (every score for every seed, with per-type recall, F1
and confusion matrices) and `holds.csv` (each hold's labels, usage counts, the
projection, and the held-out predictions of seed 43) to
[`results/hold_label_probes/`](../results/hold_label_probes/) for the transformer and
[`results/hold_label_probes_lstm/`](../results/hold_label_probes_lstm/) for the LSTM.

## Style tags from climb names and descriptions

```bash
.venv/bin/python data/export_climb_tags.py      # tags every climb
.venv/bin/python experiments/compare_models.py  # trains null_rule_16_tags
.venv/bin/python experiments/tag_conditioning.py
```

Setters often say how a climb moves in its name or description: "big dyno", "pinchy",
"drop knee to finish". This experiment reads 21 style tags from that text, gives them
to the model next to grade and angle, and asks two questions. Do the tags make real
climbs more predictable? And does turning a tag on change what the model sets the way
real climbs with that tag differ?

Five tags were removed on 2026-11-20: `static`, `cut_loose`, `bump`, `technical` and
`shouldery`. Everything below, including both tag models, was redone with the 21 that remain.

### The tags

[`kilter/climb_tags.py`](../kilter/climb_tags.py) marks a tag when one of its terms
appears as a whole word in the climb's name or setter description and is not negated.
The Kilter data has no style tags of its own, so the text is the only source.

- Ambiguous words (power, cross, finger, throw, pump) count only in descriptions,
  since names are often puns ("Power Nap", "Pinch of Salt").
- A negator (no, not, without, don't, never, sin, sans, kein…) among the 3 words before
  a term cancels it, unless a rule word such as "match" or "feet" sits in between
  ("no matching, just jump" still counts as dynamic).
- Known idioms never count: "pinch of salt", "Achilles heel", "Tension Board",
  "lemon squeezy", "power of".
- `crimp` includes fingery climbs. "Hard for short people" marks a climb `reachy`.

[`data/export_climb_tags.py`](../data/export_climb_tags.py) writes every climb's tags
to `data/training/climb_tags.csv.gz`, and the text behind each tag to
[`results/climb_tags/`](../results/climb_tags/). 16,946 of the 207,175 climbs (8.2%)
mention at least one tag. A tag means the setter mentioned the style; a climb without
it may still have it.

The audit column is 15 random matches per tag read by hand, counting the ones that
really describe the climb. It was done before the last round of idiom fixes, so it is
a floor.

| Tag | Climbs | From description | Audit | What counts |
| --- | ---: | ---: | ---: | --- |
| `dynamic` | 3,535 | 30% | 15/15 | dyno, dynamic, jump, lunge, deadpoint, pogo, double clutch; in descriptions also dino, throw, jeté, salto |
| `campus` | 3,527 | 47% | 15/15 | campus, footless, no feet |
| `pinch` | 2,266 | 20% | 15/15 | pinch, pinchy, pinches; pince, pinza, Zange in descriptions; not "pinch of salt" |
| `crimp` | 1,432 | 28% | 14/15 | crimp, crimpy, edgy, fingery; edges, fingers, réglette, regleta in descriptions |
| `reachy` | 1,345 | 45% | 13/15 | reach, reachy, wingspan, morpho, big moves, tall people, "hard for short people" |
| `jug` | 1,005 | 26% | 13/15 | jug, jugs, juggy; bac, Henkel in descriptions |
| `traverse` | 709 | 22% | 15/15 | traverse, traversing, traversé |
| `body_tension` | 609 | 28% | 12/15 | tension, body tension; not "Tension Board" |
| `crossover` | 488 | 63% | 15/15 | crossover, cross-through, cross to/into; bare "cross" in descriptions |
| `heel_hook` | 481 | 32% | 12/15 | heel, heel hook; talon, talón in descriptions; not "Achilles heel" |
| `undercling` | 420 | 37% | 15/15 | undercling, undies; inversé, Untergriff in descriptions |
| `endurance` | 415 | 35% | 13/15 | endurance, power endurance, 4x4, resistance, stamina; pump in descriptions |
| `short_friendly` | 408 | 41% | 12/15 | shorties, short people, short kings, short friendly, "for the short" |
| `gaston` | 395 | 26% | 12/15 | gaston |
| `compression` | 278 | 14% | 11/15 | compression, compy, compress, squeeze; not "lemon squeezy" |
| `drop_knee` | 247 | 40% | 15/15 | drop knee, dropknee, knee drop, egyptian |
| `toe_hook` | 208 | 52% | 15/15 | toe hook, toehook, toe cam, bicycle |
| `powerful` | 182 | 100% | 14/15 | power, powerful, in descriptions only; not "power endurance" |
| `coordination` | 165 | 34% | 15/15 | coordination, coordo, paddle, run and jump, parkour, comp style, double clutch |
| `lock_off` | 160 | 34% | 15/15 | lock off, lockoff, locky |
| `high_feet` | 160 | 44% | 15/15 | high feet, high foot, high step, rockover |

### How the model uses them

Each climb's tags become a vector of 21 zeros and ones, appended to the grade and angle
features. The model's condition network (linear, GELU, linear) turns grade, angle, the
null-grade flag and the tags into one vector added to every token, so the tags can
change every step of generation. A climb with no tags gets all zeros, the same input
as "tags off". `null_rule_16_tags` is `null_rule_16` with
`model.climb_tags = "data/training/climb_tags.csv.gz"` and nothing else changed,
trained on seeds 42, 43 and 44 by `compare_models.py`. The website serves seed 43, the
lowest validation score of the three (37.02 nats, against 37.07 and 37.08), and lets you
pick tags when generating.

### Tags make real climbs more predictable

Nats per held-out test climb, generated from nothing with the decoding rules and its
real grade, mean of three seeds. "All off" scores the same model with every tag set to
zero. The historical split's test set is used here as before; it was already open during
development, so these are development numbers (see [historical results](#historical-results)).
The tag models were retrained with the 21 tags, and `null_rule_16_tags_labels` again with the
hold labels of 2026-11-26; `null_rule_16` is the historical run.

| Model | Tags given | Tagged climbs (1,415) | Untagged (15,482) | All (16,897) |
| --- | --- | ---: | ---: | ---: |
| `null_rule_16` | none | 42.61 | 44.75 | 44.58 |
| `null_rule_16_tags` | true tags | 41.53 | 44.74 | 44.47 |
| `null_rule_16_tags` | all off | 42.87 | 44.74 | 44.58 |
| `null_rule_16_tags_labels` | true tags | 41.60 | 44.73 | 44.47 |
| `null_rule_16_tags_labels` | all off | 43.01 | 44.73 | 44.59 |

On the 1,415 test climbs that have a tag, giving the model their tags saves 1.35 nats
per climb, and the tagged model beats `null_rule_16` by 1.09. On untagged climbs the
two are about equal (44.74 against 44.75). With every tag turned off, tagged climbs score worse than under
`null_rule_16` (42.87 against 42.61), because the model has learned that no tags means
a typical untagged climb. The hand-labeled hold features add nothing on top of the tags.
With the five tags removed, the tagged climbs are fewer (1,415, from 1,484) and the gain
is the same (1.35 nats, from 1.34).

On validation, every sample from `null_rule_16_tags` is schema-valid, and 96.7% pass the
version 1 checks (`legacy_valid_v1`, which also needs a foot-only hold), against 95.0% for
`null_rule_16`. `tag_conditioning.py` records `schema_valid`, `starts_below_finishes`
and `explicit_feet_present` for each tag separately. That matters most for `campus`,
whose climbs legitimately have no feet.

The gain depends on the tag. Campus (3.8 nats), traverse (2.0) and pinch (1.5) help
most. Tags with fewer than 20 test climbs are left out, and ones with few more give noisy
numbers, including the slightly negative ones for `jug` and `heel_hook`.

<!-- chart: tags-gain -->

### Turning a tag on changes what the model sets

For each tag, 200 grade and angle pairs are drawn from real climbs with the tag. At
each pair the model samples one climb with only that tag on and one with every tag off,
so the two sets differ only in the tag. This is repeated on all three seeds. The
generated climbs are then measured two ways.

1. **A tag recognizer.** One logistic regression per tag on the bag of a climb's
   (hold, role) tokens, trained on the 186,039 training climbs with each tag's examples
   up-weighted to balance them. On the 10,344 test climbs it finds campus (ROC AUC
   0.94), pinch (0.91), traverse (0.90) and undercling (0.87) well. It cannot find
   high feet or body tension (AUC 0.43 and 0.53): those describe how a climb is done,
   which the holds alone do not show.
2. **Plain statistics.** Holds, feet, hand holds, the mean and longest move between
   hand holds ordered by height, the width and height the hand holds span (cm, from the
   board's 12 ft width), and the share of hand holds you labeled pinch, jug, edge or
   sloper, or whose grip points down (undercling) or sideways (sidepull). Each is
   compared with how real climbs with the tag differ from real climbs without it in the
   same grade and angle cell, in standard deviations of the statistic.
   The grip shares read each hold's labeled direction as the way you pull. Since
   2026-11-26 a pinch's direction is 90° to the pull instead, so a pinch you pull
   sideways is labeled about 0° and no longer counts as a sidepull. With that change,
   real `pinch` climbs stand out for sidepulls by 0.38 standard deviations, down from
   1.16, and for underclings by −0.33, from +0.23. No other tag's grip share moved by
   more than 0.23.

<!-- chart: tags-steering -->

Tags the holds can show steer strongly. Turning on `campus` cuts feet from 3.8 to 0.3
per climb, `traverse` widens the hand holds from 141 to 231 cm, and `pinch` raises the
pinch share of hand holds from 7% to 45% (shares use the current hold labels). Across all
21 tags and 13 statistics, the generated changes follow the real differences with a
correlation of 0.84 (0.84 for `null_rule_16_tags_labels` too).

<!-- chart: tags-scatter -->

### Limits

- Tags are sparse. A missing tag does not mean the climb lacks the style, so "all tags
  off" means "a typical untagged climb", not "no dynamic moves".
- Some effects are weaker than in real climbs. Real endurance climbs are 1.7 standard
  deviations longer, but turning the tag on adds only 0.2. The undercling share rises
  about half as much as in real climbs (1.0 standard deviations against 2.1).
- Movement tags such as high feet and body tension cannot be checked from holds alone.
  The model may follow them, but neither test can tell.
- Turning a tag on costs some version 1 validity: 91.9% of samples pass with one tag on,
  against 96.9% with all tags off. Every sample stays schema-valid. Most of the drop is
  `campus` climbs without foot holds, which is what the tag asks for, and most of the rest
  is `traverse` climbs whose starts are not below their finishes.
- The tags come from free text with simple rules, so each carries some noise.

`summary.json` in [`results/tag_conditioning/`](../results/tag_conditioning/) has every
number for every seed, and `examples.json` has generated climbs for a few tags.

## Grading as a downstream task

```bash
.venv/bin/python experiments/grade_climbs.py
```

Predicts a climb's V grade from its holds and angle. The model is frozen and read with
a null grade, so the label cannot leak in. The ridge penalty, MLP epoch and Bayes temperature
are chosen on validation MSE. The same heads and Bayes grader also read the frozen
[LSTM generator](#the-lstm-generator-as-a-grader). Four stronger baselines are trained end to end for grading
alone, on the same rows and split, by their own scripts (see
[Models trained for grading](#models-trained-for-grading)): a BERT-style encoder, the generator
fine-tuned, LightGBM, and a CNN on an image of the board. `grade_climbs.py` reads their test predictions and scores them with
the rest. Every method is scored on four test subsets: every test row,
and the rows whose climb has **more than 5, 10 or 25 ascents** at that angle, where more
climbers agree on the grade. The subsets are nested, and the better-climbed ones have a wider
spread of grades.

| Test subset | Rows | Climbs | Grade variance |
| --- | ---: | ---: | ---: |
| All test rows | 16,897 | 10,344 | 6.66 |
| More than 5 ascents | 3,736 | 2,275 | 8.24 |
| More than 10 ascents | 2,345 | 1,382 | 8.60 |
| More than 25 ascents | 1,247 | 697 | 9.15 |

RMSE (root mean squared error) and MAE (mean absolute error) are in grades; each is the mean
over three seeds of that seed's value. RMSE weighs large misses more heavily than MAE. The
transformer with convolutions comes from [`conv_grading.py`](conv_grading.py) on the same test
rows; its comparisons and tests are in
[Hold labels and grading with the convolution model](#hold-labels-and-grading-with-the-convolution-model),
and the same model trained on every board's in
[Hold labels and grading with the multi-board model](#hold-labels-and-grading-with-the-multi-board-model).

**RMSE** (grades, lower is better)

| Method | All | Over 5 | Over 10 | Over 25 |
| --- | ---: | ---: | ---: | ---: |
| Training mean at that angle | 2.24 | 2.60 | 2.70 | 2.83 |
| Bag of holds, ridge | 1.69 | 1.69 | 1.71 | 1.72 |
| Untrained model, MLP head | 1.55 | 1.42 | 1.40 | 1.35 |
| Bag of holds, MLP head (main baseline) | 1.42 | 1.25 | 1.23 | 1.18 |
| LSTM generator, Bayes over grades, no head | 1.38 | 1.24 | 1.24 | 1.21 |
| LSTM generator, ridge | 1.37 | 1.24 | 1.22 | 1.20 |
| `null_rule_16`, ridge | 1.36 | 1.23 | 1.21 | 1.18 |
| `null_rule_16`, Bayes over grades, no head | 1.35 | 1.19 | 1.18 | 1.14 |
| Transformer + convolution (`body23_c32`), Bayes over grades, no head | 1.33 | 1.17 | 1.16 | 1.13 |
| Transformer + convolution, trained on every board, Bayes over grades, no head | 1.32 | 1.15 | 1.14 | 1.10 |
| CNN on the board image (Heijari 2026), trained for grading | 1.32 | 1.13 | 1.10 | 1.06 |
| LSTM generator, MLP head | 1.31 | 1.14 | 1.10 | 1.07 |
| `null_rule_16`, MLP head | 1.30 | 1.12 | 1.10 | 1.05 |
| LightGBM, bag of holds + geometry | 1.29 | 1.11 | 1.08 | 1.05 |
| Transformer + convolution, MLP head + board read | 1.29 | 1.11 | 1.08 | 1.03 |
| Transformer + convolution, trained on every board, MLP head + board read | 1.28 | 1.10 | 1.07 | 1.02 |
| BERT-style encoder, trained for grading | 1.26 | 1.13 | 1.11 | 1.07 |
| `null_rule_16`, fine-tuned for grading | 1.25 | 1.08 | 1.05 | 1.01 |
| Transformer + convolution, fine-tuned for grading | 1.25 | 1.07 | 1.04 | **0.99** |
| **Transformer + convolution, trained on every board, fine-tuned for grading** | **1.24** | **1.06** | **1.03** | **0.99** |

**MAE** (grades, lower is better)

| Method | All | Over 5 | Over 10 | Over 25 | Within 1 grade, unrounded, all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training mean at that angle | 1.78 | 2.13 | 2.22 | 2.32 | 34.1% |
| Bag of holds, ridge | 1.30 | 1.32 | 1.33 | 1.34 | 47.7% |
| Untrained model, MLP head | 1.18 | 1.09 | 1.08 | 1.04 | 52.6% |
| Bag of holds, MLP head (main baseline) | 1.07 | 0.97 | 0.95 | 0.92 | 57.3% |
| LSTM generator, Bayes over grades, no head | 1.02 | 0.97 | 0.98 | 0.97 | 59.3% |
| LSTM generator, ridge | 1.03 | 0.97 | 0.95 | 0.94 | 58.6% |
| `null_rule_16`, ridge | 1.02 | 0.96 | 0.95 | 0.93 | 58.9% |
| `null_rule_16`, Bayes over grades, no head | 1.00 | 0.93 | 0.93 | 0.91 | 60.4% |
| Transformer + convolution (`body23_c32`), Bayes over grades, no head | 0.99 | 0.92 | 0.91 | 0.90 | 61.2% |
| Transformer + convolution, trained on every board, Bayes over grades, no head | 0.97 | 0.90 | 0.89 | 0.88 | 62.2% |
| CNN on the board image (Heijari 2026), trained for grading | 0.97 | 0.87 | 0.85 | 0.83 | 62.2% |
| LSTM generator, MLP head | 0.97 | 0.88 | 0.86 | 0.85 | 62.2% |
| `null_rule_16`, MLP head | 0.96 | 0.87 | 0.85 | 0.82 | 62.4% |
| LightGBM, bag of holds + geometry | 0.95 | 0.85 | 0.83 | 0.82 | 62.6% |
| Transformer + convolution, MLP head + board read | 0.95 | 0.86 | 0.84 | 0.81 | 63.1% |
| Transformer + convolution, trained on every board, MLP head + board read | 0.94 | 0.85 | 0.83 | 0.81 | 63.4% |
| BERT-style encoder, trained for grading | 0.93 | 0.89 | 0.88 | 0.87 | 63.4% |
| `null_rule_16`, fine-tuned for grading | 0.92 | 0.84 | 0.83 | 0.82 | 65.0% |
| Transformer + convolution, fine-tuned for grading | **0.91** | **0.83** | **0.82** | **0.80** | 65.4% |
| **Transformer + convolution, trained on every board, fine-tuned for grading** | **0.91** | **0.83** | **0.82** | 0.81 | **65.5%** |

The heatmap shows each method's predictions against the true grade, with predictions
rounded to the nearest grade. Each row is one true grade, and its cells show where that
grade's test climbs were predicted. Choose a method and a test subset above it. For
`null_rule_16` with an MLP head, the rounded prediction is exactly right for 35% of all test
climbs and within one grade for 80% (37% and 84% with more than 5 ascents), against 32%
and 76% for the bag of holds. These count rounded predictions, so they are higher than the
table's "within 1 grade, unrounded", which needs the unrounded prediction within one grade. The training mean's prediction depends only on the angle,
so every row falls in the same band, V2 to V7, whatever the true grade.

<!-- chart: grading-confusion -->

Among the methods that read the frozen model, `null_rule_16` with an MLP head is best in every
subset, on both measures. Fine-tuning the same model for grading does better still, in every
subset. The BERT-style encoder and LightGBM come close to the frozen model; they are compared
in [Models trained for grading](#models-trained-for-grading). Every learned
method except the bag of holds with ridge does better on the better-climbed subsets than on
all test climbs, though their grades vary more. The bag of holds with ridge does slightly
worse there, and so does the training mean, which can only guess the average. Ridge and Bayes
on `null_rule_16` beat the bag of holds with an MLP head on all test climbs, but their lead
shrinks as the ascent count rises. Earlier versions of this table used climbs with 5 or more ascents (4,324 rows); the
numbers on all test climbs are unchanged.

### Statistical significance

Each comparison below is the difference in RMSE or MAE between two methods on the same test
rows: method minus reference, as a mean over seeds, so negative means the method is better.

- The interval is a 95% bootstrap interval over test climbs. Climbs are resampled with
  replacement (10,000 times), and all angles of a climb are drawn together, since they are not
  independent.
- The *p*-value is from a two-sided paired permutation test at the climb level. If the two
  methods were equally good, each climb's error difference would be equally likely to be
  positive or negative, so the test flips their signs at random (100,000 times). For MAE it uses
  absolute errors; for RMSE, squared errors (equal RMSE means equal MSE).
- The *p*-values are adjusted with Holm's method for the twenty-one comparisons in each subset and
  measure (the nine below, the nine in [Models trained for grading](#models-trained-for-grading),
  and the three in [The LSTM generator as a grader](#the-lstm-generator-as-a-grader)). A cell shows *p* only when it is
  0.001 or more; every other cell has *p* < 0.001. The smallest value 100,000 permutations can
  show is 0.00001, or 0.00021 after adjustment.

**Difference in RMSE**, method minus reference (negative: the method is better)

| Method | Reference | All | Over 5 | Over 10 | Over 25 |
| --- | --- | ---: | ---: | ---: | ---: |
| `null_rule_16`, MLP head | bag of holds, MLP head | −0.12 (−0.14 to −0.10) | −0.13 (−0.16 to −0.10) | −0.14 (−0.17 to −0.10) | −0.13 (−0.18 to −0.09) |
| `null_rule_16`, Bayes | bag of holds, MLP head | −0.07 (−0.09 to −0.05) | −0.07 (−0.10 to −0.04) | −0.05 (−0.09 to −0.02), *p* = 0.03 | −0.04 (−0.09 to +0.01), *p* = 0.43 |
| `null_rule_16`, ridge | bag of holds, MLP head | −0.07 (−0.08 to −0.05) | −0.03 (−0.06 to 0.00), *p* = 0.28 | −0.03 (−0.06 to +0.01), *p* = 0.77 | 0.00 (−0.05 to +0.05), *p* = 1.00 |
| Untrained, MLP head | bag of holds, MLP head | +0.12 (+0.10 to +0.14) | +0.17 (+0.14 to +0.20) | +0.17 (+0.13 to +0.20) | +0.17 (+0.12 to +0.21) |
| Bag of holds, ridge | bag of holds, MLP head | +0.27 (+0.24 to +0.29) | +0.43 (+0.39 to +0.49) | +0.48 (+0.41 to +0.54) | +0.54 (+0.45 to +0.64) |
| Training mean | bag of holds, MLP head | +0.82 (+0.78 to +0.86) | +1.35 (+1.26 to +1.44) | +1.47 (+1.35 to +1.58) | +1.65 (+1.49 to +1.81) |
| `null_rule_16`, MLP head | `null_rule_16`, Bayes | −0.05 (−0.06 to −0.04) | −0.06 (−0.09 to −0.04) | −0.08 (−0.12 to −0.05) | −0.09 (−0.14 to −0.05) |
| `null_rule_16`, MLP head | `null_rule_16`, ridge | −0.06 (−0.07 to −0.04) | −0.10 (−0.13 to −0.08) | −0.11 (−0.15 to −0.08) | −0.13 (−0.18 to −0.09) |
| `null_rule_16`, MLP head | untrained, MLP head | −0.24 (−0.26 to −0.23) | −0.30 (−0.33 to −0.27) | −0.30 (−0.34 to −0.27) | −0.30 (−0.35 to −0.26) |

**Difference in MAE**, method minus reference (negative: the method is better)

| Method | Reference | All | Over 5 | Over 10 | Over 25 |
| --- | --- | ---: | ---: | ---: | ---: |
| `null_rule_16`, MLP head | bag of holds, MLP head | −0.11 (−0.12 to −0.10) | −0.10 (−0.12 to −0.08) | −0.10 (−0.13 to −0.08) | −0.10 (−0.14 to −0.07) |
| `null_rule_16`, Bayes | bag of holds, MLP head | −0.06 (−0.07 to −0.05) | −0.04 (−0.06 to −0.01), *p* = 0.008 | −0.02 (−0.05 to +0.01), *p* = 0.58 | −0.01 (−0.05 to +0.03), *p* = 1.00 |
| `null_rule_16`, ridge | bag of holds, MLP head | −0.04 (−0.06 to −0.03) | −0.01 (−0.03 to +0.02), *p* = 0.99 | 0.00 (−0.03 to +0.02), *p* = 1.00 | +0.01 (−0.03 to +0.05), *p* = 1.00 |
| Untrained, MLP head | bag of holds, MLP head | +0.11 (+0.10 to +0.12) | +0.13 (+0.10 to +0.15) | +0.13 (+0.10 to +0.16) | +0.11 (+0.08 to +0.15) |
| Bag of holds, ridge | bag of holds, MLP head | +0.24 (+0.22 to +0.25) | +0.35 (+0.31 to +0.39) | +0.38 (+0.33 to +0.43) | +0.41 (+0.34 to +0.49) |
| Training mean | bag of holds, MLP head | +0.72 (+0.69 to +0.75) | +1.17 (+1.09 to +1.25) | +1.27 (+1.17 to +1.38) | +1.40 (+1.24 to +1.56) |
| `null_rule_16`, MLP head | `null_rule_16`, Bayes | −0.04 (−0.05 to −0.03) | −0.06 (−0.08 to −0.04) | −0.08 (−0.10 to −0.05) | −0.09 (−0.13 to −0.06) |
| `null_rule_16`, MLP head | `null_rule_16`, ridge | −0.06 (−0.07 to −0.05) | −0.09 (−0.11 to −0.07) | −0.10 (−0.12 to −0.08) | −0.11 (−0.14 to −0.08) |
| `null_rule_16`, MLP head | untrained, MLP head | −0.22 (−0.23 to −0.20) | −0.23 (−0.25 to −0.21) | −0.23 (−0.26 to −0.20) | −0.22 (−0.26 to −0.18) |

The MLP head on `null_rule_16` beats the main baseline by about 0.1 grades in every subset,
on both measures, and all three seeds agree (`per_seed` in `summary.json`). It also beats
every other way of reading the same model, and the untrained copy by 0.2 to 0.3 grades, so
the gain comes from pretraining, not from the architecture. Ridge and Bayes on `null_rule_16`
beat the baseline significantly on all test climbs, but not on well-climbed ones. Ridge's lead
is not significant from 5 ascents on, on either measure. Bayes's lead is not significant from
10 ascents on for MAE, or with more than 25 ascents for RMSE.

These intervals and tests account for which climbs happen to be in the test set. They don't
account for training randomness: the three seeds are averaged, not resampled. They also
assume the test set played no part in choosing the methods. That holds for the heads (chosen
on validation), but the historical split's test set was seen while the model was developed.

The Bayes grader uses p(climb | grade, angle) from the generative model with a prior
per angle. Errors are largest at both ends of the scale, where labels are noisier or rarer.

<!-- chart: grading-error -->

### Models trained for grading

```bash
.venv/bin/python experiments/bert_grader.py       # sweep on validation, then the chosen one on three seeds
.venv/bin/python experiments/finetune_grader.py
.venv/bin/python experiments/lightgbm_grader.py   # needs the experiments extra: uv pip install --python .venv/bin/python -e ".[experiments]"
.venv/bin/python experiments/cnn_grader.py        # the thesis's configuration on three seeds, no search
.venv/bin/python experiments/grade_climbs.py      # then score every method on test
```

The heads above read a frozen generator. These four baselines are trained for grading only,
to show how much that leaves behind:

- **BERT-style encoder.** A bidirectional transformer over the climb's holds as a set, with no
  positions, a [CLS] token and the angle added at every position. Each hold's input is its
  identity, its role, and an MLP of its geometry features, the same inputs the generator sees
  (no hand-labeled hold types, since `null_rule_16` has none). It is trained from scratch, with
  BERT's masked-hold pretraining on the training rows first in the chosen configuration.
- **`null_rule_16`, fine-tuned.** The generator, read exactly as the frozen probe reads it
  (scratch-mode sequence, null grade, mean and last hidden states plus the angle), with a grade
  head, updating every weight. Seed *s* starts from the generator trained on seed *s*. The
  generator learns at a tenth of the head's rate.
- **LightGBM.** Gradient-boosted trees on the angle, 1,904 bag-of-holds columns (one per hold
  and role) and 38 geometry features: counts per role, spans and means of hand and foot
  positions, and the largest, second-largest and mean gaps between consecutive hands. This is
  the usual strong tabular baseline for a bag of holds.
- **CNN on the board image.** The two-branch CNN of Heijari, *Machine learning-based prediction
  of kilter board climbing routes* (bachelor's thesis, Aalto University, 2026; its Figure 5). Each
  climb is an image with one pixel per hold position, 38 rows by 35 columns, and three channels:
  start and finish holds, hand holds, and foot holds. Four convolutions (64 filters 5×5, then 128,
  256 and 256 filters 3×3), the first three each followed by 2×2 max pooling and batch norm, read
  the image; a 14-unit dense layer reads the angle; the two are joined in a 512-unit layer with an
  L2 penalty and dropout 0.5, and a softmax over grades. It trains as the thesis does: Adam at
  learning rate 0.001, cross entropy, stopping when validation loss has not improved for 18 epochs,
  batch 32 (the thesis gives none, so Keras's default). Like the thesis it grades V0 to V13 only;
  see [the CNN baseline](#a-cnn-on-the-board-image-grades-about-as-well-as-the-frozen-probe).

BERT, the fine-tuned generator and LightGBM use the same 303,547 training and 16,936 validation
rows as the generator; the CNN uses the 303,500 and 16,930 of them graded V0 to V13, and predicts
every test row. Each
script checks that its rows are byte-identical to the generator's training cache. Every
configuration tried is listed in the script and in its `results/<script>/sweep.csv`, in the
order it was added. Each later round was chosen after reading the earlier round's validation
scores, never test. The configuration with the lowest validation MSE on seed 42 is trained on
seeds 43 and 44, and each script writes test predictions once, for `grade_climbs.py` to score.
The neural models keep the epoch with the lowest validation MSE, using weights averaged over
training (EMA), and LightGBM stops early on validation. The CNN has no search: it is the thesis's
configuration, trained on seeds 42, 43 and 44, keeping the epoch with the lowest validation loss.

| Method | Configurations tried | Chosen | Parameters | Validation MSE, three seeds |
| --- | ---: | --- | ---: | --- |
| BERT-style encoder | 24 | d384, 8 layers, 50 epochs of masked-hold pretraining, 12 epochs of grading with a distribution loss | 15.0M | 1.635 to 1.650 |
| `null_rule_16`, fine-tuned | 11 | 10 epochs, distribution loss, generator learning rate 1e-4, head 1e-3 | 3.2M | 1.596 to 1.605 |
| LightGBM | 15 | 63 leaves, learning rate 0.01, 13,000 to 19,000 trees | | 1.728 to 1.734 |
| CNN on the board image | 1 | the thesis's: best epoch 3 to 5 of 21 to 23 | 3.1M | 1.818 to 1.831 |
| `null_rule_16`, MLP head (frozen) | | | | 1.754 to 1.762 |

The "distribution loss" predicts a distribution over the 17 grades, trained with
cross-entropy against the true grade smoothed by a Gaussian (σ = 0.75 grades), and predicts its
mean. It beat plain MSE on a standardized grade for both neural models. The BERT search was
the largest, since it is the baseline built to be as strong as possible. Its gains came mostly
from pretraining: 1.72 on validation without it and 1.64 with it. Differences under about 0.005
in validation MSE are within seed noise.

**What the sweeps found** (validation MSE, seed 42; every row is in `results/<script>/sweep.csv`):

| Method | Step | Validation MSE |
| --- | --- | ---: |
| BERT-style encoder | Start: d256, 6 layers, MSE loss, 30 epochs | 1.767 |
| | Learning rate ×2 or ×½, 60 epochs, d192 with 4 layers | 1.754 to 1.775 |
| | Dropout 0.2; d384 with 8 layers | 1.861; 1.799 |
| | Distribution loss (12 or 30 epochs; the best epoch was 12 or 13 either way) | 1.717 to 1.719 |
| | + lower learning rate, weight decay 0.2, or σ = 1 (one at a time) | 1.704 to 1.707 |
| | + weighting rows by log ascents | 1.743 |
| | + 20 epochs of masked-hold pretraining | 1.668 |
| | + 50 epochs of masked-hold pretraining | 1.646 |
| | + 50 epochs of pretraining, d384 with 8 layers (**chosen**) | 1.641 |
| `null_rule_16`, fine-tuned | Start: MSE loss, generator learning rate 1e-4, head 1e-3, 10 epochs | 1.613 |
| | Generator learning rate 3e-5 or 3e-4 | 1.629 |
| | Train the head alone for 2 epochs first; 20 epochs | 1.622; 1.611 |
| | Distribution loss | 1.597 |
| | + 15 epochs, σ = 1, head learning rate 3e-4, or weight decay 0.05 (**chosen**) | 1.596 to 1.601 |
| | + weighting rows by log ascents | 1.606 |
| LightGBM | Start: 255 leaves, learning rate 0.05 | 1.768 |
| | 1,023 leaves; more data per leaf, stronger L2, or fewer features per tree | 1.763 to 1.796 |
| | 63, 31 or 15 leaves, and 63 leaves with more data per leaf or fewer features | 1.748 to 1.762 |
| | Learning rate 0.02 or 0.01, 15 to 63 leaves (**chosen**: 63 leaves, 0.01) | 1.733 to 1.745 |

Three things carried across methods. The distribution loss beat MSE for both neural models.
Weighting rows by ascents hurt both, perhaps because validation weighs every row equally. And
BERT overfits quickly: with 30 or 60 epochs on offer, most runs without pretraining peaked
between epochs 7 and 14, and the larger model was worse until it was pretrained. The fine-tuned run
chosen is tied with the plain distribution-loss run (1.5965 against 1.5971), well within seed
noise of about 0.005.

**Compute**, on one RTX 4060 Ti (LightGBM on 12 CPU threads):

| Method | Whole sweep | Chosen configuration, per seed |
| --- | ---: | ---: |
| BERT-style encoder | 3.4 hours (24 runs) | 28 minutes, most of it pretraining |
| `null_rule_16`, fine-tuned | 65 minutes (11 runs) | 5 minutes |
| LightGBM | 22 minutes (15 runs) | 4 minutes |
| CNN on the board image | no search | 9 to 10 minutes |

The test RMSE and MAE are in the tables above. These comparisons use the same tests as the
section above, and are adjusted together with its nine comparisons and the LSTM's three.

**Difference in RMSE**, method minus reference (negative: the method is better)

| Method | Reference | All | Over 5 | Over 10 | Over 25 |
| --- | --- | ---: | ---: | ---: | ---: |
| Fine-tuned `null_rule_16` | bag of holds, MLP head | −0.17 (−0.19 to −0.15) | −0.17 (−0.20 to −0.15) | −0.18 (−0.22 to −0.15) | −0.17 (−0.21 to −0.12) |
| BERT-style encoder | bag of holds, MLP head | −0.16 (−0.18 to −0.14) | −0.12 (−0.15 to −0.09) | −0.13 (−0.17 to −0.09) | −0.11 (−0.16 to −0.06) |
| LightGBM | bag of holds, MLP head | −0.13 (−0.15 to −0.10) | −0.14 (−0.17 to −0.12) | −0.15 (−0.19 to −0.12) | −0.13 (−0.17 to −0.09) |
| `null_rule_16`, MLP head | fine-tuned `null_rule_16` | +0.05 (+0.04 to +0.06) | +0.04 (+0.03 to +0.06) | +0.05 (+0.03 to +0.06) | +0.03 (+0.01 to +0.06), *p* = 0.08 |
| `null_rule_16`, MLP head | BERT-style encoder | +0.04 (+0.02 to +0.05) | −0.01 (−0.03 to +0.01), *p* = 1.00 | −0.01 (−0.03 to +0.02), *p* = 1.00 | −0.03 (−0.06 to +0.01), *p* = 0.71 |
| CNN on the board image | bag of holds, MLP head | −0.11 (−0.12 to −0.09) | −0.13 (−0.15 to −0.10) | −0.13 (−0.16 to −0.10) | −0.12 (−0.16 to −0.08) |
| `null_rule_16`, MLP head | CNN on the board image | −0.02 (−0.03 to 0.00), *p* = 0.02 | 0.00 (−0.03 to +0.02), *p* = 1.00 | −0.01 (−0.04 to +0.02), *p* = 1.00 | −0.01 (−0.05 to +0.02), *p* = 1.00 |
| `null_rule_16`, MLP head | LightGBM | +0.01 (−0.01 to +0.02), *p* = 0.24 | +0.01 (−0.01 to +0.03), *p* = 0.51 | +0.02 (−0.01 to +0.04), *p* = 0.81 | 0.00 (−0.04 to +0.03), *p* = 1.00 |
| Fine-tuned `null_rule_16` | BERT-style encoder | −0.01 (−0.02 to −0.01), *p* = 0.001 | −0.05 (−0.06 to −0.04) | −0.05 (−0.07 to −0.04) | −0.06 (−0.08 to −0.03) |

**Difference in MAE**, method minus reference (negative: the method is better)

| Method | Reference | All | Over 5 | Over 10 | Over 25 |
| --- | --- | ---: | ---: | ---: | ---: |
| Fine-tuned `null_rule_16` | bag of holds, MLP head | −0.15 (−0.16 to −0.14) | −0.12 (−0.15 to −0.10) | −0.12 (−0.15 to −0.09) | −0.10 (−0.14 to −0.06) |
| BERT-style encoder | bag of holds, MLP head | −0.13 (−0.14 to −0.12) | −0.08 (−0.11 to −0.06) | −0.08 (−0.11 to −0.05) | −0.05 (−0.09 to −0.01), *p* = 0.11 |
| LightGBM | bag of holds, MLP head | −0.11 (−0.12 to −0.10) | −0.11 (−0.13 to −0.09) | −0.12 (−0.15 to −0.09) | −0.10 (−0.14 to −0.07) |
| `null_rule_16`, MLP head | fine-tuned `null_rule_16` | +0.04 (+0.04 to +0.05) | +0.02 (+0.01 to +0.04), *p* = 0.002 | +0.02 (0.00 to +0.04), *p* = 0.11 | 0.00 (−0.03 to +0.02), *p* = 1.00 |
| `null_rule_16`, MLP head | BERT-style encoder | +0.02 (+0.02 to +0.03) | −0.02 (−0.04 to 0.00), *p* = 0.15 | −0.03 (−0.05 to 0.00), *p* = 0.18 | −0.05 (−0.09 to −0.02), *p* = 0.006 |
| CNN on the board image | bag of holds, MLP head | −0.10 (−0.11 to −0.08) | −0.10 (−0.12 to −0.08) | −0.10 (−0.13 to −0.08) | −0.10 (−0.13 to −0.06) |
| `null_rule_16`, MLP head | CNN on the board image | −0.01 (−0.02 to 0.00), *p* = 0.03 | 0.00 (−0.02 to +0.02), *p* = 0.99 | 0.00 (−0.02 to +0.02), *p* = 1.00 | −0.01 (−0.04 to +0.02), *p* = 1.00 |
| `null_rule_16`, MLP head | LightGBM | +0.01 (0.00 to +0.01), *p* = 0.12 | +0.01 (0.00 to +0.03), *p* = 0.46 | +0.02 (0.00 to +0.04), *p* = 0.58 | 0.00 (−0.03 to +0.03), *p* = 1.00 |
| Fine-tuned `null_rule_16` | BERT-style encoder | −0.02 (−0.02 to −0.01) | −0.04 (−0.05 to −0.03) | −0.05 (−0.06 to −0.03) | −0.05 (−0.07 to −0.03) |

**Freezing costs about 0.05 grades of RMSE.** Fine-tuning `null_rule_16` beats the frozen
probe in every subset on RMSE, by 0.03 to 0.05; the gap with more than 25 ascents is not
significant (*p* = 0.08). On MAE the gap is 0.04 on all test climbs, smaller with more
ascents, and zero with more than 25. The fine-tuned model is the best method in the table in
every subset, on both measures.

**Starting from the generator beats a model built for grading.** The BERT-style encoder has
five times the parameters and had the largest search. It beats the frozen probe on all test
climbs, by 0.04 RMSE and 0.02 MAE, but not on well-climbed ones. From 5 ascents on, the RMSE
differences are not significant, and with more than 25 ascents the frozen probe has the lower
MAE, by 0.05 (*p* = 0.006). The fine-tuned generator beats it in every subset. The encoder
predicts low on average (bias −0.23 grades on all test climbs and −0.45 with more than 25
ascents, against +0.02 and −0.22 for the frozen probe). It also has fewer well-climbed
predictions within one grade (63% against 68%). The error chart by true grade shows where: the encoder
has the lowest error of the four plotted methods from V0 to V4, where most test rows are, and
falls behind the frozen probe at every grade from V6 up.

**Hand-made geometry gets as far as the frozen probe.** LightGBM's gap to the frozen probe is
not significant in any subset, on either measure. Its trees spend about 24% of their gain on
the angle, 17% on the bag-of-holds columns, and the rest on the geometry features, most of
all the distances between consecutive hands. The generator learned features worth as much
without being given them. Hold-by-hold features alone, the bag of holds with an MLP head, are
0.12 to 0.15 grades of RMSE behind both, depending on the subset.

#### A CNN on the board image grades about as well as the frozen probe

The CNN of Heijari (2026) beats the main baseline in every subset, by 0.11 to 0.13 grades of RMSE
and about 0.10 of MAE. The frozen probe on `null_rule_16` is 0.015 grades of RMSE and 0.01 of MAE ahead
of it on all test climbs (*p* = 0.02 and 0.03), and the two are not distinguishable on the
better-climbed subsets. Its RMSE on all test climbs, 1.32, is close to LightGBM's 1.29 (not
tested against it) and behind the fine-tuned generator's 1.25. It overfits early: the
best validation loss came at epoch 3 to 5 of every seed's 21 to 23.

The thesis reports 54% of grades exactly right and 84% within one grade. Read the same way, as its
most likely grade on the 16,891 test rows it can grade (V0 to V13), the CNN here gets 36% and 76%.
The two numbers are not measured on the same thing. The thesis keeps only climbs with more than 3
ascents (about 66,000 rows), and splits its rows 70/5/25 with no mention of keeping a climb's angles
together, so the same climb may be in training and test at different angles, where it often has a
similar grade. Here every row is kept, though 42% have a single ascent and so a noisier grade, and
whole climbs are held out. The 36% is about what the other graders get when their predictions are rounded
(35% for the frozen probe with an MLP head).

The CNN grades only V0 to V13, so on the 6 test rows above V13 (of 16,897) it predicts at most V13.
On the 16,891 test rows up to V13 its RMSE is 1.31 and MAE 0.97.

The caveats above apply here too. The seeds are averaged, not resampled, and the comparisons
assume each method was chosen on validation, which holds for all four.

### The LSTM generator as a grader

The [LSTM generator](#generation-baselines-an-lstm-and-gradient-boosted-trees) is read exactly
like the frozen transformer: the same ridge and MLP heads on the mean and last hidden states
after its final layer norm (plus the angle), with a null grade, and the same Bayes grader on its
likelihood. It is the configuration chosen on validation, seeds 42, 43 and 44, and it trained on
the same rows. Its hidden states are 384 wide, so its heads read 769 inputs against the
transformer's 385. On validation the MLP heads chose epoch 2 or 3, the ridge penalties were
1,000, 1,000 and 1, and the Bayes grader chose a temperature of 1, as the transformer's did. RMSE and MAE are in the tables at the top of this section.

**Difference in RMSE**, method minus reference (negative: the method is better)

| Method | Reference | All | Over 5 | Over 10 | Over 25 |
| --- | --- | ---: | ---: | ---: | ---: |
| LSTM generator, MLP head | bag of holds, MLP head | −0.11 (−0.13 to −0.09) | −0.12 (−0.14 to −0.09) | −0.13 (−0.16 to −0.09) | −0.11 (−0.16 to −0.06) |
| LSTM generator, MLP head | `null_rule_16`, MLP head | +0.01 (0.00 to +0.02), *p* = 0.02 | +0.01 (0.00 to +0.03), *p* = 0.28 | +0.01 (−0.01 to +0.03), *p* = 1.00 | +0.02 (0.00 to +0.05), *p* = 0.32 |
| LSTM generator, Bayes | `null_rule_16`, Bayes | +0.02 (+0.01 to +0.03) | +0.05 (+0.03 to +0.07) | +0.06 (+0.04 to +0.09) | +0.07 (+0.04 to +0.11) |

**Difference in MAE**, method minus reference (negative: the method is better)

| Method | Reference | All | Over 5 | Over 10 | Over 25 |
| --- | --- | ---: | ---: | ---: | ---: |
| LSTM generator, MLP head | bag of holds, MLP head | −0.09 (−0.11 to −0.08) | −0.09 (−0.11 to −0.06) | −0.09 (−0.12 to −0.06) | −0.08 (−0.11 to −0.04) |
| LSTM generator, MLP head | `null_rule_16`, MLP head | +0.01 (+0.01 to +0.02) | +0.01 (0.00 to +0.03), *p* = 0.12 | +0.01 (−0.01 to +0.03), *p* = 0.65 | +0.03 (0.00 to +0.05), *p* = 0.11 |
| LSTM generator, Bayes | `null_rule_16`, Bayes | +0.02 (+0.01 to +0.03) | +0.04 (+0.02 to +0.06) | +0.05 (+0.03 to +0.07) | +0.05 (+0.03 to +0.08), *p* = 0.002 |

**With a head, the LSTM grades almost as well as the transformer.** Its MLP head beats the main
baseline by 0.11 to 0.13 grades of RMSE, depending on the subset, against 0.12 to 0.14 for the
transformer's, and the difference is significant in every subset. The gap between the two MLP
heads is 0.01 to 0.02 grades of RMSE and 0.01 to 0.03 of MAE. It is significant on all test climbs (RMSE *p* = 0.02, MAE
*p* < 0.001), where the three LSTM seeds score 1.309 to 1.315 RMSE against 1.298 to 1.306, but
not on the better-climbed subsets.

**Without a head, it falls further behind.** The LSTM's Bayes grader is 0.02 grades of RMSE worse
than the transformer's on all test climbs and 0.07 worse with more than 25 ascents, significant
in every subset. The Bayes grader uses nothing but the generator's likelihood
p(climb | grade, angle), and there the LSTM is 0.4 nats per climb behind
([generation baselines](#generation-baselines-an-lstm-and-gradient-boosted-trees)). A trained
head can likely make up for a weaker likelihood from the hidden states; the Bayes grader cannot.

The chosen LSTM is the larger model (4.05M parameters against 2.86M). The caveats above apply:
seeds are averaged, not resampled, and the historical test set was seen during development.

## Training curves

```bash
.venv/bin/python experiments/training_curves.py
```

[`training_curves.py`](training_curves.py) draws each trained model's training and validation
curves, from what its chosen configuration logged after every epoch on seeds 42, 43 and 44. The
logs are copied from the git-ignored run folders into
[`results/training_curves/`](../results/training_curves/), with `curves.csv`, and a PNG and PDF figure
per method (`figures/`, and `all.pdf` with every method).

Training and validation share a panel only when they measure the same thing. For the generators,
both are nats per scored hold token with the decoding rules. Training is the per-token loss on the
training mixture of given holds; validation is logged per climb over the three given-hold modes and
converted exactly to per token, using each mode's tokens per climb on the same validation rows
(13.6, 11.9 and 9.4). The graders train on a cross-entropy over grades but are chosen on validation
RMSE, so those get separate panels, and their validation uses averaged (EMA) weights. Training loss
is the mean over each epoch with dropout on, so it starts above validation and crosses it as the
model begins to fit the training rows more closely.

<!-- chart: training-curves -->

The transformer and the convolution model both cross over at about epoch 10 and keep improving on
training afterwards while validation flattens: the best epochs (12 to 15) come just before
validation turns back up. The models trained on every board are drawn too; their training loss
averages over Kilter, Tension and MoonBoard climbs, so it sits below a Kilter-only model's, while
validation is Kilter's. The LSTM, GenClimb, XGBoost, BERT, `null_rule_16` fine-tuned and the CNN
are not drawn yet: their per-epoch logs are only in `runs/` on the machine that trained them, and
running the script there adds them. LightGBM logs no per-round history, and the frozen grade heads
and hold-label probes are not trained by epochs, so they have no curves.

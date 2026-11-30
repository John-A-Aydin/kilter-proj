# Resume: GenClimb baseline (paused 2026-11-29, again later the same day)

## Latest progress (second pause)

- **Step 1 is done.** The faithful version `genclimb` finished on all three seeds; its runs are kept
  (`runs/genclimb_baseline/genclimb_s4{2,3,4}_*`, each with `summary.json`). Best validation nats
  per climb without rules: 58.75 (seed 42, best epoch 4), 57.80 (seed 43, epoch 7), 58.43 (seed 44,
  epoch 8). It is not scored yet; step 3 does that and reuses these runs.
- **Step 2 was interrupted.** `genclimb_angle` was at epoch 4 of 8 on all three seeds when the
  computer was turned off. Those runs restart from scratch (about 2.3 hours, three at a time).
  Determinism checked: seed 42's epoch 1 matched the earlier attempt to every digit.
- **Step 6's tests are written**: `tests/test_genclimb.py` (8 tests, all passing), not committed.
- **Step 5 is drafted**: the setup part of the README subsection is written; it still needs the
  results. The draft is saved in `runs/logs/genclimb_readme_draft.md` (git-ignored); replace its `RESULTS_PLACEHOLDER` with the results and insert it before the "Caveats" of "Generation baselines" in `experiments/README.md`.
- To run steps 2 and 3 together: `runs/logs/genclimb_resume.sh` trains whichever runs are missing
  (it skips finished ones) and then scores everything. Start it with
  `nohup runs/logs/genclimb_resume.sh > runs/logs/genclimb_resume.log 2>&1 &`.
  Move the old `runs/logs/genclimb_genclimb_angle_s4?.log` aside first if you want to keep them.

Work in progress: retraining [GenClimb](https://github.com/dotmstfa/GenClimb) on this project's
split as a generation baseline. Everything else from this session is committed and pushed
(LSTM and XGBoost generators, LSTM hold probes with F1, kickboard left out of the grip task,
LSTM grading, the attention widget). Delete this file once the steps below are done.

## Where things stand

**Uncommitted, on disk (not pushed):**

| File | State |
| --- | --- |
| `experiments/genclimb_model.py` | Done. GenClimb reimplemented from its `genClimb.py`, plus the decoding rules carried over to its sequences (`LegalTokens`). |
| `experiments/genclimb_baseline.py` | Done. Builds the data, trains (`--only NAME --seed N`), scores, writes `results/genclimb_baseline/summary.json`. |
| `experiments/generation_baselines.py` | Edited to add `genclimb` and `genclimb_angle`. **It now fails until `results/genclimb_baseline/summary.json` exists.** |

**Training:** stopped. None of the 6 runs finished (the faithful ones were at epoch 2 to 3 of 8).
The training loop keeps only the best checkpoint, not optimizer state, so a stopped run cannot
resume: it trains again from scratch in the same `runs/genclimb_baseline/<name>_s<seed>_<id>/`
folder. Nothing in `runs/` needs cleaning up.

## What is left

1. **Train the faithful version** (seeds 42 to 44, about 2.3 hours with three sharing the GPU):

   ```bash
   for s in 42 43 44; do
     .venv/bin/python experiments/genclimb_baseline.py --only genclimb --seed $s > runs/logs/genclimb_genclimb_s$s.log 2>&1 &
   done; wait
   ```

2. **Train the angle version** the same way, with `--only genclimb_angle` (about 2.3 hours).
   Run **at most three at a time**: six at once ran out of the 16 GB GPU, because each run keeps
   up to 4 GB reserved after its validation pass.

3. **Score both and write their summary** (minutes; it reuses the finished runs):

   ```bash
   .venv/bin/python experiments/genclimb_baseline.py
   ```

4. **Collate with the other generators** (the transformer's evaluations are cached):

   ```bash
   .venv/bin/python experiments/generation_baselines.py
   ```

5. **Write it up** in `experiments/README.md`, as a subsection of "Generation baselines", plus a
   row in the scripts table at the top. Cover: what GenClimb is and its license; retrained on the
   same rows and split; the two versions; GenClimb's settings unchanged (no search), best epoch
   on validation; the carried-over decoding rules and that every training climb passes them; the
   results next to the transformer, LSTM and XGBoost (nats per climb from nothing with and without
   rules, sample checks, holds drop V2 to V11); the caveats below. The generation charts on the
   website allow 4 series (`web/tests/experiments.test.mjs`), so GenClimb goes in the tables only.

6. **Tests**: add `tests/test_genclimb.py` for the vocabulary, `collate` (SOS/EOS/PAD layout),
   `parse`, and `LegalTokens` (true tokens of a few real climbs are always legal; sampling with the
   rules always ends). Then run every suite:

   ```bash
   .venv/bin/python -m unittest discover -s tests
   cd web && npm test
   # Playwright needs Node 20+; the system has 18, so use VS Code's Electron as node:
   printf '#!/bin/sh\nELECTRON_RUN_AS_NODE=1 exec /usr/share/code/code "$@"\n' > /tmp/node && chmod +x /tmp/node
   PATH=/tmp:$PATH node node_modules/@playwright/test/cli.js test --trace off
   ```

7. **Commit and push** the files above plus `results/genclimb_baseline/` and the regenerated
   `results/generation_baselines/`, then delete this file.

## Decisions already made, and why

- **Same rows and split** as `null_rule_16`: 303,547 training, 16,936 validation, 16,897 test rows,
  checked against its data fingerprint by `generators.load_data`.
- **GenClimb's own settings, no search**: 5 encoder and 5 decoder layers, width 512, 4 heads,
  feed-forward 1024, dropout 0.15, Adam, learning rate 1e-4, weight decay 0.0125, batch 32, 8 epochs.
  The published configs spell the key `weigh_decay`, which their script cannot read (KeyError), so
  0.0125 comes from the model card.
- **Two versions**: `genclimb` as published (source = board and V grade, no angle), and
  `genclimb_angle` with the angle added to the source, since every other method conditions on it.
- **Hold order**: by placement id, which is GenClimb's database order. This project's stored frames
  are already in that order.
- **Checkpoint**: the epoch with the lowest validation nats per climb, as for every other model
  here. GenClimb itself keeps its last epoch.
- **Decoding rules** (`LegalTokens`): increasing placement id (the analogue of canonical order),
  hold then role, at most 2 starts and 2 finishes, EOS only with a start and a finish, at most
  40 holds, with lookahead so a missing start or finish can always still be placed. All 303,547
  training climbs pass them (checked before training).
- **Scoring**: from nothing only (GenClimb cannot be given part of a climb); nats per climb with
  and without the rules; samples at temperature 1, 50 per grade and angle cell, with and without
  the rules, checked by `kilter.quality.summarize`, plus a `well_formed` share.
- **Identity**: a run's identity hashes `genclimb_model.py`. Editing it makes every run train again;
  editing `genclimb_baseline.py` only re-scores.

## Early numbers (not final)

Validation nats per climb without rules, faithful version: 67.1 to 67.3 after epoch 1 and 60.9 to
62.1 after epoch 2. For comparison, the chosen transformer scores 44.7 from nothing with the
rules on validation.

## Reminders

- Use `.venv/bin/python`, never `uv run` or `uv sync`: they replace the CUDA build of torch.
- Each epoch takes about 5 minutes with one run on the GPU and about 17 minutes with three.

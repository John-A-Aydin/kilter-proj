# PointGrade comparison: what to run

This branch (`pointgrade-comparison`) compares our multi-board convolution model against PointGrade
(Stotz et al., arXiv 2609.17770) on PointGrade's own MoonBoard 2016 problems, split and grade
classes. Everything is written and smoke-tested. What's left is to run it on a GPU and commit the
result.

## What it compares

PointGrade reports, on the test split: exact accuracy **54.18%**, within one grade **88.01%**,
macro F1 **0.2750**. Ten classes, V4 to V13.

Their data is the MoonBoardRNN split (Duh and Chang, CS230 2020): 20,157 train / 2,442 validation /
2,497 test MoonBoard 2016 problems. `data/pointgrade_moonboard.py` downloaded it from a pinned
commit, checked SHA-256 hashes, and wrote `data/training/pointgrade/problems.jsonl.gz`. That file is
committed, so there's nothing to download.

Every variant uses the same architecture (`body23_c32` on the multi-board vocabulary, from main) and
the same fine-tuning (`moonboard_grading.py`'s read and recipe, 30 epochs, the checkpoint with the
lowest validation MSE, then the grade decoding chosen on validation accuracy). Seeds 42, 43 and 44.
Seed s fine-tunes pretraining run s.

| Variant | Pretraining | Rows left out of pretraining |
|---|---|---|
| `except_mb2016` | Every board except MoonBoard 2016 (Kilter, Tension 1 and 2, MoonBoard 2024, Masters 2017 and 2019), 16 epochs | all 74,680 MoonBoard 2016 rows |
| `incl_mb2016` | Every board, MoonBoard 2016 included, 16 epochs | 4,987 MoonBoard 2016 rows whose holds and roles match a PointGrade validation or test problem, at any angle |
| `scratch` | None. A random start, trained on PointGrade's training problems only | n/a |

The `incl_mb2016` exclusion matters. The generator is conditioned on grade, so without it pretraining
would see the grades of held-out test problems.

## Steps

```bash
git fetch origin
git checkout pointgrade-comparison
uv sync --frozen            # or use an existing .venv

# 1. Pipeline check, a few minutes: 1 pretraining epoch on 2,000 rows, 1 fine-tuning epoch on 500
.venv/bin/python experiments/pointgrade_comparison.py --smoke
#    should end with a line like {"smoke": "ok", ...}; it writes nothing to results/

# 2. The real run: all three variants, three seeds
mkdir -p logs && .venv/bin/python experiments/pointgrade_comparison.py 2>&1 | tee logs/pointgrade.log
```

**Expected time:** about 13 hours on one RTX A4500. Most of it is the 6 pretraining runs at about
2 hours each. The 9 fine-tunes are short by comparison.

**Outputs:**
- `results/pointgrade_comparison/summary.json`: every seed's scores, plus the mean and standard
  deviation for each variant.
- `runs/pointgrade_comparison/pretraining/` and `runs/pointgrade_comparison/finetune/`: checkpoints,
  not tracked by git.

## Things to know

- **Run every variant in one command.** `summary.json` is written once at the end, with only the
  variants and seeds given on the command line. If you split the work (for example
  `--variants except_mb2016` on one GPU and `--variants incl_mb2016 scratch` on another), finish by
  running the full command once without `--variants`. Finished pretraining runs are found by their
  identity and reused, so that final pass only redoes the fine-tuning (minutes) and writes the
  complete summary.
- **If it stops partway**, rerun the same command. Pretraining runs with a `summary.json` are
  reused. Fine-tunes always rerun, which is cheap.
- **Don't change the scripts while it runs.** Run identities hash the model source files, so an edit
  to `experiments/multiboard_model.py` or `conv_transformer_model.py` makes it retrain from scratch.
  In particular, don't merge `conv-improvements` into this branch: the comparison is meant to use
  main's model.
- **Don't tune anything on test.** The only choices made after training (the checkpoint and the
  grade decoding) are made on PointGrade's validation split.
- `--device auto` uses the first CUDA GPU. To use another, set `CUDA_VISIBLE_DEVICES=1` (or whichever index) before the command.

## When it's done

1. Commit `results/pointgrade_comparison/summary.json` to this branch and push it to
   `origin/pointgrade-comparison`, **not main**.
2. Report the test accuracy, within-one and macro F1 for each variant (mean ± std over the 3
   seeds), next to PointGrade's 54.18% / 88.01% / 0.2750.

For reference: on our own MoonBoard split (not PointGrade's), the fine-tuned multi-board model got
55.4% / 90.4% / 0.324. Those numbers aren't directly comparable to PointGrade's, which is why this
experiment uses their split.

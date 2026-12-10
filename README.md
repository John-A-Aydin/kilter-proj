# Kilter climb generation (CSCE 883 submission)

A transformer that generates climbing-board climbs for a chosen grade and wall angle, either from
nothing or by completing holds you give it. The final model is trained on Kilter, Tension and
MoonBoard climbs together and adds a convolution the size of a climber over a picture of the board.

You can try the trained model in your browser at
[john-a-aydin.github.io/kilter-proj](https://john-a-aydin.github.io/kilter-proj/).

## Quickstart

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and Git. An NVIDIA GPU is strongly recommended
for training (see step 1).

### 1. Install

```bash
git clone --branch CSCE883-Submission https://github.com/John-A-Aydin/kilter-proj.git
cd kilter-proj
uv sync --frozen
```

This installs the CPU build of PyTorch. To train on an NVIDIA GPU, replace it with the CUDA build used for
the results:

```bash
uv pip install --reinstall "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132
```

If your driver is too old for CUDA 13.2, pick another build on [pytorch.org](https://pytorch.org/get-started/locally/).

From here on, run Python as `.venv/bin/python`. Avoid `uv run`, which would reinstall the CPU build.

### 2. Get the data

All climbs come from [BoardSesh's public board snapshots](https://github.com/boardsesh/boardsesh/blob/main/docs/data/board-snapshots-dataset.md):
nightly SQLite files of each board's climbs, per-angle ascent statistics and grades.

The converted training data is already in the repository, so cloning in step 1 downloaded it:

| File | Contents |
| --- | --- |
| `data/training/climbs.jsonl.gz` | 339,659 Kilter Original climb–angle rows (holds, roles, grade, angle) |
| `data/training/hold_vocabulary.csv` | The Kilter board's 476 holds and their positions |
| `data/training/multiboard/` | Tension Board 1, 2 Mirror and 2 Spray, and MoonBoard 2016, 2024, Masters 2017 and Masters 2019 climbs, and each board's hold positions |

This committed copy is the exact data behind every result. [data/README.md](data/README.md) explains how it
was built from the raw snapshots.

### 3. Train the final model

```bash
.venv/bin/python experiments/multiboard.py --conv --no-early-stopping
```

This trains the final model, `multiboard_conv` (`body23_c32`), on every board for 16 epochs with seed 42. It
then scores it on each board's validation and test climbs. On an RTX 4060 Ti (16 GB) it takes about three
hours.

| Output | Where |
| --- | --- |
| Checkpoint (best Kilter validation epoch) | `runs/multiboard/multiboard_conv_nostop_s42_<id>/best.pt` |
| Per-epoch training log | `runs/multiboard/multiboard_conv_nostop_s42_<id>/metrics.jsonl` |
| Scores on every board | `results/multiboard/summary_conv_nostop.json` |

The summary replaces the committed one. The reported numbers are means over three seeds: add
`--seeds 42 43 44` to reproduce them (Kilter test: 36.61 nats per climb). To check the pipeline in a few
minutes first, add `--smoke` (one epoch on 3,000 rows; it writes nothing to `results/`).

## Repository layout

| Path | Contents |
| --- | --- |
| [`kilter/`](kilter/) | Data encoding, the transformer, training, sampling and evaluation |
| [`experiments/`](experiments/README.md) | One script per experiment; [`multiboard.py`](experiments/multiboard.py) trains the final model |
| [`data/`](data/README.md) | The committed training data and the scripts that built it |
| [`results/`](results/) | Each experiment's committed outputs |
| [`docs/`](docs/) | Write-ups of the [model](docs/model.md), the [baseline](docs/baseline.md) and the [multi-board model](docs/multi_board.md) |
| [`tests/`](tests/) | Python tests |
| [`web/`](web/README.md) | The website that runs the model in the browser |

# Kilter climb generation

A transformer that generates climbs for the Kilter Board (Original, 12×12), conditioned
on a numeric V grade and the wall angle. It can generate a climb **from nothing**, or
**complete one from given holds**, such as your start holds plus some feet.

**Try it at [john-a-aydin.github.io/kilter-proj](https://john-a-aydin.github.io/kilter-proj/).**
The [web interface](web/README.md) runs the model in your browser and can light the
climb up on a real board over Bluetooth. Its **Experiments** tab presents every result.

On held-out test climbs, the large model scores **45.31 nats per climb** from scratch,
against **50.45** for the [baseline](docs/baseline.md), with no decoding rules (means
over three seeds). Completing a real climb's starts plus every other foot passes the
structural checks 98% of the time, against 11% for the baseline. Those checks (no
repeated hold, 1–2 starts and finishes, starts below finishes, at least one foot) are
not evidence that a climb is climbable. Two generation baselines trained on the same task
and data, and decoded with the same rules, trail the chosen transformer `null_rule_16`
(37.01 test nats per climb, mean over the three given-hold modes): an LSTM scores 37.39 and
XGBoost 40.38. [GenClimb](https://github.com/dotmstfa/GenClimb), a published Kilter generator retrained
on the same split, scores 55.7 nats from nothing against the transformer's 44.6
([generation baselines](experiments/README.md#generation-baselines-an-lstm-and-gradient-boosted-trees)).
Adding convolutions the size of a climber over a picture of the board lowers the transformer's
score to 36.78, against 37.00 for the same transformer trained the same way without them, and its
hold representations encode hand-labeled hold types and grip directions better
([body-sized convolutions](experiments/README.md#body-sized-convolutions-over-the-board)).
Training it on Tension and MoonBoard climbs as well lowers that to 36.61
([one model for every board](experiments/README.md#one-model-for-kilter-tension-and-moonboard)).
The website serves that model, seed 42, on the Kilter board
([`experiments/export_multiboard_web.py`](experiments/export_multiboard_web.py)). It takes no
style tags; the earlier served model, `null_rule_16_tags`, did. See
[docs/model.md](docs/model.md) for the model and [experiments/](experiments/README.md)
for every result.

## Repository layout

| Path | Contents |
| --- | --- |
| [`data/`](data/README.md) | Download, convert, and validate the Kilter catalogue |
| [`data/training/`](data/README.md#committed-training-data) | The committed training data: every climb–angle row's holds, grade, and name, plus the hold vocabulary |
| [`data/splits/`](data/README.md#splits) | Versioned split manifests, such as the family-separated `family_v1` |
| [`kilter/`](kilter/) | The climb transformer: data encoding, model, training, sampling, evaluation, web export |
| [`kilter/baseline/`](kilter/baseline/) | The original transformer, kept as the comparison baseline |
| [`configs/`](configs/) | Training configs (`climb.toml`, `climb_null_grade.toml`, `baseline.toml`, `null_rule_16.toml`, and `null_rule_16_tags.toml`, the recipe the website served before the multi-board model) |
| [`experiments/`](experiments/README.md) | One script per experiment, including the LSTM and XGBoost generation baselines |
| [`results/`](results/) | Each experiment's committed outputs, in `results/<script name>/` |
| [`docs/`](docs/) | Write-ups of the [model](docs/model.md) and the [baseline](docs/baseline.md) |
| [`tests/`](tests/) | Python tests for both models |
| [`web/`](web/README.md) | The website: the climb tool and the experiments page |
| [`wireframe/`](wireframe/README.md) | Prototype: 3D climber wireframes from beta videos, placed on the board |
| [`.github/workflows/`](.github/workflows/) | Publishes `web/` to GitHub Pages on every push to `main` |

The data needed to train every model and to build the website's similar-climb lookup is
committed in [`data/training/`](data/README.md#committed-training-data) (about 20 MB), so
no download is needed. Other generated files stay out of Git: the raw and full processed
catalogue under `data/`, encoded datasets under `data/cache/`, and training runs under `runs/`.

## Quick start

From the repository root, using Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen

# Train the default model, then generate from it.
uv run --frozen python -m kilter train
uv run --frozen python -m kilter sample runs/<run>/best.pt --grade 5 --angle 40 --count 3
uv run --frozen python -m kilter sample runs/<run>/best.pt --grade 5 --angle 40 \
  --given 1176:start --given 1192:start --given 1091:foot
```

The lockfile installs CPU PyTorch, so a GPU is not required. With the existing
environment, `.venv/bin/python` can replace `uv run --frozen python`. The default device
is CUDA when available, otherwise CPU; installing a CUDA build of PyTorch is required
to use an NVIDIA GPU. Each training run gets its own timestamped folder under `runs/`.
[docs/model.md](docs/model.md#commands) lists every command.

To run the website locally with the committed model:

```bash
cd web && npm ci && npm run build && npm start
```

## Tests

```bash
uv run --frozen python -m unittest discover -s tests
uv run --frozen python -m unittest discover -s data -p 'test_*.py'
cd web && npm test && npx playwright test
```

"""A CNN grading climbs from an image of the board: the model of Heijari (2026), as a grading baseline.

Heijari, L. "Machine learning-based prediction of kilter board climbing routes", bachelor's thesis,
Aalto University, 2026 (section 3.3.3 and Figure 5). It grades Kilter Board climbs with a two-branch
CNN, which it found better than logistic regression and a decision tree. This script rebuilds that
CNN and trains it on exactly the rows and split of the other graders (experiments/graders.py has
the protocol): all 303,547 training rows, the 16,936 validation rows, and test predicted once.

**Input.** Each climb is an image with one pixel per hold position and three channels, as in the
thesis: start and finish holds, hand holds, and foot holds (1 where the climb uses the hold in that
role). Holds sit on a lattice of 4 raw board units, so the image is 38 rows by 35 columns, top of the
board first, and no two holds share a pixel. The thesis images were 36 by 42 and left out the two
kickboard rows of foot holds, which its data coded differently; here they are included. The second
input is the wall angle, as angle / 90 (the thesis does not say how it scaled it).

**Network** (the thesis's Figure 5, in PyTorch with Keras's defaults):

- image branch: Conv 64 (5x5, same padding, ReLU), max-pool 2, batch norm; Conv 128 (3x3, ReLU),
  max-pool 2, batch norm; Conv 256 (3x3, ReLU), max-pool 2, batch norm; Conv 256 (3x3, ReLU), batch
  norm; flatten (4 x 4 x 256 = 4,096 values here);
- angle branch: Dense 14, ReLU;
- concatenate, Dense 512 (ReLU, L2 penalty 0.005 on its weights, added to the loss as Keras does),
  dropout 0.5, and a softmax over the grades.

Keras's defaults are kept where PyTorch's differ: Glorot-uniform weights and zero biases, batch norm
momentum 0.99 (PyTorch 0.01) and epsilon 1e-3, Adam epsilon 1e-7.

**Training**, as in the thesis: Adam at learning rate 0.001, sparse categorical cross entropy, up to
200 epochs, stopping when validation loss has not improved for 18. The batch size is not stated, so
it is Keras's default, 32. Like the thesis, it predicts 14 grades, V0 to V13: it trains and is
validated on the rows up to V13, which leaves out 47 training and 6 validation rows of V14 to V16.
It predicts every test row, so it is scored on the same rows as every other grader; on the 6 test
rows above V13 it can predict at most V13. One change, so it is chosen like every other grader
here: it keeps the epoch with the lowest validation loss (Keras's early stopping keeps the last one
unless told otherwise).
There is no search: the thesis's configuration is trained once per seed, on seeds 42, 43 and 44.

**Prediction.** For RMSE and MAE, the predicted grade is the mean of the softmax over grades, the
readout of every other grader here trained with a distribution over grades. The thesis reports the
most likely grade instead, so that is reported too: its exact and within-one-grade accuracy.

Outputs in results/cnn_grader/: summary.json (each seed's epochs and validation scores, and its test
scores on the 16,891 test rows up to V13, including the thesis's accuracies) and test_predictions.npz
(every test row), which grade_climbs.py reads as the method ``cnn``.

    .venv/bin/python experiments/cnn_grader.py
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from kilter.config import resolve_device, write_json  # noqa: E402
from kilter.data import FINISH, FOOT, HAND, START, Board, load_arrays, prepare  # noqa: E402
from kilter.identity import canonical, digest, file_sha256  # noqa: E402
from graders import GENERATOR, SEEDS, generator_data_config, rows_sha256, same_rows_as_generator  # noqa: E402

TRAIN, VALIDATION, TEST = 0, 1, 2
# Grades V0 to V13, as in the thesis. Rows above V13 (47 training, 6 validation, 6 test) are left
# out of training and validation; every test row is still predicted, so the CNN is scored on the same
# rows as every other grader, and can predict at most V13 on the 6 test rows above it.
MAX_GRADE = 13
GRADES = MAX_GRADE + 1
RUNS = ROOT / "runs" / "cnn_grader"
OUTPUT = ROOT / "results" / "cnn_grader"
EVAL_BATCH = 4096
# Image channel of each role: start and finish together, hands, feet (the thesis's red, green, blue).
CHANNEL = {START: 0, FINISH: 0, HAND: 1, FOOT: 2}


@dataclass(frozen=True)
class CNNConfig:
    """The thesis's settings; ``name`` labels the configuration in grade_climbs.py's records."""
    name: str = "heijari_2026"
    batch_size: int = 32
    learning_rate: float = 0.001
    max_epochs: int = 200
    patience: int = 18
    l2: float = 0.005
    dropout: float = 0.5


class Images:
    """Turns padded hold-token rows into 3 x rows x columns images, one pixel per hold position."""

    def __init__(self, board, device):
        with (ROOT / "data" / "training" / "hold_vocabulary.csv").open(newline="") as source:
            by_hold = {int(r["hold_token"]): (int(r["raw_x"]), int(r["raw_y"])) for r in csv.DictReader(source)}
        xs = np.array([by_hold[h][0] for h in board.holds])
        ys = np.array([by_hold[h][1] for h in board.holds])
        step = 4
        self.columns = int((xs.max() - xs.min()) // step + 1)
        self.rows = int((ys.max() - ys.min()) // step + 1)
        column = (xs - xs.min()) // step
        row = (ys.max() - ys) // step  # the top of the board is the first row
        if len(set(zip(row.tolist(), column.tolist()))) != len(board.holds):
            raise ValueError("Two holds share a pixel")
        self.pixel = torch.as_tensor(row * self.columns + column, device=device)
        self.channel = torch.as_tensor([CHANNEL[r] for r in range(4)], device=device)

    def __call__(self, tokens):
        """``tokens``: (batch, length) hold tokens, 0 for padding."""
        batch = tokens.shape[0]
        real = tokens >= 4
        hold, role = (tokens - 4).clamp(min=0).div(4, rounding_mode="floor"), (tokens - 4).clamp(min=0) % 4
        index = self.channel[role] * self.rows * self.columns + self.pixel[hold]
        image = torch.zeros(batch, 3 * self.rows * self.columns, device=tokens.device)
        image.scatter_(1, torch.where(real, index, 0), real.float())
        return image.view(batch, 3, self.rows, self.columns)


class HeijariCNN(nn.Module):
    """Figure 5 of the thesis: an image branch, an angle branch, and a dense classifier."""

    def __init__(self, config, rows, columns):
        super().__init__()
        norm = lambda width: nn.BatchNorm2d(width, eps=1e-3, momentum=0.01)  # Keras's defaults
        self.image = nn.Sequential(
            nn.Conv2d(3, 64, 5, padding="same"), nn.ReLU(), nn.MaxPool2d(2), norm(64),
            nn.Conv2d(64, 128, 3, padding="same"), nn.ReLU(), nn.MaxPool2d(2), norm(128),
            nn.Conv2d(128, 256, 3, padding="same"), nn.ReLU(), nn.MaxPool2d(2), norm(256),
            nn.Conv2d(256, 256, 3, padding="same"), nn.ReLU(), norm(256), nn.Flatten())
        flat = 256 * (rows // 8) * (columns // 8)
        self.angle = nn.Sequential(nn.Linear(1, 14), nn.ReLU())
        self.dense = nn.Linear(flat + 14, 512)
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(512, GRADES)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)  # Keras's glorot_uniform
                nn.init.zeros_(module.bias)

    def forward(self, image, angle):
        x = torch.cat([self.image(image), self.angle(angle.unsqueeze(1))], dim=1)
        return self.output(self.dropout(F.relu(self.dense(x))))

    def penalty(self, l2):
        """Keras's kernel_regularizer=l2(0.005) on the 512-unit layer: 0.005 times its squared weights."""
        return l2 * self.dense.weight.pow(2).sum()


def padded(arrays, rows, device):
    offsets, flat = arrays["offsets"], arrays["tokens"]
    lengths = np.diff(offsets)[rows]
    tokens = np.zeros((len(rows), int(lengths.max())), dtype=np.int64)
    for i, row in enumerate(rows):
        tokens[i, :lengths[i]] = flat[offsets[row]:offsets[row + 1]]
    return torch.as_tensor(tokens, device=device)


@torch.no_grad()
def predict(model, images, tokens, angle):
    """Softmax over grades for every row, in order."""
    model.eval()
    return torch.cat([model(images(tokens[s:s + EVAL_BATCH]), angle[s:s + EVAL_BATCH]).float().softmax(-1)
                      for s in range(0, len(tokens), EVAL_BATCH)])


def scores(probabilities, grade):
    """Cross entropy, the mean grade's MSE, RMSE and MAE, and the thesis's accuracies of the likeliest grade."""
    truth = grade.long()
    expected = probabilities @ torch.arange(GRADES, device=probabilities.device, dtype=probabilities.dtype)
    likeliest = probabilities.argmax(-1)
    error = expected - grade
    mse = float(error.pow(2).mean())
    return {"loss": float(F.nll_loss(probabilities.clamp(min=1e-12).log(), truth)), "mse": mse, "rmse": mse ** 0.5,
            "mae": float(error.abs().mean()), "exact_accuracy": float((likeliest == truth).float().mean()),
            "within_one_grade_accuracy": float(((likeliest - truth).abs() <= 1).float().mean())}


def train_seed(config, seed, data, device):
    """Train on ``seed``, or reuse a finished run with the same identity. Returns its folder and summary."""
    identity = canonical({"config": asdict(config), "seed": seed, "data_fingerprint": data["fingerprint"],
                          "source_sha256": file_sha256(__file__), "device_type": device.type, "torch": torch.__version__})
    run_dir = RUNS / f"s{seed}_{digest(identity)[:16]}"
    if (run_dir / "summary.json").exists():
        print(f"Reusing {run_dir.relative_to(ROOT)}", flush=True)
        return run_dir, json.loads((run_dir / "summary.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "identity.json", identity)
    torch.manual_seed(seed)
    np.random.seed(seed)
    images, (tokens, angle, grade) = data["images"], data["split"][TRAIN]
    model = HeijariCNN(config, images.rows, images.columns).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-7)  # Keras's Adam epsilon
    order = torch.Generator(device="cpu").manual_seed(seed)
    best, best_epoch, stale, history, started = math.inf, 0, 0, [], time.time()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        epoch_started, losses = time.time(), []
        for index in torch.randperm(len(tokens), generator=order).to(device).split(config.batch_size):
            logits = model(images(tokens[index]), angle[index])
            loss = F.cross_entropy(logits, grade[index].long()) + model.penalty(config.l2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        validation = scores(predict(model, images, *data["split"][VALIDATION][:2]), data["split"][VALIDATION][2])
        history.append({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()),
                        **{f"validation_{k}": v for k, v in validation.items()},
                        "seconds": round(time.time() - epoch_started, 1)})
        print(json.dumps({"seed": seed, **history[-1]}), flush=True)
        if validation["loss"] < best:
            best, best_epoch, stale = validation["loss"], epoch, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            stale += 1
            if stale >= config.patience:
                break
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    summary = {"seed": seed, "best_epoch": best_epoch, "epochs_completed": len(history),
               "parameters": sum(p.numel() for p in model.parameters()),
               "validation": scores(predict(model, images, *data["split"][VALIDATION][:2]), data["split"][VALIDATION][2]),
               "minutes": round((time.time() - started) / 60, 2)}
    write_json(run_dir / "summary.json", summary)
    return run_dir, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Max pooling has no deterministic CUDA backward pass, so runs are seeded but not bit-reproducible.
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(resolve_device(args.device))
    cache_dir, metadata = prepare(generator_data_config())
    arrays = load_arrays(cache_dir)
    same_rows = same_rows_as_generator(arrays)
    board = Board.from_json(metadata["board"])
    split_rows = {s: np.flatnonzero(arrays["splits"] == s) for s in (TRAIN, VALIDATION, TEST)}
    # Train and validate on V0-V13 only; test keeps every row.
    within = arrays["conditions"][:, 0] <= MAX_GRADE
    fitted = {s: rows[within[rows]] for s, rows in split_rows.items() if s != TEST} | {TEST: split_rows[TEST]}
    tensor = lambda values: torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=device)
    data = {"fingerprint": metadata["fingerprint"], "images": Images(board, device),
            "split": {s: (padded(arrays, rows, device), tensor(arrays["conditions"][rows, 1]),
                          tensor(arrays["conditions"][rows, 0])) for s, rows in fitted.items()}}
    test_within = torch.as_tensor(within[split_rows[TEST]], device=device)
    config = CNNConfig()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs, predictions = [], []
    for seed in args.seeds:
        run_dir, summary = train_seed(config, seed, data, device)
        model = HeijariCNN(config, data["images"].rows, data["images"].columns).to(device)
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
        probabilities = predict(model, data["images"], *data["split"][TEST][:2])
        predictions.append((probabilities @ torch.arange(GRADES, device=device, dtype=probabilities.dtype)).cpu().numpy())
        runs.append({**summary, "run": str(run_dir.relative_to(ROOT)),
                     "test_up_to_v13": scores(probabilities[test_within], data["split"][TEST][2][test_within])})
    test_ids = arrays["row_ids"][split_rows[TEST]]
    np.savez_compressed(OUTPUT / "test_predictions.npz", predictions=np.stack(predictions).astype(np.float64),
                        seeds=np.asarray(args.seeds), rows_sha256=rows_sha256(test_ids),
                        data_fingerprint=metadata["fingerprint"], config=config.name)
    write_json(OUTPUT / "summary.json", {
        "description": "The two-branch CNN of Heijari (2026), Aalto University bachelor's thesis, Figure 5",
        "generator": GENERATOR, "data_fingerprint": metadata["fingerprint"], "same_rows_as_generator_training": same_rows,
        "image": {"rows": data["images"].rows, "columns": data["images"].columns, "channels": ["start and finish", "hand", "foot"]},
        "selection": "no search: the thesis's configuration; the epoch with the lowest validation loss",
        "chosen": asdict(config), "seeds": args.seeds, "runs": runs,
        "validation_mean": {k: float(np.mean([r["validation"][k] for r in runs])) for k in runs[0]["validation"]},
        "rows": {"train": len(fitted[TRAIN]), "validation": len(fitted[VALIDATION]), "test": len(test_ids),
                 "test_up_to_v13": int(test_within.sum())},
        "test_up_to_v13_mean": {k: float(np.mean([r["test_up_to_v13"][k] for r in runs])) for k in runs[0]["test_up_to_v13"]},
        "test_rows": len(test_ids), "test_rows_sha256": rows_sha256(test_ids),
        "test_note": "Scores on every test row are computed by grade_climbs.py from test_predictions.npz, with every "
                     "other method; test_up_to_v13 scores the 16,891 test rows the CNN can grade correctly.",
    })
    print(json.dumps({f"seed_{r['seed']}": r["validation"] for r in runs}, indent=1))


if __name__ == "__main__":
    main()

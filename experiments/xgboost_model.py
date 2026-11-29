"""The XGBoost generator's features, training and next-token model, for experiments/xgboost_generator.py.

**Features.** At every position of a ``BOS <given> SEP <rest>`` input, the context is the given holds
and the remaining holds placed so far, the grade (NaN when null) and the angle. ``features`` turns
each requested position into one row: the dense columns in ``DENSE`` (counts per role, where the
hands and feet placed so far are, the last placed hold), then a bag of the (hold, role) tokens in
the context, one column per token. The same function builds the training table and scores the
model, so the two cannot drift apart. The rows are a CSR matrix built by hand: XGBoost reads an
absent CSR entry as missing, and scipy drops stored zeros, so every dense column is stored
explicitly (a count of 0 or grade V0 is a value, not missing) and only the bag is sparse.

**Model.** ``p(token | context) = p(role, or EOS | context) * p(hold | context, role)``: a 5-class
role head with one tree per class per round, and a 476-class hold head with the target role as one
more feature, using vector-leaf trees (one tree per round whose leaves hold all 476 scores).
``TreeGenerator`` combines them into log-probabilities over the transformer's vocabulary.

**Training rows** come from the transformer's own pipeline (``kilter.data.Collator``'s given-set
mixture and ``p_null_grade``), one draw per climb, every position after SEP one row.

A run's identity hashes this file, not the script, so adding configurations to the script's sweep
never invalidates finished runs.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from scipy import sparse
import torch
import xgboost

from generators import run_identity
from kilter.data import EOS, FINISH, FOOT, HAND, PAD, SEP, START, ClimbDataset, Collator
from kilter.model import NULL_GRADE

THREADS = 16
TABLE_BATCH = 4096
# The hold head stops early on the rows of this many validation climbs; its rows take GPU memory too.
EARLY_STOPPING_CLIMBS = 5000


@dataclass(frozen=True)
class TreeConfig:
    name: str
    hold_climbs: int = 100_000
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 1.0
    reg_lambda: float = 1.0
    max_bin: int = 64
    max_rounds: int = 4000
    early_stopping: int = 50
    role_max_depth: int = 8
    role_learning_rate: float = 0.1


# ---------------------------------------------------------------- features

ROLES = ("hand", "foot", "start", "finish")
DENSE = (
    "grade", "angle",
    *(f"given_{r}" for r in ROLES), *(f"placed_{r}" for r in ROLES), "holds",
    "last_role", "last_x", "last_y",
    "hand_y_max", "hand_y_min", "hand_x_min", "hand_x_max", "hand_x_mean", "top_hand_x",
    "start_y_mean", "start_x_mean", "finish_y_max",
    "foot_y_min", "foot_y_max", "foot_x_min", "foot_x_max",
    "kickboard_holds", "screw_on_holds",
)


def features(tokens, conditions, positions, board):
    """CSR rows for ``positions`` (a bool mask over ``tokens``), in row-major order, and the dense width.

    ``tokens`` is a (rows, length) array of model inputs padded with PAD; ``conditions`` holds the
    grade (``NULL_GRADE`` for none) and angle/90 per row, as the transformer takes them. The row for
    position p describes ``tokens[:, :p + 1]``, the context the transformer has when it predicts
    token p + 1.
    """
    tokens = np.asarray(tokens, dtype=np.int64)
    positions = np.asarray(positions, dtype=bool)
    rows, length = tokens.shape
    nan = np.full(rows, np.nan)
    grade = np.where(conditions[:, 0] < 0, np.nan, conditions[:, 0]).astype(np.float64)
    angle = conditions[:, 1].astype(np.float64) * 90
    in_rest = np.zeros(rows, dtype=bool)
    given, placed = np.zeros((rows, 4)), np.zeros((rows, 4))
    last_role, last_x, last_y = nan.copy(), nan.copy(), nan.copy()
    hand_y_max, hand_y_min, hand_x_min, hand_x_max = nan.copy(), nan.copy(), nan.copy(), nan.copy()
    hand_x_sum, top_hand_x = np.zeros(rows), nan.copy()
    start_y_sum, start_x_sum, finish_y_max = np.zeros(rows), np.zeros(rows), nan.copy()
    foot_y_min, foot_y_max, foot_x_min, foot_x_max = nan.copy(), nan.copy(), nan.copy(), nan.copy()
    kickboard, screw_on = np.zeros(rows), np.zeros(rows)
    out_rows, out_dense = [], []
    for p in range(length):
        token = tokens[:, p]
        hold = token >= 4
        dense, role = np.divmod(np.where(hold, token - 4, 0), 4)
        x, y = board.x[dense].astype(np.float64), board.y[dense].astype(np.float64)
        rest = hold & in_rest
        for r in range(4):
            is_role = hold & (role == r)
            given[:, r] += is_role & ~in_rest
            placed[:, r] += is_role & in_rest
        last_role = np.where(rest, role, last_role)
        last_x, last_y = np.where(rest, x, last_x), np.where(rest, y, last_y)
        hand = hold & (role != FOOT)
        higher = hand & ~(y <= hand_y_max)  # NaN compares False, so the first hand is the top one
        top_hand_x = np.where(higher, x, top_hand_x)
        hand_y_max = np.where(higher, y, hand_y_max)
        hand_y_min = np.where(hand, np.fmin(hand_y_min, y), hand_y_min)
        hand_x_min = np.where(hand, np.fmin(hand_x_min, x), hand_x_min)
        hand_x_max = np.where(hand, np.fmax(hand_x_max, x), hand_x_max)
        hand_x_sum += np.where(hand, x, 0)
        start = hold & (role == START)
        start_y_sum += np.where(start, y, 0)
        start_x_sum += np.where(start, x, 0)
        finish_y_max = np.where(hold & (role == FINISH), np.fmax(finish_y_max, y), finish_y_max)
        foot = hold & (role == FOOT)
        foot_y_min = np.where(foot, np.fmin(foot_y_min, y), foot_y_min)
        foot_y_max = np.where(foot, np.fmax(foot_y_max, y), foot_y_max)
        foot_x_min = np.where(foot, np.fmin(foot_x_min, x), foot_x_min)
        foot_x_max = np.where(foot, np.fmax(foot_x_max, x), foot_x_max)
        kickboard += hold & (board.kickboard[dense] > 0)
        screw_on += hold & (board.screw_on[dense] > 0)
        in_rest |= token == SEP
        emit = np.flatnonzero(positions[:, p])
        if not len(emit):
            continue
        roles = given + placed
        hands = roles[:, HAND] + roles[:, START] + roles[:, FINISH]
        with np.errstate(invalid="ignore", divide="ignore"):
            columns = [grade, angle, *given.T, *placed.T, roles.sum(1), last_role, last_x, last_y,
                       hand_y_max, hand_y_min, hand_x_min, hand_x_max, hand_x_sum / hands, top_hand_x,
                       start_y_sum / roles[:, START], start_x_sum / roles[:, START], finish_y_max,
                       foot_y_min, foot_y_max, foot_x_min, foot_x_max, kickboard, screw_on]
        out_dense.append(np.stack([np.asarray(c, dtype=np.float64)[emit] for c in columns], 1))
        out_rows.append(emit * length + p)
    width = len(DENSE)
    if not out_rows:
        return sparse.csr_matrix((0, width + board.vocab_size - 4), dtype=np.float32), width
    # Rows in row-major order of ``positions``, so they line up with tokens[positions].
    order = np.argsort(np.concatenate(out_rows), kind="stable")
    flat = np.concatenate(out_rows)[order]
    dense_values = np.concatenate(out_dense)[order]
    b, p = np.divmod(flat, length)
    context = (tokens[b] >= 4) & (np.arange(length)[None, :] <= p[:, None])
    bag_row, bag_position = np.nonzero(context)
    bag_column = width + tokens[b[bag_row], bag_position] - 4
    count = len(flat)
    per_row = width + np.bincount(bag_row, minlength=count)
    indptr = np.concatenate([[0], np.cumsum(per_row)])
    indices = np.empty(indptr[-1], dtype=np.int32)
    data = np.empty(indptr[-1], dtype=np.float32)
    starts = indptr[:-1]
    dense_slots = starts[:, None] + np.arange(width)[None, :]
    indices[dense_slots] = np.arange(width)
    data[dense_slots] = dense_values
    # The bag entries of each row follow its dense columns, in the order nonzero returned them.
    within = np.arange(len(bag_row)) - np.concatenate([[0], np.cumsum(np.bincount(bag_row, minlength=count))])[bag_row]
    bag_slots = starts[bag_row] + width + within
    indices[bag_slots] = bag_column
    data[bag_slots] = 1.0
    matrix = sparse.csr_matrix((data, indices, indptr), shape=(count, width + board.vocab_size - 4))
    # A hold repeated with the same role (possible only without the decoding rules) is one bag entry.
    matrix.sum_duplicates()
    matrix.data[matrix.indices >= width] = 1.0
    return matrix, width


def with_role(matrix, width, roles):
    """The hold head's rows: ``matrix`` with the target role as an extra dense column in front."""
    # The role column is stored explicitly, so role 0 (hand) is a value, not missing.
    role_column = sparse.csr_matrix((np.asarray(roles, dtype=np.float32), np.zeros(len(roles), dtype=np.int32),
                                     np.arange(len(roles) + 1)), shape=(len(roles), 1))
    return sparse.hstack([role_column, matrix], format="csr"), width + 1


# ---------------------------------------------------------------- training table

def role_class(targets):
    """0 for EOS, 1 + role for a hold token."""
    return np.where(targets == EOS, 0, 1 + (targets - 4) % 4)


def table(data, split, seed, climbs=None):
    """Training rows for ``split``: one given set (the transformer's mixture) and null-grade draw per climb.

    Returns the role head's (matrix, labels) for every climb, and the hold head's for the first
    ``climbs`` of a random order (every climb when None).
    """
    arrays, board, config = data["arrays"], data["board"], data["config"].train
    dataset = ClimbDataset(arrays, split)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(dataset))
    collator = Collator(probabilities=(config.p_scratch, config.p_starts, config.p_random), seed=seed)
    role_x, role_y, hold_x, hold_y = [], [], [], []
    for start in range(0, len(order), TABLE_BATCH):
        index = order[start:start + TABLE_BATCH]
        x, y, conditions, _ = collator([dataset[i] for i in index])
        conditions[torch.from_numpy(rng.random(len(x)) < data["p_null_grade"]), 0] = NULL_GRADE
        mask = (y != PAD).numpy()
        matrix, width = features(x.numpy(), conditions.numpy(), mask, board)
        targets = y.numpy()[mask]
        role_x.append(matrix)
        role_y.append(role_class(targets))
        if climbs is None or start < climbs:
            keep = targets >= 4
            # Rows of climbs past ``climbs`` in this batch are dropped.
            if climbs is not None and start + TABLE_BATCH > climbs:
                row_of = np.nonzero(mask)[0]
                keep &= row_of < climbs - start
            holds, roles = np.divmod(targets[keep] - 4, 4)
            matrix_with_role, _ = with_role(matrix[keep], width, roles)
            hold_x.append(matrix_with_role)
            hold_y.append(holds)
    return ((sparse.vstack(role_x, format="csr"), np.concatenate(role_y)),
            (sparse.vstack(hold_x, format="csr"), np.concatenate(hold_y)))


def parameters(config, seed, head):
    common = {"tree_method": "hist", "device": "cuda", "subsample": config.subsample,
              "colsample_bytree": config.colsample_bytree, "min_child_weight": config.min_child_weight,
              "reg_lambda": config.reg_lambda, "max_bin": config.max_bin, "seed": seed, "eval_metric": "mlogloss",
              "objective": "multi:softprob", "nthread": THREADS}
    if head == "role":
        return {**common, "num_class": 5, "max_depth": config.role_max_depth, "learning_rate": config.role_learning_rate}
    return {**common, "num_class": 476, "max_depth": config.max_depth, "learning_rate": config.learning_rate,
            "multi_strategy": "multi_output_tree"}


def fit(config, seed, head, train, validation, log):
    started = time.time()
    dtrain = xgboost.DMatrix(train[0], label=train[1], missing=np.nan)
    dvalidation = xgboost.DMatrix(validation[0], label=validation[1], missing=np.nan)
    curve = {}
    booster = xgboost.train(parameters(config, seed, head), dtrain, num_boost_round=config.max_rounds,
                            evals=[(dvalidation, "validation")], early_stopping_rounds=config.early_stopping,
                            evals_result=curve, verbose_eval=False,
                            callbacks=[Progress(head, log)])
    losses = curve["validation"]["mlogloss"]
    return booster, {"rounds": booster.best_iteration + 1, "validation_mlogloss": float(losses[booster.best_iteration]),
                     "train_rows": int(train[0].shape[0]), "minutes": round((time.time() - started) / 60, 2)}


class Progress(xgboost.callback.TrainingCallback):
    def __init__(self, head, log, every=100):
        self.head, self.log, self.every, self.started = head, log, every, time.time()

    def after_iteration(self, model, epoch, evals_log):
        if (epoch + 1) % self.every == 0:
            self.log({"head": self.head, "round": epoch + 1,
                      "validation_mlogloss": evals_log["validation"]["mlogloss"][-1],
                      "minutes": round((time.time() - self.started) / 60, 2)})
        return False


def config_dict(config):
    return asdict(config)


def identity(config, seed, data, device):
    t = data["config"].train
    recipe = {"p_scratch": t.p_scratch, "p_starts": t.p_starts, "p_random": t.p_random, "p_null_grade": t.p_null_grade}
    return run_identity("xgboost", {"model": asdict(config), "recipe": recipe}, seed, data, device,
                        [__file__],
                        {"xgboost": xgboost.__version__, "torch": torch.__version__})


def train(config, seed, data, device, run_dir, log):
    if device.type != "cuda":
        raise SystemExit("The XGBoost generator trains on a CUDA GPU")
    started = time.time()
    role_train, hold_train = table(data, 0, seed, config.hold_climbs)
    role_validation, hold_validation = table(data, 1, seed + 1, EARLY_STOPPING_CLIMBS)
    log({"table": {"role_rows": role_train[0].shape[0], "hold_rows": hold_train[0].shape[0],
                   "validation_role_rows": role_validation[0].shape[0]}, "minutes": round((time.time() - started) / 60, 2)})
    summary = {}
    for head, train_rows, validation_rows in (("role", role_train, role_validation), ("hold", hold_train, hold_validation)):
        booster, result = fit(config, seed, head, train_rows, validation_rows, log)
        # Keep only the rounds up to the best validation score.
        booster = booster[:booster.best_iteration + 1]
        booster.save_model(run_dir / f"{head}.ubj")
        summary[head] = result
        log({"head": head, **result})
    return {"heads": summary, "best_epoch": summary["hold"]["rounds"], "parameters": None}


class TreeGenerator:
    """Both heads as one next-token model: ``model(tokens, conditions, output_mask)`` gives log-probabilities.

    It has the interface kilter's evaluation and sampling call (``config``, ``max_len``, ``eval``,
    ``parameters``), so experiments/generators.py scores it with the transformer's code. Trees
    predict on the CPU. Logits at a position depend only on the tokens up to it, so when
    kilter.sampling.generate asks for a whole growing prefix, earlier positions come from a cache.
    """

    def __init__(self, role, hold, board, max_len):
        self.role, self.hold, self.board, self.max_len = role, hold, board, max_len
        for booster in (role, hold):
            booster.set_param({"device": "cpu", "nthread": THREADS})
        self.config = SimpleNamespace(null_grade=True, climb_tags="")
        self.vocab_size = board.vocab_size
        self._cache = {}

    def eval(self):
        return self

    def parameters(self):
        return iter([torch.zeros(0)])

    def log_probabilities(self, tokens, conditions, positions):
        matrix, width = features(tokens, conditions, positions, self.board)
        n = matrix.shape[0]
        out = np.full((n, self.vocab_size), -np.inf, dtype=np.float32)
        if not n:
            return out
        role = np.log(np.maximum(self.role.inplace_predict(matrix, missing=np.nan), 1e-30))
        out[:, EOS] = role[:, 0]
        for r in range(4):
            rows, _ = with_role(matrix, width, np.full(n, r))
            hold = np.log(np.maximum(self.hold.inplace_predict(rows, missing=np.nan), 1e-30))
            out[:, 4 + r::4] = role[:, 1 + r:2 + r] + hold
        return out

    def __call__(self, tokens, conditions, output_mask=None):
        device = tokens.device
        t, c = tokens.cpu().numpy(), conditions.cpu().numpy()
        if output_mask is not None:
            return torch.from_numpy(self.log_probabilities(t, c, output_mask.cpu().numpy())).to(device)
        rows, length = t.shape
        out = np.empty((rows, length, self.vocab_size), dtype=np.float32)
        missing = np.zeros_like(t, dtype=bool)
        keys = {}
        for b in range(rows):
            for p in range(length):
                key = (t[b, :p + 1].tobytes(), c[b].tobytes())
                if key in self._cache:
                    out[b, p] = self._cache[key]
                else:
                    missing[b, p], keys[b, p] = True, key
        if missing.any():
            computed = self.log_probabilities(t, c, missing)
            if len(self._cache) > 50_000:
                self._cache.clear()
            for (b, p), row in zip(zip(*np.nonzero(missing)), computed):
                out[b, p] = row
                self._cache[keys[b, p]] = row
        return torch.from_numpy(out).to(device)


def load(run_dir, data, device):
    boosters = []
    for head in ("role", "hold"):
        booster = xgboost.Booster()
        booster.load_model(Path(run_dir) / f"{head}.ubj")
        boosters.append(booster)
    return TreeGenerator(*boosters, data["board"], data["max_holds"] + 2)


class TRAINER:
    """What experiments/generators.py needs from this script."""
    sources = (__file__,)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(load)
    config_dict = staticmethod(config_dict)

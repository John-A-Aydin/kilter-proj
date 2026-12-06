"""The original baseline's likelihood on held-out climbs, comparable with v2's from-nothing score.

``baseline_nll`` scores each climb's full hold/role set under the kilter.baseline model (BOS, tokens
sorted by hold ID, EOS). Nats per climb for the whole set are comparable with v2's "scratch" mode,
which scores the same set in canonical order. ``baseline_report`` writes this for one v2 run and
one baseline checkpoint to ``baseline_<split>.json``, with its evaluation identity
(kilter/identity.py).
"""
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config, write_json
from .data import BOS, EOS, PAD, data_specification
from .experiment import SPLIT_IDS, load_dataset
from .identity import checkpoint_sha256, evaluation_identity

EVALUATOR_VERSION = 1


@torch.no_grad()
def baseline_nll(model, rows, batch_size=512):
    """Nats per climb under the kilter/ model: BOS, tokens sorted by hold ID, EOS."""
    total = 0.0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        sequences = [[BOS, *sorted(int(t) for t in tokens), EOS] for tokens, _ in chunk]
        length = max(len(s) for s in sequences) - 1
        x = torch.full((len(chunk), length), PAD)
        y = torch.full((len(chunk), length), PAD)
        for i, s in enumerate(sequences):
            x[i, :len(s) - 1] = torch.tensor(s[:-1])
            y[i, :len(s) - 1] = torch.tensor(s[1:])
        conditions = torch.tensor(np.stack([c for _, c in chunk]))
        mask = y != PAD
        logits = model(x, conditions, output_mask=mask)
        total += torch.nn.functional.cross_entropy(logits, y[mask], reduction="sum").item()
    return total / len(rows)


def baseline_identity(checkpoint, split, baseline):
    """What ``baseline_report`` with these arguments would record under "evaluation"."""
    config = Config.from_dict(json.loads((Path(checkpoint).resolve().parent / "config.json").read_text()))
    settings = {"baseline_checkpoint_sha256": checkpoint_sha256(baseline)}
    return evaluation_identity("baseline_likelihood", EVALUATOR_VERSION, checkpoint, split,
                               data_specification(config.data)[1], settings,
                               [("kilter", ("baseline_likelihood.py",)), ("kilter.baseline", ())])


def baseline_report(checkpoint, baseline, split="validation", output=None):
    """The baseline's nats per climb on the held-out rows of the v2 run at ``checkpoint``."""
    from .baseline.experiment import load_run as load_baseline
    torch.set_num_threads(2)
    identity = baseline_identity(checkpoint, split, baseline)
    config = Config.from_dict(json.loads((Path(checkpoint).resolve().parent / "config.json").read_text()))
    arrays = load_dataset(config, Path(checkpoint).parent)[2]
    offsets = arrays["offsets"]
    held = np.flatnonzero(arrays["splits"] == SPLIT_IDS[split])
    rows = [(arrays["tokens"][offsets[i]:offsets[i + 1]], arrays["conditions"][i]) for i in held]
    report = {"evaluation": identity, "checkpoint": str(checkpoint), "baseline": str(baseline), "split": split,
              "likelihood": {"baseline_scratch_nll_per_climb": baseline_nll(load_baseline(baseline)[0], rows)}}
    write_json(Path(output) if output else Path(checkpoint).parent / f"baseline_{split}.json", report)
    print(json.dumps(report["likelihood"], indent=2))
    return report


__all__ = ["baseline_nll", "baseline_identity", "baseline_report"]

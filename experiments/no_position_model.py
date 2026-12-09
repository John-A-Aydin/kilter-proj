"""The full model without position embeddings, for experiments/ablations.py.

kilter.model.ClimbTransformer adds a learned embedding of each token's position (restarting at SEP) to
its input. Here that embedding is zeroed and frozen, so nothing tells the transformer where a token sits
in the sequence except causal attention itself (a token can still count how many tokens precede it).
The segment embedding (given holds before SEP, the rest after) is kept, and so is everything else:
training is experiments/multiboard_model.py's loop, unchanged, on a model whose position table is all
zeros with no gradient (AdamW skips parameters without one, so it stays zero). Loading reads the zeros
back from the checkpoint.

Run identities hash this file and multiboard_model.py, so editing ablations.py (the script) never
invalidates a finished run.
"""
from dataclasses import asdict

import torch

from generators import run_identity
import multiboard_model
from multiboard_model import LAYOUTS, TRAINER as MULTIBOARD, layout_key, recipe


def without_position(model):
    """Zero and freeze the model's position embedding; returns the model."""
    with torch.no_grad():
        model.position.weight.zero_()
    model.position.weight.requires_grad_(False)
    return model


def train(config, seed, data, device, run_dir, log):
    """multiboard_model.train, with every model it builds stripped of its position embedding."""
    build = multiboard_model.build
    multiboard_model.build = lambda config, data: without_position(build(config, data))
    try:
        return multiboard_model.train(config, seed, data, device, run_dir, log)
    finally:
        multiboard_model.build = build


def identity(config, seed, data, device):
    settings = asdict(recipe(config, seed, data))
    for key in ("device", "threads", "log_every"):
        settings.pop(key)
    return run_identity("multiboard_no_position", {
        "model": asdict(config), "train": settings, "multiboard_data_sha256": data["multiboard"]["sha256"],
        "layouts": [layout_key(*k) for k in LAYOUTS], "coordinate_frequencies": data["config"].model.coordinate_frequencies,
        "position_embedding": "zero, frozen"}, seed, data, device, [multiboard_model.__file__, __file__], {"torch": torch.__version__})


class NO_POSITION:
    """generators.train_run's trainer for the no-position ablation."""
    sources = (multiboard_model.__file__, __file__)
    identity = staticmethod(identity)
    train = staticmethod(train)
    load = staticmethod(MULTIBOARD.load)
    config_dict = staticmethod(MULTIBOARD.config_dict)

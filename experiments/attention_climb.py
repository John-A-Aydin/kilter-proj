"""Attention of the website's model on one climb, for the attention widget on the experiments page.

The website serves ``null_rule_16_tags`` (seed 43); this script finds that checkpoint by the
sha256 in web/public/model/manifest.json, so the widget always shows the network the climb tool
runs. It reads one climb at one angle, with its real grade and its style tags, in each of the
three given-hold modes the model is scored in (kilter.data.given_mask):

- ``scratch``: ``BOS SEP <every hold> EOS``, the climb generated from nothing;
- ``starts``: ``BOS <starts> SEP <the rest> EOS``;
- ``starts_feet``: ``BOS <starts, every other foot> SEP <the rest> EOS``.

For every layer and head it records the attention weights, ``softmax(Q Kᵀ / √d)`` with the causal
mask, recomputed from each block's input exactly as ``F.scaled_dot_product_attention`` computes
them. To show they are the weights the model uses, every block's output is rebuilt from them and
checked against the real forward pass. Row i is the token the model has just read; it attends to
tokens 0..i and then predicts token i + 1. For each row the output also has that prediction: the
probability of the real next token, with the decoding rules, and the three likeliest tokens.

Output: results/attention_climb/<climb>_<angle>.json, which experiments-page.mjs embeds.

    .venv/bin/python experiments/attention_climb.py
    .venv/bin/python experiments/attention_climb.py --name "Drawing the Priest" --angle 40
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kilter.climb_tags import TAGS, attach_tags  # noqa: E402
from kilter.config import write_json  # noqa: E402
from kilter.data import EVAL_MODES, ROLE_NAMES, build_example, given_mask, load_arrays, prepare  # noqa: E402
from kilter.experiment import load_run  # noqa: E402
from kilter.identity import file_sha256  # noqa: E402
from kilter.sampling import LegalTokens  # noqa: E402

SPLIT_NAMES = {0: "train", 1: "validation", 2: "test", 255: "removed from training (duplicate of a held-out climb)"}
SPECIAL = {1: "BOS", 2: "EOS", 3: "SEP"}


def served_checkpoint():
    """The run whose best.pt is the checkpoint web/public/model/manifest.json was exported from."""
    manifest = json.loads((ROOT / "web" / "public" / "model" / "manifest.json").read_text())
    for path in sorted((ROOT / "runs").glob(f"*_{manifest['name']}/best.pt")):
        if file_sha256(path) == manifest["checkpoint_sha256"]:
            return path, manifest
    raise SystemExit(f"No run of {manifest['name']} matches the served checkpoint {manifest['checkpoint_sha256'][:12]}")


def find_climb(source, name, angle):
    """The catalogue row of the climb called ``name`` (case-insensitive) at ``angle``."""
    matches = []
    with gzip.open(source, "rt", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if (row.get("name") or "").strip().lower() == name.strip().lower():
                matches.append(row)
    if not matches:
        raise SystemExit(f"No climb named {name!r}")
    uuids = {row["climb_uuid"] for row in matches}
    if len(uuids) > 1:
        raise SystemExit(f"{len(uuids)} climbs are named {name!r}; this script needs a unique name")
    at = [row for row in matches if int(row["angle"]) == angle]
    if not at:
        raise SystemExit(f"{name!r} is not set at {angle}°; it is at {sorted(int(r['angle']) for r in matches)}")
    return at[0], sorted(int(r["angle"]) for r in matches)


def token_label(board, token):
    if token in SPECIAL:
        return {"kind": SPECIAL[token]}
    dense, role = board.split(token)
    return {"kind": "hold", "hold": board.holds[dense], "role": ROLE_NAMES[role]}


@torch.no_grad()
def attention_weights(model, tokens, conditions):
    """Per layer, the (heads, length, length) attention weights, checked against the real forward pass."""
    inputs, outputs = [], []
    hooks = [block.register_forward_pre_hook(lambda _, args: inputs.append(args[0])) for block in model.blocks]
    hooks += [block.register_forward_hook(lambda _, __, output: outputs.append(output)) for block in model.blocks]
    logits = model(tokens, conditions)
    for hook in hooks:
        hook.remove()
    layers = []
    for block, x, real in zip(model.blocks, inputs, outputs):
        batch, length, width = x.shape
        heads = block.n_heads
        qkv = block.qkv(block.norm1(x)).reshape(batch, length, 3, heads, width // heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = q @ k.transpose(-1, -2) / math.sqrt(width // heads)
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        weights = scores.masked_fill(~causal, -torch.inf).softmax(-1)
        # Rebuild the block from these weights; it must match the model's own output.
        mixed = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        rebuilt = x + block.projection(mixed)
        rebuilt = rebuilt + block.mlp(block.norm2(rebuilt))
        if not torch.allclose(rebuilt, real, atol=1e-5, rtol=1e-5):
            raise RuntimeError(f"Recomputed attention does not reproduce layer {len(layers) + 1}")
        layers.append(weights[0].cpu().numpy())
    return layers, logits[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="Drawing the Priest")
    parser.add_argument("--angle", type=int, default=40)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "attention_climb")
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint, manifest = served_checkpoint()
    model, board, config, metadata = load_run(checkpoint, "cpu")
    climb, angles = find_climb(ROOT / config.data.source, args.name, args.angle)
    arrays = load_arrays(prepare(config.data)[0])
    if config.model.climb_tags:
        arrays = attach_tags(arrays, ROOT / config.model.climb_tags)
    index = np.flatnonzero(arrays["row_ids"] == climb["climb_angle_id"])
    if len(index) != 1:
        raise SystemExit(f"{climb['climb_angle_id']} is not an encoded row (filtered out of the dataset)")
    index = int(index[0])
    climb_tokens = arrays["tokens"][arrays["offsets"][index]:arrays["offsets"][index + 1]]
    condition = torch.tensor(arrays["conditions"][index:index + 1], dtype=torch.float32)
    legal = LegalTokens(board, config.data.max_holds, "cpu")
    tags = [tag for tag, on in zip(TAGS, condition[0, 2:].tolist()) if on] if config.model.climb_tags else []

    modes = {}
    for mode in EVAL_MODES:
        inputs, targets = build_example(climb_tokens, given_mask(climb_tokens, mode))
        tokens = torch.tensor([inputs])
        layers, logits = attention_weights(model, tokens, condition)
        allowed = legal(tokens)[0]
        log_probs = logits.masked_fill(~allowed, -torch.inf).log_softmax(-1)
        predictions = []
        for position, target in enumerate(targets):
            if target == 0:  # before SEP the model predicts nothing
                predictions.append(None)
                continue
            probabilities = log_probs[position].exp()
            top = probabilities.topk(3)
            predictions.append({"next": token_label(board, target), "p_next": round(float(probabilities[target]), 4),
                                "top": [{**token_label(board, int(t)), "p": round(float(p), 4)} for p, t in zip(top.values, top.indices)]})
        modes[mode] = {
            "tokens": [{**token_label(board, int(t)), "given": bool(i < inputs.index(3) and t >= 4)} for i, t in enumerate(inputs)],
            # attention[layer][head][query] lists the weights on keys 0..query (the causal mask hides the rest).
            "attention": [[[[round(float(w), 4) for w in head[q, :q + 1]] for q in range(len(inputs))] for head in layer]
                          for layer in layers],
            "predictions": predictions,
            "nats": round(float(-sum(log_probs[p, t] for p, t in enumerate(targets) if t)), 3),
        }
    holds = board.decode(climb_tokens)
    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / f"{slug}_{args.angle}.json", {
        "model": {"name": manifest["name"], "checkpoint": str(checkpoint.parent.relative_to(ROOT)),
                  "checkpoint_sha256": manifest["checkpoint_sha256"], "seed": config.train.seed,
                  "layers": config.model.n_layers, "heads": config.model.n_heads, "width": config.model.d_model},
        "climb": {"name": climb["name"], "uuid": climb["climb_uuid"], "row": climb["climb_angle_id"], "angle": args.angle,
                  "grade": climb["grade_hueco"], "ascents": climb["ascensionist_count"], "setter": climb["setter_username"],
                  "angles": angles, "split": SPLIT_NAMES[int(arrays["splits"][index])], "tags": tags,
                  "holds": [{"hold": h["hold_token"], "role": ROLE_NAMES[h["hold_use_type"]]} for h in holds]},
        "board": [{"id": h, "x": float(board.x[i]), "y": float(board.y[i])} for i, h in enumerate(board.holds)],
        "modes": modes,
    })
    print(json.dumps({mode: {"tokens": len(m["tokens"]), "nats": m["nats"]} for mode, m in modes.items()}))


if __name__ == "__main__":
    main()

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

A climb published after the project's catalogue snapshot (data/README.md) is not in the training
data. ``--snapshot DIR`` reads it from a newer Boardsesh catalogue snapshot instead: DIR holds
``kilter_original.snapshot.sqlite3``, ``kilter_original.grades.sqlite3`` and ``snapshot_manifest.json``,
as ``data/download.py --latest --raw-dir DIR`` writes them; keep DIR outside data/raw, so the
project's data never changes. The climb is selected, decoded and graded by data/prepare.py's own
query and functions, with the geometry in data/raw/kilter.sqlite3 (opened read-only), checked
against the same filters as the encoded dataset, and given the style tags kilter/climb_tags.py
reads from its name and description.

Output: results/attention_climb/<climb>_<angle>.json, which experiments-page.mjs embeds.

    .venv/bin/python experiments/attention_climb.py
    .venv/bin/python experiments/attention_climb.py --name "Drawing the Priest" --angle 40
    .venv/bin/python experiments/attention_climb.py --name "Digital Discomfort" --angle 45 --snapshot DIR
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kilter.climb_tags import TAGS, attach_tags, extract, tag_vector  # noqa: E402
from kilter.config import write_json  # noqa: E402
from kilter.data import (EVAL_MODES, ROLE_NAMES, build_example, climb_problem, given_mask, load_arrays,  # noqa: E402
                         prepare, sha256, v_grade)
from kilter.experiment import load_run  # noqa: E402
from kilter.identity import file_sha256  # noqa: E402
from kilter.sampling import LegalTokens  # noqa: E402

SPLIT_NAMES = {0: "train", 1: "validation", 2: "test", 255: "removed from training (duplicate of a held-out climb)"}
# The split of a climb read with --snapshot: it is in none of the project's splits.
NEW_CLIMB = "new"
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


def climb_from_snapshot(directory, name, angle):
    """A climb-angle row from a newer catalogue snapshot, as data/prepare.py exports it to climbs.jsonl.

    Uses prepare.py's QUERY (listed, published, visible, fits the 12x12 board, at least one ascent at
    the angle), decode_frames, convert_frame and angle_metadata, so the row is exactly what a fresh
    export of that snapshot would hold. Every database is opened read-only.
    """
    sys.path.insert(0, str(ROOT / "data"))
    from boardlib.db.aurora import get_difficulty_mapping
    from prepare import QUERY, angle_metadata, convert_frame, decode_frames, read_geometry
    geometry = ROOT / "data" / "raw" / "kilter.sqlite3"
    snapshot = Path(directory) / "kilter_original.snapshot.sqlite3"
    grades = Path(directory) / "kilter_original.grades.sqlite3"
    layout, size, roles, holds = read_geometry(geometry)
    grade_mapping = get_difficulty_mapping(geometry)
    with sqlite3.connect(f"{snapshot.resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("ATTACH DATABASE ? AS geometry", (f"{geometry.resolve().as_uri()}?mode=ro",))
        db.execute("ATTACH DATABASE ? AS grades", (f"{grades.resolve().as_uri()}?mode=ro",))
        matches = db.execute(f"SELECT * FROM ({QUERY}) WHERE lower(trim(name)) = :name",
                             {"layout_id": layout["id"], "size_id": size["id"], "name": name.strip().lower()}).fetchall()
    if not matches:
        raise SystemExit(f"No listed 12x12 climb with an ascent is named {name!r} in {snapshot}")
    uuids = {row["uuid"] for row in matches}
    if len(uuids) > 1:
        raise SystemExit(f"{len(uuids)} climbs are named {name!r}; this script needs a unique name")
    angles = sorted(int(row["stats_angle"]) for row in matches)
    at = [row for row in matches if int(row["stats_angle"]) == angle]
    if not at:
        raise SystemExit(f"{name!r} has no ascent at {angle}°; it has ascents at {angles}")
    row = at[0]
    frames = [convert_frame(frame, roles, holds) for frame in decode_frames(row["frames"])]
    climb = {"climb_uuid": row["uuid"], "name": row["name"], "setter_username": row["setter_username"],
             "description": row["description"], "created_at": row["created_at"],
             **angle_metadata(row, grade_mapping), "frames": frames}
    source = {"snapshot_sha256": sha256(snapshot), "grades_sha256": sha256(grades)}
    manifest = Path(directory) / "snapshot_manifest.json"  # as data/download.py names it
    if manifest.exists():
        entry, = [e for e in json.loads(manifest.read_text())["entries"] if e["boardType"] == "kilter" and e["layoutId"] == 1]
        source = {"url": entry["url"], "built_at": entry["builtAt"], **source}
    return climb, angles, source


def encode_new_climb(climb, board, config, arrays):
    """Tokens and conditions for a climb that is not in the encoded dataset, as prepare() would make them."""
    # Catalogue uuids come with and without dashes, in either case.
    plain = lambda uuid: uuid.replace("-", "").lower()  # noqa: E731
    if plain(climb["climb_uuid"]) in {plain(uuid) for uuid in arrays["uuids"].tolist()}:
        raise SystemExit(f"{climb['name']} is already in the project's data; run without --snapshot")
    grade = v_grade(climb["grade_hueco"])
    if grade is None:
        raise SystemExit(f"{climb['name']} has no grade at {climb['angle']}°")
    if not config.data.include_computed_grades and climb["grade_status"] == "computed":
        raise SystemExit(f"{climb['name']}'s grade is computed, and the model's data leaves those out")
    problem = climb_problem(climb["frames"], config.data.max_holds)
    if problem:
        raise SystemExit(f"{climb['name']} is outside the climbs the model generates: {problem}")
    missing = [h["hold_token"] for h in climb["frames"][0] if h["hold_token"] not in board.dense]
    if missing:
        raise SystemExit(f"{climb['name']} uses holds outside the model's vocabulary: {missing}")
    tokens = np.asarray(board.encode(climb["frames"][0]), dtype=np.int32)
    conditions = [grade, float(climb["angle"]) / 90.0]
    tags = {}
    if config.model.climb_tags:
        tags = extract(climb["name"], climb["description"])
        conditions += tag_vector(tags).tolist()
    # The same hold set as an encoded climb would mean the model may have seen this climb after all.
    signature = hashlib.sha1(np.asarray(sorted(tokens), dtype=np.int32).tobytes()).hexdigest()[:16]
    duplicates = sorted({SPLIT_NAMES[int(s)] for s in arrays["splits"][arrays["signatures"] == signature]})
    return tokens, torch.tensor([conditions], dtype=torch.float32), tags, duplicates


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
    parser.add_argument("--snapshot", type=Path,
                        help="Read a climb that is not in the project's data from this newer snapshot directory")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "attention_climb")
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint, manifest = served_checkpoint()
    model, board, config, metadata = load_run(checkpoint, "cpu")
    arrays = load_arrays(prepare(config.data)[0])
    if config.model.climb_tags:
        arrays = attach_tags(arrays, ROOT / config.model.climb_tags)
    extra = {}
    if args.snapshot:
        climb, angles, source = climb_from_snapshot(args.snapshot, args.name, args.angle)
        climb_tokens, condition, found, duplicates = encode_new_climb(climb, board, config, arrays)
        split = NEW_CLIMB
        extra = {"source": source, "created": climb["created_at"],
                 "tag_evidence": found, "same_holds_as": duplicates}
    else:
        climb, angles = find_climb(ROOT / config.data.source, args.name, args.angle)
        index = np.flatnonzero(arrays["row_ids"] == climb["climb_angle_id"])
        if len(index) != 1:
            raise SystemExit(f"{climb['climb_angle_id']} is not an encoded row (filtered out of the dataset)")
        index = int(index[0])
        climb_tokens = arrays["tokens"][arrays["offsets"][index]:arrays["offsets"][index + 1]]
        condition = torch.tensor(arrays["conditions"][index:index + 1], dtype=torch.float32)
        split = SPLIT_NAMES[int(arrays["splits"][index])]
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
                  "angles": angles, "split": split, "tags": tags,
                  "holds": [{"hold": h["hold_token"], "role": ROLE_NAMES[h["hold_use_type"]]} for h in holds], **extra},
        "board": [{"id": h, "x": float(board.x[i]), "y": float(board.y[i])} for i, h in enumerate(board.holds)],
        "modes": modes,
    })
    print(json.dumps({mode: {"tokens": len(m["tokens"]), "nats": m["nats"]} for mode, m in modes.items()}))


if __name__ == "__main__":
    main()

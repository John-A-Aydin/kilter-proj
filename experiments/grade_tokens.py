"""Can the generator grade by generating a grade token? (experiments/grade_tokens_model.py)

The multi-board convolution model trained to continue a climb with ``<start_grading>`` and its grade
token, on seeds 42, 43 and 44 (16 epochs, every epoch, checkpoint on Kilter validation generation). Scored on:

- **Kilter generation**: nats per climb with the decoding rules on every layout's validation and test rows,
  as experiments/multiboard.py scores its runs, against the same model without grade tokens on the same seed
  (results/multiboard/summary_conv_nostop.json).
- **Kilter grading**: the full Kilter validation and test rows (as experiments/conv_grading.py grades them),
  the grade read from the model's grade-token distribution as its expected or most likely grade, whichever
  has the lower validation RMSE. RMSE, MAE and "within one grade" use the unrounded prediction, as
  grade_climbs.py's tables do.
- **MoonBoard 2016 grading**, the setup of experiments/moonboard_grading.py (40 degrees, V4-V13, the
  multi-board split), with its metrics (accuracy, within one, macro-F1 on predictions rounded and clipped to
  V4-V13), the reading chosen by validation accuracy.

Outputs in results/grade_tokens/summary.json.

    .venv/bin/python experiments/grade_tokens.py
    .venv/bin/python experiments/grade_tokens.py --smoke     # 1 epoch on 3,000 rows, seed 42; writes nothing
    .venv/bin/python experiments/grade_tokens.py --grade-loss mse   # the grade token scored by MSE; results/grade_tokens_mse/
"""
import argparse
from dataclasses import replace
import json

import numpy as np

from conv_transformer import generation_data
from generators import ROOT, setup, train_run
from grade_tokens_model import MODEL, TRAINER, GradeLegal, grade_distribution
from kilter.config import write_json
from kilter.experiment import SPLIT_IDS
from moonboard_grading import CLASSES, scores as moonboard_scores
from multiboard_model import LAYOUTS, layout_key, load_data, score

RUNS = ROOT / "runs" / "grade_tokens"
OUTPUT = ROOT / "results" / "grade_tokens"
BASELINE = ROOT / "results" / "multiboard" / "summary_conv_nostop.json"
MOONBOARD = LAYOUTS.index(("moonboard", 2))


def read(probabilities, rule, clip=None):
    if rule == "expected":
        predicted = probabilities @ np.arange(probabilities.shape[1])
    elif clip:
        predicted = (probabilities[:, clip[0]:clip[1] + 1].argmax(1) + clip[0]).astype(np.float64)
    else:
        predicted = probabilities.argmax(1).astype(np.float64)
    return predicted


def kilter_scores(predicted, truth):
    error = predicted - truth
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "within_one": float(np.mean(np.abs(error) <= 1)),
            "accuracy_rounded": float(np.mean(np.clip(np.round(predicted), 0, 16) == truth))}


def grading(model, data, device):
    arrays = data["arrays"]
    grades = arrays["conditions"][:, 0]
    angles = np.round(arrays["conditions"][:, 1] * 90).astype(int)
    out = {}
    # Kilter: every validation and test row.
    rows = {split: np.flatnonzero((arrays["layouts"] == 0) & (arrays["splits"] == SPLIT_IDS[split])) for split in ("validation", "test")}
    probabilities = {s: grade_distribution(model, arrays, r, device) for s, r in rows.items()}
    truth = {s: grades[r] for s, r in rows.items()}
    rule = min(("expected", "most_likely"), key=lambda r: kilter_scores(read(probabilities["validation"], r), truth["validation"])["rmse"])
    out["kilter"] = {"reading": rule, **{s: kilter_scores(read(probabilities[s], rule), truth[s]) for s in rows}}
    # MoonBoard 2016 at 40 degrees, V4-V13.
    keep = (arrays["layouts"] == MOONBOARD) & (angles == 40) & (grades >= CLASSES[0]) & (grades <= CLASSES[-1])
    rows = {split: np.flatnonzero(keep & (arrays["splits"] == SPLIT_IDS[split])) for split in ("validation", "test")}
    probabilities = {s: grade_distribution(model, arrays, r, device) for s, r in rows.items()}
    truth = {s: grades[r] for s, r in rows.items()}
    clip = (CLASSES[0], CLASSES[-1])
    rule = max(("expected", "most_likely"),
               key=lambda r: moonboard_scores(read(probabilities["validation"], r, clip), truth["validation"])["accuracy"])
    out["moonboard_2016"] = {"reading": rule, "rows": {s: len(r) for s, r in rows.items()},
                             **{s: moonboard_scores(read(probabilities[s], rule, clip), truth[s]) for s in rows}}
    return out


def mean(records, path):
    values = []
    for record in records:
        value = record
        for key in path:
            value = value[key]
        values.append(value)
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--grade-loss", choices=("ce", "mse"), default="ce")
    args = parser.parse_args()
    device = setup(args.device)
    data = load_data(generation_data())
    config, runs, seeds, output = MODEL, RUNS, args.seeds, OUTPUT
    if args.grade_loss != "ce":
        config = replace(MODEL, name=f"grade_tokens_{args.grade_loss}", grade_loss=args.grade_loss)
        output = OUTPUT.with_name(f"grade_tokens_{args.grade_loss}")
    if args.smoke:
        keep = np.flatnonzero(data["arrays"]["splits"] == 0)
        drop = np.setdiff1d(keep, np.random.default_rng(0).choice(keep, 3000, replace=False))
        splits = data["arrays"]["splits"].copy()
        splits[drop] = 254
        data = {**data, "arrays": {**data["arrays"], "splits": splits}}
        config, runs, seeds = replace(config, name=f"{config.name}_smoke", epochs=1), ROOT / "runs" / "grade_tokens_smoke", [42]
    baseline = {r["seed"]: r for r in json.loads(BASELINE.read_text())["runs"]}
    records = []
    for seed in seeds:
        run_dir, training = train_run(TRAINER, config, seed, data, device, runs)
        model = TRAINER.load(run_dir, data, device)
        legal = GradeLegal(data["board"], data["hold_layouts"], data["max_holds"], device, model.tokens)
        record = {"seed": seed, "run": str(run_dir.relative_to(ROOT)),
                  "training": {k: v for k, v in training.items() if k not in ("config", "seed")}, "generation": {}}
        for split in ("validation", "test"):
            scored = score(model, data, SPLIT_IDS[split], device, legal, 0.5)
            record["generation"][split] = {key: {"selection_nll_rules": s["selection_nll_rules"],
                                                 **{m: s[m]["nll_rules"] for m in ("scratch", "starts", "starts_feet")},
                                                 "without_grade_tokens": baseline[seed][split][key]["selection_nll_rules"]
                                                 if seed in baseline else None}
                                           for key, s in scored.items()}
        record["grading"] = grading(model, data, device)
        records.append(record)
        print(json.dumps({"seed": seed, "kilter_generation": {s: round(record["generation"][s]["kilter_1"]["selection_nll_rules"], 3)
                                                                for s in ("validation", "test")},
                          "kilter_grading_test": record["grading"]["kilter"]["test"],
                          "moonboard_grading_test": record["grading"]["moonboard_2016"]["test"]}), flush=True)
    if args.smoke:
        return
    summary = {
        "generation": {split: {key: mean(records, ("generation", split, key, "selection_nll_rules"))
                               for key in records[0]["generation"][split]} for split in ("validation", "test")},
        "generation_without_grade_tokens": {split: mean(records, ("generation", split, "kilter_1", "without_grade_tokens"))
                                            for split in ("validation", "test")},
        "kilter_grading": {split: {k: mean(records, ("grading", "kilter", split, k)) for k in records[0]["grading"]["kilter"][split]}
                           for split in ("validation", "test")},
        "moonboard_grading": {split: {k: mean(records, ("grading", "moonboard_2016", split, k))
                                      for k in records[0]["grading"]["moonboard_2016"][split]} for split in ("validation", "test")},
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", {"description": __doc__.split("\n\n")[0], "seeds": seeds, "grade_loss": config.grade_loss,
                                         "layouts": [layout_key(*k) for k in LAYOUTS], "mean": summary, "runs": records})


if __name__ == "__main__":
    main()

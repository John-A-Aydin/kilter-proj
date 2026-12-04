"""Training and validation curves for every model trained by gradient descent or boosting here.

Each method's chosen configuration, on seeds 42, 43 and 44, as its training run logged it after every
epoch (or every 100 boosting rounds). The logs live in each run's git-ignored folder under runs/;
this script copies them into results/training_curves/logs/ when the run folder is on this machine,
so the curves can be redrawn anywhere. A method whose logs are neither in runs/ nor already copied
is left out and listed; run the script again on the machine that trained it to add it. Transformer
logs already committed under results/ are read where they are.

**Units.** Training and validation share a panel only when they measure the same thing:

- Generators (the transformers, the convolution model and its control, the LSTM): nats per hold
  token, with the decoding rules for the models trained with them. Training loss is the per-token
  loss on the training mixture of given holds (30% none, 45% starts, 25% random). Validation is
  logged as nats per climb, averaged over the three given-hold modes; since the three modes score
  the same rows, that converts exactly to nats per scored token, pooled over the modes, with each
  mode's tokens per climb from ``null_rule_16``'s logs of the same validation rows (the data
  fingerprints are checked). The original baseline is scored per token of its own sequence.
- GenClimb counts its own tokens (two per hold), and its validation is logged per climb without
  the decoding rules, so its two curves get their own panels.
- XGBoost logs only validation log-loss, every 100 rounds, for its role and hold heads.
- Graders train on a cross-entropy over grades (on Gaussian-smoothed targets, plus a weight penalty
  for the CNN) and are chosen on validation MSE, so training loss and validation RMSE get their own
  panels; the CNN also logs its validation loss. BERT's masked-hold pretraining has its own panel.
  experiments/graders.py scores validation with an exponential moving average of the weights (decay
  0.999), so its first epoch is mostly the untrained head and starts far above the rest.

Training loss is the mean over each epoch's batches, with dropout on and the weights still moving,
so it can sit above validation early on. Not included: the frozen grade heads of grade_climbs.py and
conv_grading.py (a few epochs each, never logged) and the hold-label probes (convex fits).

Outputs in results/training_curves/: curves.csv (method, seed, panel, series, step, value),
methods.json (what each method's panels show), logs/, and figures/<method>.png and .pdf, plus
all.pdf with every method. The experiments page draws its training-curve figure from the first two.

    .venv/bin/python experiments/training_curves.py
"""
import csv
import json
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "training_curves"
SEEDS = (42, 43, 44)
REFERENCE_RUNS = RESULTS / "model_selection" / "historical_uuid" / "runs"
MODES = ("scratch", "starts", "starts_feet")
GENERATOR_UNIT = "nats per hold"
TRAIN, VALIDATION = ("train", "Training"), ("validation", "Validation")


def summary_runs(path, *keys):
    """Seed -> run folder recorded in a results summary.json (under ``keys``), or {} when it has none."""
    file = RESULTS / path
    if not file.exists():
        return {}
    records = json.loads(file.read_text())
    for key in keys:
        records = records[key]
    return {r["seed"]: ROOT / r["run"] for r in records}


def finished_runs(folder, name, seeds):
    """Seed -> log of the finished run named ``name`` in runs/<folder>/; a path that does not exist when it is not here."""
    def sources():
        found = {}
        for seed in seeds:
            done = sorted(p for p in (ROOT / "runs" / folder).glob(f"{name}_s{seed}_*") if (p / "summary.json").exists())
            found[seed] = (done[-1] if done else ROOT / "runs" / folder / f"{name}_s{seed}") / "metrics.jsonl"
        return found
    return sources


def committed(path):
    return lambda: {seed: RESULTS / path.format(seed=seed) for seed in SEEDS}


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- validation token counts

def validation_tokens():
    """Scored tokens per climb in each given-hold mode on the validation rows, from null_rule_16's own logs."""
    entry = lines(REFERENCE_RUNS / "null_rule_16_s42" / "metrics.jsonl")[0]["validation"]
    return {mode: entry[mode]["nll_per_climb"] / entry[mode]["loss_per_token"] for mode in MODES}


def reference_fingerprint():
    return json.loads((REFERENCE_RUNS / "null_rule_16_s42" / "dataset.json").read_text())["fingerprint"]


def per_token_from_selection(selection, tokens):
    """Mean over the three modes of nats per climb -> nats per scored token, pooled over the modes."""
    return 3 * selection / sum(tokens.values())


# ---------------------------------------------------------------- converters: log lines -> (panel, series, step, value)

def transformer_rows(entries, _):
    """kilter.experiment.train's log: training loss per token, and every mode's validation scores."""
    rows = []
    for entry in entries:
        validation = entry["validation"]
        tokens = sum(validation[m]["nll_per_climb"] / validation[m]["loss_per_token"] for m in MODES)
        rows += [("loss", "train", entry["epoch"], entry["train_loss"]),
                 ("loss", "validation", entry["epoch"], sum(validation[m]["nll_rules"] for m in MODES) / tokens)]
    return rows


def baseline_rows(entries, _):
    return [row for e in entries for row in (("loss", "train", e["epoch"], e["train_loss"]),
                                              ("loss", "validation", e["epoch"], e["validation"]["loss"]))]


def selection_rows(entries, context):
    """experiments/lstm_model.py's and conv_transformer_model.py's log: validation_selection_nll_rules per climb."""
    return [row for e in entries for row in (
        ("loss", "train", e["epoch"], e["train_loss"]),
        ("loss", "validation", e["epoch"], per_token_from_selection(e["validation_selection_nll_rules"], context["tokens"])))]


def genclimb_rows(entries, _):
    return [row for e in entries for row in (("train", "train", e["epoch"], e["train_loss"]),
                                              ("validation", "validation", e["epoch"], e["validation_nll_per_climb"]))]


def xgboost_rows(entries, _):
    return [(e["head"], "validation", e["round"], e["validation_mlogloss"]) for e in entries if "round" in e]


def grader_rows(entries, _):
    """experiments/graders.py's log: masked-hold pretraining (BERT), then grading epochs."""
    rows = []
    for e in entries:
        if e.get("phase") == "pretrain":
            rows.append(("pretrain", "train", e["epoch"], e["mlm_loss"]))
        elif e.get("phase", "grade") == "grade":
            rows += [("train", "train", e["epoch"], e["train_loss"]),
                     ("rmse", "validation", e["epoch"], e["validation_rmse"])]
    return rows


def cnn_rows(entries, _):
    return [row for e in entries for row in (("loss", "train", e["epoch"], e["train_loss"]),
                                              ("loss", "validation", e["epoch"], e["validation_loss"]),
                                              ("rmse", "validation", e["epoch"], e["validation_rmse"]))]


# ---------------------------------------------------------------- methods

def panel(key, title, unit, series, x_label="Epoch", digits=3):
    return {"key": key, "title": title, "unit": unit, "x_label": x_label, "digits": digits,
            "series": [{"key": k, "name": n} for k, n in series]}


GENERATOR_LOSS = [panel("loss", "Loss", f"{GENERATOR_UNIT}, with the decoding rules", (TRAIN, VALIDATION))]
GRADER_PANELS = [panel("train", "Training loss", "cross-entropy over grades, nats", (TRAIN,)),
                 panel("rmse", "Validation RMSE, with averaged (EMA) weights", "grades", (VALIDATION,))]
METHODS = [
    {"key": "transformer", "short": "Transformer", "label": "Transformer (null_rule_16)", "group": "generator", "sources": committed(
        "model_selection/historical_uuid/runs/null_rule_16_s{seed}/metrics.jsonl"), "rows": transformer_rows,
     "panels": GENERATOR_LOSS, "note": "The chosen generator, trained by kilter.experiment.train."},
    {"key": "baseline", "short": "Baseline", "label": "Original baseline transformer", "group": "generator", "sources": committed(
        "compare_models/runs/ar_transformer_s{seed}/metrics.jsonl"), "rows": baseline_rows,
     "panels": [panel("loss", "Loss", "nats per token of its own sequence", (TRAIN, VALIDATION))],
     "note": "kilter/baseline: holds by board id, no given holds and no decoding rules."},
    {"key": "conv", "short": "Conv", "label": "Transformer + convolution (body23_c32)", "group": "generator",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("conv_transformer/summary.json", "runs").items()},
     "rows": selection_rows, "panels": GENERATOR_LOSS, "fingerprint": True,
     "note": "experiments/conv_transformer.py's chosen model."},
    {"key": "conv_control", "short": "Control", "label": "Control for the convolution (no convolution)", "group": "generator",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("conv_transformer/control/summary.json", "runs").items()},
     "rows": selection_rows, "panels": GENERATOR_LOSS, "fingerprint": True,
     "note": "null_rule_16's model and recipe, trained by the convolution experiment's loop."},
    {"key": "multiboard", "short": "Every board", "label": "Transformer trained on every board", "group": "generator",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("multiboard/summary_nostop.json", "runs").items()},
     "rows": selection_rows, "panels": GENERATOR_LOSS, "fingerprint": True,
     "note": "experiments/multiboard.py, 16 epochs. Training loss is over Kilter, Tension and MoonBoard climbs, "
             "so it is lower than a Kilter-only model's; validation is Kilter's."},
    {"key": "multiboard_conv", "short": "Conv, every board", "label": "Transformer + convolution trained on every board",
     "group": "generator",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("multiboard/summary_conv_nostop.json", "runs").items()},
     "rows": selection_rows, "panels": GENERATOR_LOSS, "fingerprint": True,
     "note": "experiments/multiboard.py --conv, 16 epochs; the model the website serves. Training loss is over every "
             "board's climbs; validation is Kilter's."},
    {"key": "conv_e32", "short": "Conv, 32 epochs", "label": "Transformer + convolution (body23_c32), 32 epochs",
     "group": "generator", "seeds": (42,), "sources": finished_runs("conv_transformer", "body23_c32_e32_nostop", (42,)),
     "rows": selection_rows, "panels": GENERATOR_LOSS, "fingerprint": True,
     "note": "Seed 42 only: 32 epochs with no early stopping, the learning-rate schedule stretched over all 32 "
             "(conv_transformer.py --epochs 32 --no-early-stopping)."},
    {"key": "conv64_e32", "short": "Conv 64, 32 epochs", "label": "Transformer + convolution (body23_c64), 32 epochs",
     "group": "generator", "seeds": (42,), "sources": finished_runs("conv_transformer", "body23_c64_e32_nostop", (42,)),
     "rows": selection_rows, "panels": GENERATOR_LOSS, "fingerprint": True,
     "note": "Seed 42 only: 64 channels, 32 epochs with no early stopping, the learning-rate schedule stretched "
             "over all 32."},
    {"key": "lstm", "short": "LSTM", "label": "LSTM generator", "group": "generator",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("lstm_generator/summary.json", "runs").items()},
     "rows": selection_rows, "panels": GENERATOR_LOSS, "fingerprint": True,
     "note": "experiments/lstm_generator.py's chosen configuration."},
    {"key": "genclimb", "short": "GenClimb", "label": "GenClimb, retrained", "group": "generator",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in
                         summary_runs("genclimb_baseline/summary.json", "versions", "genclimb", "runs").items()},
     "rows": genclimb_rows,
     "panels": [panel("train", "Training loss", "nats per token of GenClimb's sequence (two per hold)", (TRAIN,)),
                panel("validation", "Validation", "nats per climb, from nothing, without the decoding rules", (VALIDATION,), digits=2)],
     "note": "GenClimb as published, retrained on this split (experiments/genclimb_baseline.py)."},
    {"key": "xgboost", "short": "XGBoost", "label": "XGBoost generator", "group": "generator",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("xgboost_generator/summary.json", "runs").items()},
     "rows": xgboost_rows,
     "panels": [panel("role", "Role head: validation log-loss", "nats per prediction", (VALIDATION,), "Boosting round"),
                panel("hold", "Hold head: validation log-loss", "nats per prediction", (VALIDATION,), "Boosting round")],
     "note": "Only validation is logged, every 100 rounds."},
    {"key": "bert", "short": "BERT", "label": "BERT-style encoder (grading)", "group": "grader",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("bert_grader/summary.json", "runs").items()},
     "rows": grader_rows,
     "panels": [panel("pretrain", "Masked-hold pretraining loss", "nats per masked hold", (TRAIN,)), *GRADER_PANELS],
     "note": "Pretrained on masked holds, then trained for grading."},
    {"key": "finetuned", "short": "Fine-tuned", "label": "null_rule_16 fine-tuned for grading", "group": "grader",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("finetune_grader/summary.json", "runs").items()},
     "rows": grader_rows, "panels": GRADER_PANELS, "note": "experiments/finetune_grader.py's chosen recipe."},
    {"key": "conv_finetuned", "short": "Conv, fine-tuned", "label": "Transformer + convolution fine-tuned for grading", "group": "grader",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("conv_finetune_grader/summary.json", "runs").items()},
     "rows": grader_rows, "panels": GRADER_PANELS, "note": "The same recipe, with the convolution's board read."},
    {"key": "control_finetuned", "short": "Control, fine-tuned", "label": "Control fine-tuned for grading", "group": "grader",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in
                         summary_runs("conv_finetune_grader/control/summary.json", "runs").items()},
     "rows": grader_rows, "panels": GRADER_PANELS, "note": "The same recipe on the convolution experiment's control."},
    {"key": "multiboard_conv_finetuned", "short": "Conv, every board, fine-tuned",
     "label": "Transformer + convolution trained on every board, fine-tuned for grading", "group": "grader",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in
                         summary_runs("conv_finetune_grader/multiboard/summary.json", "runs").items()},
     "rows": grader_rows, "panels": GRADER_PANELS,
     "note": "experiments/multiboard_finetune_grader.py: the same recipe, on Kilter climbs."},
    {"key": "cnn", "short": "CNN", "label": "CNN on the board image (Heijari 2026)", "group": "grader",
     "sources": lambda: {s: r / "metrics.jsonl" for s, r in summary_runs("cnn_grader/summary.json", "runs").items()},
     "rows": cnn_rows,
     "panels": [panel("loss", "Loss", "cross-entropy over grades, nats (training adds the weight penalty)", (TRAIN, VALIDATION)),
                panel("rmse", "Validation RMSE", "grades", (VALIDATION,))],
     "note": "experiments/cnn_grader.py, the thesis's network and training."},
]


# ---------------------------------------------------------------- collecting

def collect(method):
    """Seed -> path of that seed's log, copying it into results/ from runs/ when the run folder is here.

    Returns None (with the reason) unless every seed has a log.
    """
    logs = OUTPUT / "logs" / method["key"]
    found = {}
    for seed, source in method["sources"]().items():
        if RESULTS in source.parents:
            if source.exists():
                found[seed] = source
            continue
        copy = logs / f"s{seed}.jsonl"
        if source.exists():
            logs.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copy)
            identity = source.parent / "identity.json"
            if identity.exists():
                fingerprint = json.loads(identity.read_text()).get("data_fingerprint")
                (logs / f"s{seed}.meta.json").write_text(json.dumps(
                    {"source": str(source.relative_to(ROOT)), "data_fingerprint": fingerprint}, indent=2) + "\n")
        if copy.exists():
            found[seed] = copy
    missing = [s for s in method.get("seeds", SEEDS) if s not in found]
    return None if missing else found


def rows_for(method, found, context):
    if method.get("fingerprint"):
        for seed, path in found.items():
            meta = path.with_name(f"s{seed}.meta.json")
            if not meta.exists() or json.loads(meta.read_text())["data_fingerprint"] != context["fingerprint"]:
                raise ValueError(f"{method['key']} seed {seed}: its validation rows are not null_rule_16's, "
                                 "so the per-token conversion does not apply")
    rows = []
    for seed, path in found.items():
        for panel_key, series, step, value in method["rows"](lines(path), context):
            if not np.isfinite(value):
                raise ValueError(f"{method['key']} seed {seed}: {panel_key} {series} at {step} is not finite")
            rows.append({"method": method["key"], "seed": seed, "panel": panel_key, "series": series,
                         "step": int(step), "value": float(value)})
    return rows


# ---------------------------------------------------------------- figures

COLORS = {"train": "#2a78d6", "validation": "#eb6834"}  # the experiments page's --series-1 and --series-2
INK, MUTED, GRID = "#28312a", "#71786f", "#e9eae2"


def figure(method, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    panels = method["panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(max(6.4, 4.6 * len(panels)), 3.8), squeeze=False)
    for ax, spec in zip(axes[0], panels):
        for series in spec["series"]:
            color = COLORS[series["key"]]
            picked = [r for r in rows if r["panel"] == spec["key"] and r["series"] == series["key"]]
            steps = sorted({r["step"] for r in picked})
            seeds = method.get("seeds", SEEDS)
            for seed in seeds if len(seeds) > 1 else ():
                own = sorted((r["step"], r["value"]) for r in picked if r["seed"] == seed)
                ax.plot(*zip(*own), color=color, linewidth=1, alpha=0.3)
            mean = [np.mean([r["value"] for r in picked if r["step"] == s]) for s in steps]
            ax.plot(steps, mean, color=color, linewidth=2, label=series["name"])
        ax.set_title(spec["title"], fontsize=10, color=INK, loc="left")
        ax.set_xlabel(spec["x_label"], fontsize=9, color=MUTED)
        ax.set_ylabel(spec["unit"], fontsize=8, color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        if len(spec["series"]) > 1:
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(method["label"], fontsize=11, color=INK, x=0.01, y=0.98, ha="left")
    seeds = method.get("seeds", SEEDS)
    fig.text(0.01, 0.915, f"Seed {seeds[0]} only, every epoch trained." if len(seeds) == 1 else
             "Thick: mean of seeds 42, 43 and 44 (of the seeds still training, after early stopping). Thin: each seed.",
             fontsize=8, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return fig


def main():
    tokens = validation_tokens()
    context = {"tokens": tokens, "fingerprint": reference_fingerprint()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, included, missing = [], [], []
    for method in METHODS:
        found = collect(method)
        if found is None:
            missing.append(method["key"])
            continue
        method_rows = rows_for(method, found, context)
        rows += method_rows
        included.append((method, method_rows))
    with (OUTPUT / "curves.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["method", "seed", "panel", "series", "step", "value"])
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "methods.json").write_text(json.dumps({
        "seeds": list(SEEDS),
        "validation_tokens_per_climb": tokens,
        "methods": [{**{k: m[k] for k in ("key", "short", "label", "group", "note", "panels")},
                     "seeds": list(m.get("seeds", SEEDS))} for m, _ in included],
        "missing": [{"key": m["key"], "label": m["label"]} for m in METHODS if m["key"] in missing],
    }, indent=2) + "\n")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib import pyplot as plt
    (OUTPUT / "figures").mkdir(exist_ok=True)
    # No creation date in the PDFs, so rerunning on the same logs changes no file.
    with PdfPages(OUTPUT / "figures" / "all.pdf", metadata={"CreationDate": None}) as pages:
        for method, method_rows in included:
            fig = figure(method, method_rows)
            fig.savefig(OUTPUT / "figures" / f"{method['key']}.png", dpi=200)
            fig.savefig(OUTPUT / "figures" / f"{method['key']}.pdf", metadata={"CreationDate": None})
            pages.savefig(fig)
            plt.close(fig)
    print(json.dumps({"included": [m["key"] for m, _ in included], "missing (logs not on this machine)": missing}, indent=1))


if __name__ == "__main__":
    main()

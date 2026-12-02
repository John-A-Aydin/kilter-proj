"""Do the three seeds of a model do better together than one at a time? For generation and for grading.

**Generation.** An ensemble of seeds generates by averaging their next-hold probabilities at every step,
with the decoding rules applied to each, so a climb's probability is the product over steps of that
average: what a site serving the ensemble would compute. Scored as every generator here is
(kilter.experiment.evaluate: nats per climb with the rules, real grades, the three given-hold modes),
on Kilter validation and test, for ``body23_c32`` trained on Kilter alone (experiments/conv_transformer.py)
and trained on every board (experiments/multiboard.py, on the Kilter board through
experiments/multiboard_kilter.py). Each single seed is scored by the same code, as a check against the
scores the runs recorded.

**Grading.** An ensemble of fine-tuned graders predicts the mean of their predicted grades. Validation
predictions come from each run's best checkpoint (conv_finetune_grader.py's ``body23_c32`` and control,
multiboard_finetune_grader.py's multi-board model); test predictions are the ones those scripts saved.

Validation decides whether ensembling helps; test is reported next to it. Outputs in
results/multiboard_ensemble/summary.json.

    .venv/bin/python experiments/multiboard_ensemble.py
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from conv_transformer import chosen_runs as conv_runs, generation_data  # noqa: E402
import conv_transformer_model  # noqa: E402
from kilter.config import write_json  # noqa: E402
from kilter.data import EVAL_MODES, PAD  # noqa: E402
from kilter.experiment import SPLIT_IDS, eval_loader  # noqa: E402
from kilter.sampling import LegalTokens  # noqa: E402
from multiboard_kilter import Loader, chosen_runs as multiboard_runs  # noqa: E402

OUTPUT = ROOT / "results" / "multiboard_ensemble"
SEEDS = (42, 43, 44)
BATCH = 256


@torch.no_grad()
def generation_scores(models, arrays, legal, split, device):
    """Mean nats per climb with the rules, per mode: each model alone, and their per-step average."""
    out = {"seeds": [{} for _ in models], "ensemble": {}}
    for mode in EVAL_MODES:
        singles, ensemble, rows = np.zeros(len(models)), 0.0, 0
        for x, y, conditions, _ in eval_loader(arrays, SPLIT_IDS[split], mode, BATCH):
            x, y, conditions = x.to(device), y.to(device), conditions.to(device)
            mask = y != PAD
            allowed = legal(x)[mask]
            target = y[mask].unsqueeze(1)
            log_probs = torch.stack([model(x, conditions, output_mask=mask).masked_fill(~allowed, -torch.inf)
                                     .log_softmax(-1).gather(1, target).squeeze(1) for model in models])
            # The ensemble's probability of the target is the mean of the models' probabilities.
            mixed = torch.logsumexp(log_probs, 0) - np.log(len(models))
            singles -= log_probs.sum(1).cpu().numpy()
            ensemble -= float(mixed.sum())
            rows += len(x)
        for i in range(len(models)):
            out["seeds"][i][mode] = singles[i] / rows
        out["ensemble"][mode] = ensemble / rows
    for record in (*out["seeds"], out["ensemble"]):
        record["selection_nll_rules"] = float(np.mean([record[m] for m in EVAL_MODES]))
    return out


def generation(device):
    kilter = generation_data()
    arrays = kilter["arrays"]
    legal = LegalTokens(kilter["board"], kilter["max_holds"], device)
    multiboard = Loader(kilter)
    families = {
        "body23_c32": ("body23_c32 trained on Kilter (experiments/conv_transformer.py)", conv_runs(),
                       lambda run: conv_transformer_model.load(run, kilter, device).eval()),
        "multiboard_conv": ("body23_c32 trained on every board, on the Kilter board (experiments/multiboard.py)",
                            multiboard_runs(), lambda run: multiboard(run, device)),
    }
    results = {}
    for name, (description, runs, load) in families.items():
        models = [load(runs[seed]) for seed in SEEDS]
        results[name] = {"description": description, "runs": {seed: str(runs[seed].relative_to(ROOT)) for seed in SEEDS}}
        for split in ("validation", "test"):
            scores = generation_scores(models, arrays, legal, split, device)
            single = [s["selection_nll_rules"] for s in scores["seeds"]]
            results[name][split] = {"seeds": dict(zip(SEEDS, scores["seeds"])), "mean_of_seeds": float(np.mean(single)),
                                    "ensemble": scores["ensemble"],
                                    "gain": float(np.mean(single) - scores["ensemble"]["selection_nll_rules"])}
            print(json.dumps({"generation": name, "split": split, "seeds": [round(v, 3) for v in single],
                              "ensemble": round(scores["ensemble"]["selection_nll_rules"], 3)}), flush=True)
        del models
        torch.cuda.empty_cache()
    return results


def grading(device):
    import conv_finetune_grader
    import multiboard_finetune_grader
    from graders import TEST, VALIDATION, predict
    data, kilter = conv_finetune_grader.load_data(device)
    multiboard = Loader(kilter)
    truth = {split: data["grade"][data["rows"][split]].cpu().numpy().astype(np.float64) for split in (VALIDATION, TEST)}
    families = {
        "conv_finetuned": ("conv_finetune_grader", lambda run: conv_finetune_grader.load_best("conv", run, kilter, device)),
        "control_finetuned": ("conv_finetune_grader/control",
                              lambda run: conv_finetune_grader.load_best("control", run, kilter, device)),
        "mbconv_finetuned": ("conv_finetune_grader/multiboard",
                             lambda run: multiboard_finetune_grader.load_best(multiboard, run, device)),
    }

    def scores(predicted, split):
        error = predicted - truth[split]
        return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
                "within_one_grade": float(np.mean(np.abs(error) <= 1))}

    results = {}
    for name, (folder, load) in families.items():
        summary = json.loads((ROOT / "results" / folder / "summary.json").read_text())
        runs = {r["seed"]: ROOT / r["run"] for r in summary["runs"]}
        saved = np.load(ROOT / "results" / folder / "test_predictions.npz")
        if list(saved["seeds"]) != list(SEEDS):
            raise ValueError(f"{folder}: test predictions are for seeds {list(saved['seeds'])}")
        predictions = {VALIDATION: [], TEST: list(saved["predictions"])}
        for seed in SEEDS:
            model, statistics = load(runs[seed])
            predictions[VALIDATION].append(predict(model, data, VALIDATION, statistics, device))
            del model
            torch.cuda.empty_cache()
        results[name] = {"runs": {seed: str(runs[seed].relative_to(ROOT)) for seed in SEEDS}}
        for split, label in ((VALIDATION, "validation"), (TEST, "test")):
            single = [scores(p, split) for p in predictions[split]]
            mean = {k: float(np.mean([s[k] for s in single])) for k in single[0]}
            ensemble = scores(np.mean(predictions[split], axis=0), split)
            results[name][label] = {"seeds": dict(zip(SEEDS, single)), "mean_of_seeds": mean, "ensemble": ensemble}
            print(json.dumps({"grading": name, "split": label, "seeds": [round(s["rmse"], 4) for s in single],
                              "ensemble": round(ensemble["rmse"], 4)}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_grad_enabled(False)
    results = {"generation": generation(device), "grading": grading(device)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "summary.json", {
        "description": __doc__.split("\n\n")[0], "seeds": list(SEEDS),
        "generation_rule": "per-step mean of the seeds' next-token probabilities, each with the decoding rules; "
                           "nats per climb, real grades, mean over the three given-hold modes",
        "grading_rule": "mean of the seeds' predicted grades; RMSE and MAE in grades",
        **results})


if __name__ == "__main__":
    main()

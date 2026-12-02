"""The multi-board convolution model, fine-tuned end to end for grading on Kilter climbs.

experiments/conv_finetune_grader.py fine-tunes ``body23_c32`` (trained on Kilter alone) and its control
with finetune_grader.py's recipe. This does exactly the same for ``body23_c32`` trained on Kilter, Tension
and MoonBoard climbs together (experiments/multiboard.py, 16 epochs), run on the Kilter board
(experiments/multiboard_kilter.py): the same recipe, read (hidden states plus the convolution's board
read), rows, selection and output format, all imported from conv_finetune_grader.py. Seed s starts from
the multi-board run on seed s. Only Kilter climbs are graded; the other boards' holds are not in the
model being fine-tuned.

Outputs: results/conv_finetune_grader/multiboard/, with summary.json and test_predictions.npz.
conv_grading.py reads them as ``mbconv_finetuned``.

    .venv/bin/python experiments/multiboard_finetune_grader.py
    .venv/bin/python experiments/multiboard_finetune_grader.py --only --seed 43   # one run, writes no results
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import graders  # noqa: E402
from graders import SEEDS, TEST, FineTuneConfig, parameter_count, predict, rows_sha256, setup, train_grade  # noqa: E402
import conv_finetune_grader  # noqa: E402
from conv_finetune_grader import ConvFineTunedGenerator, load_data, recipe  # noqa: E402
import conv_transformer_model  # noqa: E402
from kilter.config import write_json  # noqa: E402
from kilter.identity import canonical, checkpoint_sha256, digest, file_sha256  # noqa: E402
import multiboard_kilter  # noqa: E402
from multiboard_kilter import Loader, chosen_runs  # noqa: E402
import multiboard_model  # noqa: E402

RUNS = ROOT / "runs" / "multiboard_finetune_grader"
OUTPUT = ROOT / "results" / "conv_finetune_grader" / "multiboard"
NAME = multiboard_kilter.NAME


def build(loader, seed, device, config):
    run = chosen_runs()[seed]
    return ConvFineTunedGenerator(config, loader(run, device)).to(device), run / "best.pt"


def run_identity(config, seed, data, device, checkpoint):
    sources = [Path(graders.__file__), Path(conv_finetune_grader.__file__), Path(__file__), Path(conv_transformer_model.__file__),
               Path(multiboard_kilter.__file__), Path(multiboard_model.__file__)]
    identity = canonical({"kind": "MultiBoardFineTune", "model": NAME, "config": asdict(config), "seed": seed,
                          "data_fingerprint": data["fingerprint"], "device_type": device.type, "torch": torch.__version__,
                          "sources": {str(p.relative_to(ROOT)): file_sha256(p) for p in sources},
                          "generator_checkpoint_sha256": checkpoint_sha256(checkpoint)})
    return {"run_id": digest(identity)[:16], **identity}


def train_run(loader, seed, data, device):
    """conv_finetune_grader.train_run for the multi-board model: reuse a finished run of the same identity, or train one."""
    config = recipe()
    config.validate()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, checkpoint = build(loader, seed, device, config)
    identity = run_identity(config, seed, data, device, checkpoint)
    run_dir = RUNS / f"{NAME}_s{seed}_{identity['run_id']}"
    if (run_dir / "summary.json").exists():
        print(f"Reusing {run_dir}", flush=True)
        return run_dir, json.loads((run_dir / "summary.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "identity.json", identity)
    started = time.time()
    with (run_dir / "metrics.jsonl").open("w") as metrics:
        def log(entry):
            metrics.write(json.dumps(entry) + "\n")
            metrics.flush()
            print(json.dumps({"run": NAME, "seed": seed, **entry}), flush=True)

        best = train_grade(model, data, config, seed, device, log, config.epochs, model.parameter_groups(config),
                           run_dir, identity)
    summary = {"model": NAME, "config": asdict(config), "seed": seed, "run_id": identity["run_id"],
               "parameters": parameter_count(model), "best_epoch": best.pop("epoch"), "validation": best,
               "minutes": round((time.time() - started) / 60, 2)}
    write_json(run_dir / "summary.json", summary)
    return run_dir, summary


def load_best(loader, run_dir, device):
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model, _ = build(loader, state["seed"], device, FineTuneConfig(**state["config"]))
    model.load_state_dict(state["model"])
    return model.eval(), state["statistics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only", action="store_true", help="Train --seed only; writes no results")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    args = parser.parse_args()
    device = setup(args.device)
    data, generation = load_data(device)
    loader = Loader(generation)
    if args.only:
        train_run(loader, args.seed, data, device)
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records, predictions = [], []
    for seed in SEEDS:
        run_dir, summary = train_run(loader, seed, data, device)
        model, statistics = load_best(loader, run_dir, device)
        predictions.append(predict(model, data, TEST, statistics, device))
        records.append({"seed": seed, "run": str(run_dir.relative_to(ROOT)), "run_id": summary["run_id"],
                        "best_epoch": summary["best_epoch"], "parameters": summary["parameters"],
                        "validation": summary["validation"], "minutes": summary["minutes"]})
        del model
        torch.cuda.empty_cache()
    test_ids = data["row_ids"][data["split_rows"][TEST]]
    config = recipe()
    np.savez_compressed(OUTPUT / "test_predictions.npz", predictions=np.stack(predictions), seeds=np.asarray(SEEDS),
                        rows_sha256=rows_sha256(test_ids), data_fingerprint=data["fingerprint"], config=config.name)
    write_json(OUTPUT / "summary.json", {
        "description": f"{NAME} (experiments/multiboard.py, on the Kilter board) fine-tuned end to end for grading, "
                       "with finetune_grader.py's chosen recipe and the convolution's board read in the head",
        "generator": NAME, "generator_runs": {seed: str(run.relative_to(ROOT)) for seed, run in chosen_runs().items()},
        "data_fingerprint": data["fingerprint"],
        "selection": "the epoch with the lowest validation MSE; the recipe is finetune_grader.py's choice, not re-swept",
        "chosen": asdict(config), "seeds": list(SEEDS), "runs": records,
        "validation_mean": {k: float(np.mean([r["validation"][k] for r in records])) for k in records[0]["validation"]},
        "test_rows": len(test_ids), "test_rows_sha256": rows_sha256(test_ids),
        "test_note": "Test scores are computed by conv_grading.py from test_predictions.npz, with every other method.",
    })
    print(json.dumps({f"{NAME}_seed_{r['seed']}": r["validation"] for r in records}, indent=1), flush=True)


if __name__ == "__main__":
    main()

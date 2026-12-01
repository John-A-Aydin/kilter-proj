"""Checks for experiments/training_curves.py: the exact per-token conversion and the committed outputs."""
import csv
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import training_curves  # noqa: E402
from training_curves import (MODES, REFERENCE_RUNS, lines, per_token_from_selection, transformer_rows,  # noqa: E402
                             validation_tokens)


class ConversionTest(unittest.TestCase):
    def test_selection_converts_to_the_pooled_per_token_loss_on_every_epoch(self):
        tokens = validation_tokens()
        for seed in (42, 43, 44):
            entries = lines(REFERENCE_RUNS / f"null_rule_16_s{seed}" / "metrics.jsonl")
            pooled = {step: value for _, series, step, value in transformer_rows(entries, None) if series == "validation"}
            for entry in entries:
                converted = per_token_from_selection(entry["validation"]["selection_nll_rules"], tokens)
                self.assertAlmostEqual(converted, pooled[entry["epoch"]], places=9)

    def test_tokens_per_climb_are_the_same_on_every_logged_epoch(self):
        tokens = validation_tokens()
        for entry in lines(REFERENCE_RUNS / "null_rule_16_s43" / "metrics.jsonl"):
            for mode in MODES:
                v = entry["validation"][mode]
                self.assertAlmostEqual(v["nll_per_climb"] / v["loss_per_token"], tokens[mode], places=6)


class OutputTest(unittest.TestCase):
    def test_every_listed_method_has_every_seed_and_panel(self):
        meta = json.loads((training_curves.OUTPUT / "methods.json").read_text())
        rows = list(csv.DictReader((training_curves.OUTPUT / "curves.csv").open()))
        for method in meta["methods"]:
            for panel in method["panels"]:
                for series in panel["series"]:
                    seeds = {r["seed"] for r in rows if r["method"] == method["key"] and r["panel"] == panel["key"]
                             and r["series"] == series["key"]}
                    self.assertEqual(seeds, {str(s) for s in method["seeds"]}, (method["key"], panel["key"], series["key"]))
            self.assertTrue((training_curves.OUTPUT / "figures" / f"{method['key']}.png").exists())


if __name__ == "__main__":
    unittest.main()

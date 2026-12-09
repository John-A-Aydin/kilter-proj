"""Random policy: how likely are held-out Kilter climbs under a generator that knows only the decoding rules?

At every step the policy picks uniformly among the tokens the decoding rules allow (kilter/sampling.py),
EOS included once it is legal. Each scored token therefore costs log(number of legal tokens). It is
scored by the same code as every generator in Table 1 (``kilter.experiment.evaluate``), on the same
rows, by giving that code a model whose logits are all zero: once the rules mask illegal tokens, the
softmax is uniform over the rest. It ignores grade and angle, has no parameters and no seed, and is
uniform over next tokens, not over whole climbs. Writes results/random_policy/summary.json.

    .venv/bin/python experiments/random_policy.py
"""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kilter.config import load_config, write_json  # noqa: E402
from kilter.data import Board  # noqa: E402
from kilter.experiment import SPLIT_IDS, evaluate, load_dataset  # noqa: E402
from kilter.sampling import LegalTokens  # noqa: E402

CONFIG = ROOT / "configs" / "null_rule_16.toml"
OUTPUT = ROOT / "results" / "random_policy" / "summary.json"
# The split every generator in results/generation_baselines/ was scored on.
EXPECTED_FINGERPRINT = json.loads((ROOT / "results" / "generation_baselines" / "summary.json").read_text())[
    "data_fingerprint"]
MODES = ("scratch", "starts")


class UniformLogits(torch.nn.Module):
    """All-zero logits at every scored position: uniform over whatever the rules allow."""

    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, x, conditions, output_mask):
        return torch.zeros(int(output_mask.sum()), self.vocab_size, device=x.device)


def main():
    config = load_config(CONFIG)
    _, metadata, arrays = load_dataset(config)
    if metadata["fingerprint"] != EXPECTED_FINGERPRINT:
        raise ValueError("The prepared data are not the split the generators were scored on")
    board = Board.from_json(metadata["board"])
    legal = LegalTokens(board, config.data.max_holds, "cpu")
    model = UniformLogits(board.vocab_size)
    summary = {"policy": "uniform over the tokens the decoding rules allow", "config": str(CONFIG.relative_to(ROOT)),
               "data_fingerprint": metadata["fingerprint"], "vocab_size": board.vocab_size,
               "max_holds": config.data.max_holds}
    for split in ("validation", "test"):
        result = evaluate(model, arrays, SPLIT_IDS[split], "cpu", modes=MODES, legal=legal)
        summary[split] = {"rows": result["scratch"]["rows"],
                          **{f"{mode}_rules": result[mode]["nll_rules"] for mode in MODES},
                          "mean_rules": result["selection_nll_rules"]}
        print(split, json.dumps(summary[split]), flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, summary)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()

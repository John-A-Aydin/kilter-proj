"""An LSTM climb generator: the transformer's task, data and training recipe, with a recurrent network.

The transformer ``null_rule_16`` is a causal decoder over ``BOS <given> SEP <rest> EOS``. This
baseline replaces its attention blocks with a stacked LSTM and keeps everything else
(experiments/lstm_model.py has the model and the training loop):

- **Inputs**: the same token embeddings (hold embedding + MLP of the hold's geometry features +
  role embedding, tied to the output with a vocabulary bias), the same segment embedding for the
  given and remaining blocks, and the same condition network over grade, angle and the null-grade
  flag, added at every position. No position embedding, since the recurrence carries order.
- **Training**: kilter's own given-set mixture (``Collator``), batches grouped by length
  (``LengthBucketSampler``), half the rows with a null grade (redrawn every batch), the decoding
  rules in the loss (``rule_loss``), AdamW with warmup and cosine decay, and the checkpoint with the
  lowest validation ``selection_nll_rules``, stopping after 2 epochs without improvement. Every
  setting not in ``LSTMConfig`` is read from ``null_rule_16``'s config, so the recipe cannot drift.

The base configuration is sized to the transformer: width 384 and 2 layers give 2.87M parameters,
against its 2.86M. experiments/generators.py has the protocol and the scoring; outputs go to
results/lstm_generator/.

    .venv/bin/python experiments/lstm_generator.py                # sweep, then three seeds
    .venv/bin/python experiments/lstm_generator.py --stage sweep
"""
import argparse
from dataclasses import replace

from generators import ROOT, SEARCH_SEED, final, load_data, setup, sweep, train_run
from lstm_model import TRAINER, LSTMConfig

RUNS = ROOT / "runs" / "lstm_generator"
OUTPUT = ROOT / "results" / "lstm_generator"

BASE = LSTMConfig("d384_l2")
# Round 1: the parameter-matched base, then one change at a time.
ROUND_1 = (
    BASE,
    replace(BASE, name="d512_l2", d_model=512),
    replace(BASE, name="d320_l3", d_model=320, n_layers=3),
    replace(BASE, name="d384_l2_lr_2e-3", learning_rate=0.002),
)
# Round 2, after round 1: every run overfit and stopped early (best epoch 6 to 10 of 16), the larger
# model and the higher learning rate soonest, and 3 layers at width 320 did best. So: more dropout,
# a schedule short enough to finish annealing near that point, and the larger model with more dropout.
D320_L3 = replace(BASE, d_model=320, n_layers=3)
ROUND_2 = (
    replace(D320_L3, name="d320_l3_dropout_0.25", dropout=0.25),
    replace(D320_L3, name="d320_l3_epochs_10", epochs=10),
    replace(D320_L3, name="d320_l3_dropout_0.25_epochs_10", dropout=0.25, epochs=10),
    replace(BASE, name="d512_l2_dropout_0.3", d_model=512, dropout=0.3),
)
# Round 3, after round 2: the 10-epoch schedule helped (37.54, from 37.62), and more dropout hurt
# with or without it. So, from d320_l3_epochs_10: shorter still, less dropout, and wider or deeper.
SHORT = replace(D320_L3, epochs=10)
ROUND_3 = (
    replace(SHORT, name="d320_l3_epochs_8", epochs=8),
    replace(SHORT, name="d320_l3_epochs_10_dropout_0.05", dropout=0.05),
    replace(SHORT, name="d384_l3_epochs_10", d_model=384),
    replace(SHORT, name="d256_l4_epochs_10", d_model=256, n_layers=4),
)
SWEEP = ROUND_1 + ROUND_2 + ROUND_3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("sweep", "all"), default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        help="Only train these configurations on --seed (to run several at once); writes no results")
    parser.add_argument("--seed", type=int, default=SEARCH_SEED)
    args = parser.parse_args()
    device = setup(args.device)
    data = load_data()
    if args.only:
        for config in (c for c in SWEEP if c.name in args.only):
            train_run(TRAINER, config, args.seed, data, device, RUNS)
        return
    chosen, rows = sweep(TRAINER, SWEEP, data, device, RUNS, OUTPUT)
    if args.stage == "all":
        final(TRAINER, chosen, rows, data, device, RUNS, OUTPUT,
              "LSTM generator: null_rule_16's task, data and training recipe with a stacked LSTM")


if __name__ == "__main__":
    main()

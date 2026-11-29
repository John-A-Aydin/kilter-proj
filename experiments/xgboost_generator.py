"""A gradient-boosted tree (XGBoost) climb generator: the transformer's task and data, with trees.

The transformer ``null_rule_16`` predicts each next token of ``BOS <given> SEP <rest> EOS`` from
everything before it. This baseline predicts the same next token from hand-made features of the
same context (experiments/xgboost_model.py has the features, the trees and the training: grade, angle, counts per role, where the hands and
feet placed so far are, the last placed hold, and a bag of the context's (hold, role) tokens). The
next token is factored exactly into two classifiers:

    p(token | context) = p(role, or EOS | context) * p(hold | context, role)

- the **role head**: 5 classes (EOS, hand, foot, start, finish), one tree per class per round;
- the **hold head**: 476 classes, one per hold, with the target role as one more feature. It uses
  vector-leaf trees (``multi_strategy="multi_output_tree"``): one tree per round whose leaves hold
  all 476 scores. On a 40,000-climb pilot, one tree per class per round reached 3.70 nats per hold
  after 120 rounds against 3.77 for vector leaves, but scored 10 to 40 times slower, and every
  scored position needs the hold head for all 4 roles.

Together they give a log-probability for every token of the transformer's vocabulary, so
experiments/generators.py scores the trees with kilter's own likelihood code and decoding rules,
exactly as it scores the transformer.

Training rows come from the transformer's own pipeline: each training climb gets one given set
from ``kilter.data.Collator``'s mixture and a null grade with probability ``p_null_grade``, and
every position after SEP becomes one row. The transformer draws a new given set and null grade
each epoch; the trees see one draw. The role head uses every training climb. The hold head uses
``hold_climbs`` of them, drawn at random: its gradients take 476 numbers per row, so 100,000
climbs (955,000 rows) fill a 16 GB GPU, and the trees kept on it take more each round. Both heads stop early on the same kind of rows drawn from
validation (every validation climb for the role head, ``EARLY_STOPPING_CLIMBS`` of them for the
hold head). Unlike ``null_rule_16``, the trees are not trained with the decoding rules in the loss;
they are scored with them.

    .venv/bin/python experiments/xgboost_generator.py                # sweep, then three seeds
    .venv/bin/python experiments/xgboost_generator.py --stage sweep
"""
import argparse
from dataclasses import replace

from generators import ROOT, final, load_data, setup, sweep
from xgboost_model import TRAINER, TreeConfig

RUNS = ROOT / "runs" / "xgboost_generator"
OUTPUT = ROOT / "results" / "xgboost_generator"

# Tried first and not in the sweep: TreeConfig("depth_6_lr_0.1"), the defaults (100,000 climbs,
# learning rate 0.1). Its hold head ran out of GPU memory at round 2,000, still improving (3.565 nats
# per hold on its early-stopping rows), since the trees it keeps on the GPU take memory too. So the
# sweep uses 80,000 climbs, and starts from a higher learning rate, to finish in fewer rounds.
BASE = TreeConfig("climbs_80k_lr_0.2", hold_climbs=80_000, learning_rate=0.2)
# Round 2, after round 1: the hold head stopped at round 961 (3.614 nats per hold), short of the 3.565
# the slower learning rate had reached by round 2,000. With 80,000 climbs there is memory for it now.
# And sampling fewer features per tree, which regularizes and is faster.
ROUND_2 = (
    replace(BASE, name="climbs_80k_lr_0.1", learning_rate=0.1),
    replace(BASE, name="climbs_80k_lr_0.2_features_0.5", colsample_bytree=0.5),
)
SWEEP = (BASE, *ROUND_2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("sweep", "all"), default="all")
    args = parser.parse_args()
    device = setup("cuda")
    data = load_data()
    chosen, rows = sweep(TRAINER, SWEEP, data, device, RUNS, OUTPUT)
    if args.stage == "all":
        final(TRAINER, chosen, rows, data, device, RUNS, OUTPUT,
              "XGBoost generator: null_rule_16's task and data, with a role head and a vector-leaf hold head")


if __name__ == "__main__":
    main()

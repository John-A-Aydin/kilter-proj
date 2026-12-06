"""Validation curves for fine-tuning on PointGrade's MoonBoard 2016 split, from pretrained and random starts.

Reads the per-epoch log lines of ``pointgrade_comparison.py --plateau`` (logs/pointgrade_plateau.log), saves them to
results/pointgrade_comparison/curves_plateau.json, and plots validation MSE and within-one accuracy against
epoch for every variant and seed. A dot marks each run's best epoch (lowest validation MSE, the checkpoint kept).

    .venv/bin/python experiments/plot_pointgrade_curves.py [--log logs/pointgrade_plateau.log]
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results" / "pointgrade_comparison"
# Fixed order: identity follows the variant, never its rank.
VARIANTS = {"incl_mb2016": ("Pretrained, all boards", "#257de0"),
            "except_mb2016": ("Pretrained, MoonBoard 2016 held out", "#f47230"),
            "scratch": ("Random initialisation", "#00b894")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read_curves(log):
    curves = defaultdict(lambda: defaultdict(list))
    for line in Path(log).read_text().splitlines():
        if not line.startswith("{"):
            continue
        entry = json.loads(line)
        if entry.get("phase") != "grade":
            continue
        variant, seed = entry["run"].rsplit("_s", 1)
        run = curves[variant][seed]
        run.append({"epoch": entry["epoch"], "mse": entry["validation_mse"],
                    "within_one": entry["validation_within_one_grade"]})
    return {v: dict(seeds) for v, seeds in curves.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", default=str(ROOT / "logs" / "pointgrade_plateau.log"))
    args = parser.parse_args()
    curves = read_curves(args.log)
    (OUTPUT / "curves_plateau.json").write_text(json.dumps(curves, indent=1) + "\n")

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 3.6), sharex=True, constrained_layout=True)
    panels = (("mse", "Validation MSE (grades$^2$)", True), ("within_one", "Validation within one grade", False))
    for ax, (key, label, log_scale) in zip(axes, panels):
        for variant, (name, color) in VARIANTS.items():
            for i, (seed, run) in enumerate(sorted(curves[variant].items())):
                epochs = [r["epoch"] for r in run]
                values = [r[key] for r in run]
                ax.plot(epochs, values, color=color, linewidth=1.0, alpha=0.9, label=name if i == 0 else None,
                        solid_capstyle="round")
                best = min(run, key=lambda r: r["mse"])
                ax.plot(best["epoch"], best[key], "o", markersize=3.5, color=color,
                        markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        if log_scale:
            ax.set_yscale("log")
            ax.set_yticks([0.6, 1, 2, 4, 8])
            ax.set_yticklabels(["0.6", "1", "2", "4", "8"])
            ax.minorticks_off()
        ax.set_ylabel(label, color=TEXT)
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].set_xlabel("Fine-tuning epoch", color=TEXT)
    axes[1].set_xlim(0, None)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right", labelcolor=TEXT, handlelength=1.5)
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"grading_curves.{suffix}", dpi=300)
    print(json.dumps({v: {s: min(r, key=lambda x: x["mse"])["epoch"] for s, r in seeds.items()}
                      for v, seeds in curves.items()}))


if __name__ == "__main__":
    main()

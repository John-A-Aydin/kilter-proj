"""User study: climbs generated on the Kilter Board at 45 degrees, tried and rated by participants.

Each row of results/user_study/ratings.csv is one generated climb: the grade requested from the model,
the grade the participant gave it after trying it, and the participant's quality rating from 0 to 5. This
script prints summary statistics and draws results/user_study/user_study.pdf: the participant's grade against
the requested grade (top) and the quality rating (bottom). Each participant's points are offset
horizontally so that equal values stay visible.

    .venv/bin/python experiments/user_study.py
"""
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RATINGS = ROOT / "results" / "user_study" / "ratings.csv"
FIGURE = ROOT / "results" / "user_study" / "user_study.pdf"
# Fixed order, as in plot_pointgrade_curves.py: identity follows the participant, never its rank.
COLORS = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "s", "^")
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OFFSET = 0.15
LABEL_AT = 4.4  # where the diagonal is labelled, in grades


def read(path=RATINGS):
    with open(path, newline="") as source:
        return [{"participant": int(r["participant"]), "requested": int(r["requested_grade"]),
                 "given": int(r["participant_grade"]), "quality": float(r["quality"])} for r in csv.DictReader(source)]


def summary(rows):
    errors = [r["given"] - r["requested"] for r in rows]
    exact = [r["quality"] for r in rows if r["given"] == r["requested"]]
    missed = [r["quality"] for r in rows if r["given"] != r["requested"]]
    result = {"climbs": len(rows), "participants": len({r["participant"] for r in rows}),
              "exact": len(exact), "harder": sum(e > 0 for e in errors), "easier": sum(e < 0 for e in errors),
              "mean_signed_error": sum(errors) / len(errors), "mean_absolute_error": sum(map(abs, errors)) / len(errors),
              "mean_quality": sum(r["quality"] for r in rows) / len(rows),
              "mean_quality_exact": sum(exact) / len(exact), "mean_quality_missed": sum(missed) / len(missed)}
    for participant in sorted({r["participant"] for r in rows}):
        own = [r for r in rows if r["participant"] == participant]
        result[f"participant_{participant}"] = {
            "requested": [r["requested"] for r in own], "exact": sum(r["given"] == r["requested"] for r in own),
            "mean_signed_error": sum(r["given"] - r["requested"] for r in own) / len(own),
            "mean_quality": sum(r["quality"] for r in own) / len(own)}
    return result


def plot(rows, path=FIGURE):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": TEXT,
                         "ytick.labelcolor": TEXT, "axes.linewidth": 0.6})
    participants = sorted({r["participant"] for r in rows})
    requested = [r["requested"] for r in rows]
    given = [r["given"] for r in rows]
    x_low, x_high = min(requested) - 0.5, max(requested) + 0.5
    y_low, y_high = min(requested + given) - 0.5, max(requested + given) + 0.5
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(3.3, 3.6), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 2], "hspace": 0.08})
    top.plot([y_low, y_high], [y_low, y_high], color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    for index, participant in enumerate(participants):
        own = [r for r in rows if r["participant"] == participant]
        shift = (index - (len(participants) - 1) / 2) * OFFSET
        style = {"marker": MARKERS[index], "s": 26, "color": COLORS[index], "edgecolor": "white",
                 "linewidth": 0.6, "zorder": 3}
        top.scatter([r["requested"] + shift for r in own], [r["given"] for r in own],
                    label=f"Participant {participant}", **style)
        bottom.scatter([r["requested"] + shift for r in own], [r["quality"] for r in own], **style)
    for axis in (top, bottom):
        axis.set_xlim(x_low, x_high)
        axis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        axis.set_axisbelow(True)
        axis.tick_params(length=2.5, width=0.6)
    top.set_ylim(y_low, y_high)
    y_grades = range(int(y_low + 0.5), int(y_high - 0.5) + 1)
    top.set_yticks(list(y_grades), [f"V{g}" for g in y_grades])
    top.set_ylabel("Participant's grade")
    # Label the diagonal along its slope, just below it, where no climb falls.
    figure.canvas.draw()
    (x0, y0), (x1, y1) = top.transData.transform([(0, 0), (1, 1)])
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    top.text(LABEL_AT, LABEL_AT - 0.4, "as requested", rotation=angle, rotation_mode="anchor",
             ha="center", va="top", fontsize=7, color=MUTED)
    top.legend(loc="lower right", frameon=False, handletextpad=0.2, borderaxespad=0.3)
    bottom.set_ylim(-0.3, 5.3)
    bottom.set_yticks(range(6))
    bottom.set_ylabel("Quality (0–5)")
    x_grades = range(int(x_low + 0.5), int(x_high - 0.5) + 1)
    bottom.set_xticks(list(x_grades), [f"V{g}" for g in x_grades])
    bottom.set_xlabel("Grade requested from the model")
    figure.align_ylabels((top, bottom))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def main():
    rows = read()
    for key, value in summary(rows).items():
        print(key, value)
    plot(rows)
    print("wrote", FIGURE.relative_to(ROOT))


if __name__ == "__main__":
    main()

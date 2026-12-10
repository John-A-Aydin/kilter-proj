"""Figures for the class presentation, written to presentation/figures/ as PNG.

    .venv/bin/python presentation/make_figures.py

Board art is Boardsesh's Kilter Original 12x12 layout images (Apache-2.0, web/public/vendor/boardsesh/).
Every number comes from results/ or data/; nothing is retrained.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "figures"
ART = ROOT / "web" / "public" / "vendor" / "boardsesh"
ATTENTION = ROOT / "results" / "attention_climb" / "drawing_the_priest_40.json"

GARNET = "#73000A"
INK = "#222222"
MUTED = "#6B6B6B"
# Kilter's own LED colours, as the website draws them.
ROLE_COLORS = {"start": "#00FF00", "hand": "#4DF5FD", "finish": "#FF00FF", "foot": "#FFAA00"}
WIDTH, HEIGHT = 1080, 1170          # board art in pixels
PX_PER_INCH = WIDTH / 144           # the 12 ft frame is 144 in wide
PAD = 45

plt.rcParams.update({"font.family": ["Lato", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def board_art():
    """The bolt-on and screw-on layers over black, as one RGB array."""
    base = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 255))
    for name in ("45-1.webp", "46-1.webp"):
        base.alpha_composite(Image.open(ART / name).convert("RGBA").resize((WIDTH, HEIGHT)))
    return np.asarray(base.convert("RGB"))


def board_holds():
    """Hold id -> pixel centre on the board art."""
    board = json.loads(ATTENTION.read_text())["board"]
    return {h["id"]: (h["x"] * WIDTH, (1 - h["y"]) * HEIGHT) for h in board}


def board_axes(size=(4.2, 4.55), dim=0.0):
    fig, ax = plt.subplots(figsize=size, facecolor="black")
    art = board_art().astype(float)
    if dim:
        art = art * (1 - dim)
    ax.imshow(art.astype(np.uint8), extent=(0, WIDTH, HEIGHT, 0))
    ax.set_xlim(-PAD, WIDTH + PAD)          # padding so rings on the edge are not cut
    ax.set_ylim(HEIGHT + PAD, -PAD)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def ring(ax, xy, color, radius=34, width=4.0, **kw):
    ax.add_patch(Circle(xy, radius, fill=False, edgecolor=color, linewidth=width, **kw))


def save(fig, name, **kw):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=220, facecolor=fig.get_facecolor(), **kw)
    plt.close(fig)
    print("wrote", OUT / name)


def climb():
    return json.loads(ATTENTION.read_text())["climb"]


def figure_climb():
    """Drawing the Priest at 40 degrees, lit as on the wall."""
    holds = board_holds()
    fig, ax = board_axes(dim=0.35)
    for h in climb()["holds"]:
        ring(ax, holds[h["hold"]], ROLE_COLORS[h["role"]])
    save(fig, "board_climb.png")


def figure_order():
    """The same climb, each hold numbered by its place in the token sequence."""
    holds = board_holds()
    fig, ax = board_axes(dim=0.45)
    for i, h in enumerate(climb()["holds"], start=1):
        x, y = holds[h["hold"]]
        ring(ax, (x, y), ROLE_COLORS[h["role"]])
        left = x > WIDTH - 140
        ax.text(x - 40 if left else x + 40, y - 30, str(i), color="white", fontsize=11, fontweight="bold",
                ha="right" if left else "left", va="center")
    save(fig, "board_order.png")


def token_labels(tokens):
    labels, counts = [], {}
    short = {"start": "S", "hand": "H", "finish": "Fin", "foot": "Ft"}
    for t in tokens:
        if t["kind"] != "hold":
            labels.append(t["kind"])
            continue
        counts[t["role"]] = counts.get(t["role"], 0) + 1
        labels.append(f"{short[t['role']]}{counts[t['role']]}")
    return labels


def figure_attention():
    """Head-averaged attention in the first and last layer, scratch mode."""
    mode = json.loads(ATTENTION.read_text())["modes"]["scratch"]
    n = len(mode["tokens"])
    weights = np.zeros((6, 6, n, n))
    for layer in range(6):
        for head in range(6):
            for i, row in enumerate(mode["attention"][layer][head]):
                weights[layer, head, i, :len(row)] = row
    labels = token_labels(mode["tokens"])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.3))
    for ax, layer in zip(axes, (0, 5)):
        matrix = np.ma.masked_where(np.triu(np.ones((n, n)), 1) > 0, weights[layer].mean(0))
        cmap = matplotlib.colormaps["Greys"].copy()
        cmap.set_bad("white")
        image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(n), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(n), labels, fontsize=8)
        ax.set_title(f"Layer {layer + 1} (mean of 6 heads)", fontsize=11, color=INK)
        ax.set_xlabel("attends to", fontsize=9, color=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("token just read", fontsize=9, color=MUTED)
    fig.tight_layout()
    bar = fig.colorbar(image, ax=list(axes), fraction=0.025, pad=0.02, label="attention weight")
    bar.set_ticks([0, 0.25, 0.5, 0.75, 1.0], labels=["0", "0.25", "0.5", "0.75", "1"])
    save(fig, "attention.png", bbox_inches="tight", pad_inches=0.05)


# The author's beta for Drawing the Priest: which hand moves at each step, and to which hold, in the
# attention figure's hold names (holds 1-11 of board_order.png are S1, S2, H1-H8 and Fin1).
BETA_START = {"Left": "S1", "Right": "S2"}
BETA_MOVES = [("Left", "H1"), ("Left", "H2"), ("Right", "H3"), ("Left", "H5"), ("Right", "H4"),
              ("Right", "H6"), ("Left", "H7"), ("Right", "H8"), ("Left", "Fin1"), ("Right", "Fin1")]


def figure_beta():
    """Each hand's hold after every move of the beta, one column per move."""
    names = token_labels(json.loads(ATTENTION.read_text())["modes"]["scratch"]["tokens"])
    assert all(hold in names for _, hold in BETA_MOVES) and set(BETA_START.values()) <= set(names)
    hands = ("Left", "Right")
    states = [dict(BETA_START)]
    for hand, hold in BETA_MOVES:
        states.append({**states[-1], hand: hold})
    fig, ax = plt.subplots(figsize=(8.6, 1.15))
    for column, state in enumerate(states):
        moved = BETA_MOVES[column - 1][0] if column else None
        for row, hand in enumerate(hands):
            active = hand == moved
            ax.add_patch(Rectangle((column - 0.42, row - 0.32), 0.84, 0.64, linewidth=0,
                                   facecolor=GARNET if active else "#EFEFEF"))
            ax.text(column, row, state[hand], ha="center", va="center", fontsize=10,
                    color="white" if active else (INK if column == 0 else MUTED),
                    fontweight="bold" if active else "normal")
            if active:
                ax.annotate("", xy=(column - 0.43, row), xytext=(column - 0.57, row),
                            arrowprops=dict(arrowstyle="-|>", color=GARNET, lw=1.2, shrinkA=0, shrinkB=0))
    ax.set_xticks(range(len(states)), ["start"] + [str(i) for i in range(1, len(states))], fontsize=9)
    ax.set_yticks(range(len(hands)), [f"{h} hand" for h in hands], fontsize=10)
    ax.set_xlim(-0.55, len(states) - 0.45)
    ax.set_ylim(len(hands) - 0.5, -0.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    save(fig, "beta.png", bbox_inches="tight", pad_inches=0.05)


def figure_labels():
    """Every hold coloured by its hand-labelled type."""
    colors = {"jug": "#2ECC71", "edge": "#4DF5FD", "pinch": "#FF00FF", "sloper": "#FFD400", "foot": "#FF8A00"}
    with (ROOT / "data" / "hold_labels.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    fig, ax = board_axes(size=(4.2, 4.55), dim=0.55)
    for r in rows:
        x, y = float(r["hold_x"]) * WIDTH, (1 - float(r["hold_y"])) * HEIGHT
        color = colors[r["type"]]
        ax.add_patch(Circle((x, y), 16, color=color, linewidth=0))
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=c,
                          label=f"{t} ({sum(r['type'] == t for r in rows)})") for t, c in colors.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, frameon=False,
              fontsize=8, handletextpad=0.2, columnspacing=0.8, labelcolor="white")
    fig.subplots_adjust(0, 0.06, 1, 1)
    save(fig, "board_labels.png")


def figure_kernel():
    """The body-sized kernel (23 x 23 cells of 4 in) and the half-body one (11 x 11), on the climb."""
    holds = board_holds()
    ys = sorted({round(v[1], 3) for v in holds.values()})
    row_px = np.median(np.diff(ys))                  # one 4 in grid row, in pixels
    py_per_inch = row_px / 4 if row_px > 0 else PX_PER_INCH
    fig, ax = board_axes(dim=0.45)
    steps = climb()["holds"]
    nxt = 6                                          # the kernel is centred on the 7th hold, the next to be placed
    for i, h in enumerate(steps):                    # holds from the 7th on are not generated yet: faded
        ring(ax, holds[h["hold"]], ROLE_COLORS[h["role"]], alpha=1.0 if i < nxt else 0.25)
    cx, cy = holds[steps[nxt]["hold"]]               # a hand hold in the middle of the climb
    for cells, style, label in ((23, "-", "23 × 23 cells, 2.34 m"), (11, "--", "11 × 11 cells")):
        w, h = cells * 4 * PX_PER_INCH, cells * 4 * py_per_inch
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, edgecolor="white", linewidth=2.2,
                               linestyle=style))
        ax.text(cx - w / 2 + 12, cy - h / 2 + 14, label, color="white", fontsize=9, va="top", ha="left",
                fontweight="bold")
    ax.add_patch(Circle((cx, cy), 10, color="white"))
    save(fig, "board_kernel.png")


LAYOUT_KEYS = (("kilter", 1), ("tension", 9), ("tension", 10), ("tension", 11),
               ("moonboard", 2), ("moonboard", 3), ("moonboard", 4), ("moonboard", 5))


def figure_layouts():
    """One picture per layout of every hold on the wall, all on the same canvas and scale (inches), centred and
    standing on a common baseline, so they line up as table columns."""
    points = {key: [] for key in LAYOUT_KEYS}
    with (ROOT / "data" / "training" / "hold_vocabulary.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            points[("kilter", 1)].append((float(r["raw_x"]), float(r["raw_y"])))
    with (ROOT / "data" / "training" / "multiboard" / "holds.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            points[(r["board"], int(r["layout_id"]))].append((float(r["x_in"]), float(r["y_in"])))
    for key in LAYOUT_KEYS:
        xy = np.asarray(points[key])
        xy[:, 0] -= (xy[:, 0].min() + xy[:, 0].max()) / 2
        xy[:, 1] -= xy[:, 1].min()
        points[key] = xy
    half = max(np.abs(xy[:, 0]).max() for xy in points.values()) + 3
    top = max(xy[:, 1].max() for xy in points.values()) + 3
    for key in LAYOUT_KEYS:
        xy = points[key]
        fig = plt.figure(figsize=(1.6, 1.6 * (top + 3) / (2 * half)))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.scatter(xy[:, 0], xy[:, 1], s=3.2, color="black", linewidths=0)
        ax.set_xlim(-half, half)
        ax.set_ylim(-3, top)
        ax.set_aspect("equal")
        ax.axis("off")
        save(fig, f"layout_{key[0]}_{key[1]}.png")


def dataset_stats():
    """Per-layout statistics of the rows the models train and are scored on (data/training/, with the duplicate
    training rows removed as in the paper). Writes datasets.json."""
    sys.path.insert(0, str(ROOT / "experiments"))
    from conv_transformer import generation_data
    from multiboard_model import EXCLUDED, LAYOUTS, load_data
    assert tuple(LAYOUTS) == LAYOUT_KEYS
    data = load_data(generation_data())
    arrays = data["arrays"]
    lengths = np.diff(arrays["offsets"])
    used = json.loads((ROOT / "data" / "training" / "multiboard" / "summary.json").read_text())["layouts"]
    with (ROOT / "data" / "training" / "hold_vocabulary.csv").open(newline="") as file:
        kilter_holds = sum(1 for _ in csv.DictReader(file))
    stats = {}
    for i, key in enumerate(LAYOUT_KEYS):
        rows = (arrays["splits"] != EXCLUDED) & (arrays["layouts"] == i)
        name = f"{key[0]}_{key[1]}"
        stats[name] = {
            "rows": int(rows.sum()),
            "holds_used": kilter_holds if key == ("kilter", 1) else used[name]["holds_used"],
            "holds_per_climb": float(lengths[rows].mean()),
            "median_grade": int(np.median(arrays["conditions"][rows, 0])),
            "wall_angles": int(len(np.unique(np.rint(arrays["conditions"][rows, 1] * 90)))),
            "single_ascent": float((arrays["ascents"][rows] == 1).mean()),
        }
    (OUT / "datasets.json").write_text(json.dumps(stats, indent=1) + "\n")
    print("wrote", OUT / "datasets.json")


def figure_confusion():
    """Kilter test grades against the fine-tuned multi-board convolution model (seed 42), rounded."""
    sys.path.insert(0, str(ROOT / "experiments"))
    import graders
    arrays, _, _ = graders.generator_arrays()
    test = np.flatnonzero(arrays["splits"] == graders.TEST)
    truth = arrays["conditions"][test, 0].astype(int)
    saved = np.load(ROOT / "results" / "conv_finetune_grader" / "multiboard" / "test_predictions.npz")
    predicted = saved["predictions"][list(saved["seeds"]).index(42)]
    top = 11
    t = np.clip(truth, 0, top)
    p = np.clip(np.rint(predicted).astype(int), 0, top)
    counts = np.zeros((top + 1, top + 1))
    np.add.at(counts, (t, p), 1)
    share = counts / counts.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    image = ax.imshow(share * 100, cmap="Greys", vmin=0, vmax=60)
    ticks = [f"V{i}" for i in range(top)] + [f"V{top}+"]
    ax.set_xticks(range(top + 1), ticks, rotation=90, fontsize=8)
    ax.set_yticks(range(top + 1), ticks, fontsize=8)
    ax.set_xlabel("Predicted grade (rounded)", fontsize=10)
    ax.set_ylabel("Community grade", fontsize=10)
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label="% of each community grade")
    fig.tight_layout()
    save(fig, "confusion.png")
    exact = (t == p).mean()
    within = (np.abs(t - p) <= 1).mean()
    rmse = np.sqrt(((predicted - truth) ** 2).mean())
    print(f"confusion: {len(t)} rows, exact {exact:.3f}, within one {within:.3f}, RMSE {rmse:.3f}")
    (OUT / "confusion.json").write_text(json.dumps({"rows": int(len(t)), "seed": 42, "exact": exact,
                                                    "within_one": within, "rmse": rmse}, indent=1))


def figure_probe_confusion():
    """Hand-type confusion of logistic regression on the convolution transformer's hold vectors, mean of three seeds.

    Reads figures/probe_confusion.json, written from experiments/hold_label_probes.py --model conv; the stored
    results/hold_label_probes_conv/summary.json predates the hand_type_confusion field.
    """
    saved = json.loads((OUT / "probe_confusion.json").read_text())
    counts = np.mean(list(saved["confusion_by_seed"].values()), 0)
    share = counts / counts.sum(1, keepdims=True) * 100
    names = [t.capitalize() for t in saved["types"]]
    totals = counts.sum(1).round().astype(int)
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    ax.imshow(share, cmap="Greys", vmin=0, vmax=100)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{share[i, j]:.0f}%", ha="center", va="center", fontsize=11,
                    color="white" if share[i, j] > 55 else "black")
    ax.set_xticks(range(len(names)), names, fontsize=11)
    ax.set_yticks(range(len(names)), [f"{n} ({c})" for n, c in zip(names, totals)], fontsize=11)
    ax.set_xlabel("Predicted type", fontsize=12)
    ax.set_ylabel("Labelled type (holds)", fontsize=12)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "probe_confusion.png")
    print(f"probe confusion: balanced accuracy {np.diag(share).mean():.1f}%")


def figure_curves():
    """Kilter validation loss by epoch, mean over three seeds (paper Figure 2)."""
    curves = {
        ("Transformer, Kilter only", "0.6", "--"): [3.6350, 3.4266, 3.3489, 3.3169, 3.2839, 3.2476, 3.2340, 3.2257,
                                                   3.2206, 3.2100, 3.2049, 3.2022, 3.1998, 3.2044],
        ("+ convolution, Kilter only", "black", "--"): [3.5604, 3.3805, 3.3134, 3.2860, 3.2560, 3.2218, 3.2096,
                                                       3.2011, 3.1972, 3.1879, 3.1838, 3.1811, 3.1795, 3.1832],
        ("Transformer, all boards", "0.6", "-"): [3.5438, 3.3815, 3.3116, 3.2814, 3.2568, 3.2477, 3.2373, 3.2128,
                                                 3.2121, 3.2054, 3.1889, 3.1907, 3.1833, 3.1819, 3.1808, 3.1821],
        ("+ convolution, all boards", "black", "-"): [3.4890, 3.3370, 3.2758, 3.2506, 3.2281, 3.2233, 3.2102,
                                                     3.1879, 3.1893, 3.1856, 3.1709, 3.1717, 3.1650, 3.1643, 3.1632,
                                                     3.1646],
    }
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for (name, color, style), values in curves.items():
        ax.plot(range(1, len(values) + 1), values, color=color, linestyle=style, linewidth=1.6, label=name)
    ax.set_xlim(1, 16)
    ax.set_ylim(3.15, 3.36)
    ax.set_xticks(range(2, 17, 2))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Kilter validation loss (nats per token)")
    ax.grid(color="0.9", linewidth=0.6)
    ax.legend(frameon=False, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, "curves.png")


def figure_grading_curves():
    """MoonBoard 2016 fine-tuning on PointGrade's split: validation MSE by epoch, mean over three seeds, read
    from the paper's Figure (paper/main.tex, fig:grading-curves), with the same dotted reference lines."""
    import re
    tex = (ROOT / "paper" / "main.tex").read_text()
    block = tex[tex.index("xlabel={Fine-tuning epoch}"):tex.index("\\label{fig:grading-curves}")]
    pairs = re.findall(r"\\addplot\[thick[^\]]*\] coordinates \{([^}]*)\};\s*\\addlegendentry\{([^}]*)\}", block)
    styles = {"Pretrained, all boards": ("black", "-"), "Pretrained, MoonBoard 2016 held out": ("0.55", "-"),
              "From scratch": ("black", "--")}
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    curves = {}
    for coordinates, name in pairs:
        xy = np.array([[float(v) for v in point.split(",")] for point in re.findall(r"\(([^)]*)\)", coordinates)])
        curves[name] = xy
        color, style = styles[name]
        ax.plot(xy[:, 0], xy[:, 1], color=color, linestyle=style, linewidth=1.6, label=name)
    best = curves["From scratch"][:, 1].min()
    ax.axhline(best, color="black", linestyle=":", linewidth=1.2)
    for name in ("Pretrained, all boards", "Pretrained, MoonBoard 2016 held out"):
        xy = curves[name]
        epoch = xy[np.argmax(xy[:, 1] <= best), 0]          # first epoch at or below the best from scratch
        ax.plot([epoch, epoch], [0.55, best], color=styles[name][0], linestyle=":", linewidth=1.2)
        ax.text(epoch, 0.565, f" {epoch:.0f}", fontsize=11, color=styles[name][0], va="bottom", ha="left")
    ax.text(2, best * 0.985, "best from scratch", fontsize=11, va="top")
    ax.set_yscale("log")
    ax.set_ylim(0.55, 9.5)
    ax.set_xlim(1, 86)
    ax.set_yticks([0.7, 1, 2, 4, 8], labels=["0.7", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("Fine-tuning epoch", fontsize=12)
    ax.set_ylabel("Validation MSE (grades²)", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.grid(color="0.9", linewidth=0.6)
    ax.legend(frameon=False, fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, "grading_curves.png")


def figure_user_study():
    source = ROOT / "paper" / "figures" / "user_study.pdf"
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(source), str(OUT / "user_study")],
                   check=True)
    print("wrote", OUT / "user_study.png")


if __name__ == "__main__":
    figure_climb()
    figure_order()
    figure_attention()
    figure_beta()
    figure_labels()
    figure_kernel()
    figure_layouts()
    dataset_stats()
    figure_curves()
    figure_grading_curves()
    figure_user_study()
    figure_confusion()
    figure_probe_confusion()

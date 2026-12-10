"""Build the class presentation as one self-contained HTML file, styled after the USC template of the
earlier AI4Society deck.

    .venv/bin/python presentation/make_figures.py   # the figures, if the data changed
    .venv/bin/python presentation/build_html.py     # writes presentation/index.html

Keys: arrows / space / PageUp / PageDown to move, Home / End, N for speaker notes, F for full screen.
Printing gives one slide per page. Every number is from the paper (paper/main.tex) or results/.
"""
import base64
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
OUTPUT = HERE / "index.html"


def image(name, alt, style=""):
    data = base64.b64encode((FIGURES / name).read_bytes()).decode()
    mime = "jpeg" if name.endswith(".jpg") else "png"
    return f'<img src="data:image/{mime};base64,{data}" alt="{html.escape(alt)}" style="{style}">'


def bullets(*items):
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


RULE = "rule"          # a row of a table: a thin rule between two groups of rows


def best(value):
    """A table cell marked as the best in its column."""
    return f"<b>{value}</b>"


def group(label, small=False):
    """A table row naming the group of rows below it, as in the paper's tables; small for a quieter label."""
    return ("group", label, small)


def table(header, rows, align=None):
    """Rows are lists of cells, RULE for a rule between groups, or group(label) for a group heading."""
    align = align or ["left"] + ["right"] * (len(header) - 1)
    head = "".join(f'<th style="text-align:{a}">{h}</th>' for h, a in zip(header, align))
    body, ruled = [], False
    for row in rows:
        if row == RULE:
            ruled = True
            continue
        cls = ' class="ruled"' if ruled else ""
        ruled = False
        if isinstance(row, tuple) and row[0] == "group":
            kind = "group small" if row[2] else "group"
            body.append(f'<tr{cls}><td class="{kind}" colspan="{len(header)}">{row[1]}</td></tr>')
            continue
        body.append(f"<tr{cls}>" + "".join(f'<td style="text-align:{a}">{c}</td>' for c, a in zip(row, align))
                    + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def content(title, body, notes):
    return f"""<section class="slide content">
<div class="sidebar"></div>
<h1>{title}</h1>
<div class="body">{body}</div>
<aside class="notes">{html.escape(notes)}</aside>
</section>"""


def two(left, right, split="1fr 1fr"):
    return f'<div class="two" style="grid-template-columns:{split}"><div>{left}</div><div class="figure">{right}</div></div>'


def caption(words):
    return f'<p class="caption">{words}</p>'


BOARD_SOURCE = caption("Board image: Boardsesh (Apache-2.0)")

SLIDES = []

SLIDES.append(f"""<section class="slide title-slide">
<h1>A Model for Generating and Grading<br>Climbs on Standardized Climbing Boards</h1>
<div class="rule"></div>
<p class="presenter">John Aydin</p>
{image("title_photo.jpg", "A climber on a steep LED climbing board")}
<div class="band">{image("usc_logo.png", "University of South Carolina")}<p>CSCE 883 Final Project</p></div>
<aside class="notes">My project is one model for standardized climbing boards that can generate climbs,
finish partial ones and grade them. I'll go through it in the order it happened, including what didn't work.</aside>
</section>""")

def datasets_table():
    """Per-layout statistics laid out like the paper's ablation table: board families over their layouts."""
    stats = json.loads((FIGURES / "datasets.json").read_text())
    families = [("Kilter", [("kilter_1", "12×12")]),
                ("Tension", [("tension_9", "TB1"), ("tension_10", "TB2 Mirror"), ("tension_11", "TB2 Spray")]),
                ("MoonBoard", [("moonboard_2", "2016"), ("moonboard_3", "2024"), ("moonboard_4", "Masters 2017"),
                               ("moonboard_5", "Masters 2019")])]
    layouts = [key for _, members in families for key, _ in members]
    top = "<th></th>" + "".join(f'<th class="family" colspan="{len(m)}"><span>{f}</span></th>' for f, m in families)
    names = "<th></th>" + "".join(f"<th>{n}</th>" for _, m in families for _, n in m)
    pictures = "<td></td>" + "".join(
        f'<td class="layout">{image(f"layout_{k}.png", f"Holds of {n}", "width:100%")}</td>'
        for _, m in families for k, n in m)
    rows = [("Holds used", lambda v: f"{v['holds_used']:,}"),
            ("Climb–angle rows", lambda v: f"{v['rows']:,}"),
            ("Holds per climb", lambda v: f"{v['holds_per_climb']:.1f}"),
            ("Wall angles", lambda v: str(v["wall_angles"]))]
    body = "".join(f"<tr><td>{label}</td>" + "".join(f"<td>{fmt(stats[k])}</td>" for k in layouts) + "</tr>"
                   for label, fmt in rows)
    return (f'<table class="layouts"><thead><tr>{top}</tr><tr>{names}</tr></thead>'
            f'<tbody><tr class="pictures">{pictures}</tr>{body}</tbody></table>')


def grade_scale():
    """V0 to V17 as a row of coloured chips, easy green to hard black, with a few landmarks underneath."""
    stops = [(0, (46, 160, 67)), (5, (240, 190, 30)), (9, (226, 90, 30)), (13, (190, 20, 40)), (17, (25, 25, 25))]
    chips = []
    for v in range(18):
        (a, ca), (b, cb) = next((s, t) for s, t in zip(stops, stops[1:]) if s[0] <= v <= t[0])
        f = (v - a) / (b - a)
        r, g, bl = (round(x + (y - x) * f) for x, y in zip(ca, cb))
        ink = "#222" if 3 <= v <= 6 else "#fff"
        chips.append(f'<span style="background:rgb({r},{g},{bl});color:{ink}">V{v}</span>')
    marks = [(0, "beginner", "left"), (5, "intermediate", "center"),
             (10, "advanced", "center"), (17, "a handful of people", "right")]
    notes = "".join(
        f'<span style="left:{(v + 0.5) / 18 * 100:.2f}%;'
        + {"left": "transform:translateX(-30px)", "center": "transform:translateX(-50%)",
           "right": "transform:translateX(calc(-100% + 30px))"}[where] + f'">{label}</span>'
        for v, label, where in marks)
    return f'<div class="vscale"><div class="chips">{"".join(chips)}</div><div class="marks">{notes}</div></div>'


SLIDES.append(content("Background",
    '<p style="margin:0 0 26px">I am training a model to <b>generate</b> and <b>grade</b> climbs on standardized climbing boards, '
    "where a climb is a set of lit-up holds, each with a role: start, finish, hand or foot.</p>"
    + datasets_table()
    + caption("A row is a climb at one wall angle with a consensus grade.")
    + grade_scale(),
    "A climbing board is a steep wall of holds with an LED at each one. It is standardized: every copy of a layout "
    "has the same holds in the same places, so a climb, a set of holds each lit as start, hand, finish or foot, can "
    "be repeated on any copy of the board. I am training one model to generate and grade these climbs. There are "
    "three board families and eight layouts. Kilter is the main board of the project, with the most climbs on a "
    "single layout. Tension has three layouts and the MoonBoard four editions, which are smaller, have fewer holds "
    "per climb, no foot holds and only two wall angles. All climbs come from the public Boardsesh snapshots. Each "
    "example is a climb at one wall angle with a consensus grade. Grades are on the V-scale, from V0, "
    "where most people start, to V17, which only a handful of people have ever climbed. The V is for Vermin, "
    "the nickname of John Sherman, who made the scale up at Hueco Tanks."))

SLIDES.append(content("Related Work", """<div class="two tight" style="grid-template-columns:1fr 1fr"><div>
<h2>Grade prediction</h2>""" + bullets(
    "Mostly on MoonBoard 2016",
    "CNNs on the hold grid, LSTMs over move sequences, transformer encoders",
    "PointGrade adds 3D scans of every hold (54.2% exact accuracy)",
    "One work on Kilter, using a two-branch CNN") + """</div><div><h2>Climb generation</h2>""" + bullets(
    "Much less work",
    "MoonBoard: LSTMs and a VAE",
    "Kilter: open-source transformers, a VAE and diffusion models",
    "No quantitative evaluation or comparison across methods") + "</div></div>"
    + '<div class="figure">' + image("pointgrade_scanning.png",
                                     "PointGrade's authors scanning MoonBoard holds on a rotating disc",
                                     "height:150px; display:block; margin:4px auto 0")
    + caption("PointGrade's authors 3D-scanned every MoonBoard hold (figure from Stotz et al. 2026)") + "</div>",
    "Grading has had most of the attention, almost all on MoonBoard 2016. The best of it, PointGrade, scanned every hold in 3D, as in the picture. Generation has had much less: LSTMs and a VAE on "
    "the MoonBoard, and open-source transformers, a VAE and diffusion models on Kilter, none evaluated "
    "quantitatively or compared with each other. Nobody had one model doing both, across boards, or a "
    "number to compare generators with."))

SLIDES.append(content("Problem Formulation", two(
    '<div class="tight">'
    + "<h2>Tasks</h2>"
    + bullets("Generate: given a board, wall angle and grade, produce a climb",
              "Grade: given a climb and its wall angle, predict its V-grade")
    + "<h2>Metrics</h2>"
    + bullets("Generation: NLL of held-out climbs, from scratch and given the start holds (measured in nats)")
    + '<p class="formula">−log <i>p</i>(climb | grade, angle, board)</p>'
    + caption("Lower is better; 0.5 nats lower means a real climb is 1.65× as likely")
    + bullets("Grading: RMSE in V-grades (Kilter); exact and ±1 accuracy (MoonBoard 2016)")
    + "</div>",
    image("board_climb.png", "Drawing the Priest, V6 at 40 degrees, on the Kilter board", "height:360px")
    + caption("Drawing the Priest (V6, 40°): start green, hand cyan, finish magenta, foot orange") + BOARD_SOURCE,
    "1fr 360px"),
    "There are two tasks. Generation: given a board, a wall angle and a grade, produce a climb, which is a set "
    "of holds each with a role, like Drawing the Priest here. "
    "Grading goes the other way: given a climb and its angle, predict the grade. "
    "For generation the main metric is the likelihood of real held-out climbs: nats per climb, lower is better, from "
    "scratch and given the start holds. 0.5 nats less means a real climb is about 1.65 times as likely. For "
    "grading I report RMSE in V-grades on Kilter, and exact and within-one accuracy on MoonBoard 2016, to match "
    "prior work."))

SLIDES.append(content("Transformer", two(
    '<div class="small fill">' + table(
        ["Architecture", ""],
        [["Type", "Causal decoder"],
         ["Layers", "6"],
         ["Width", "192"],
         ["Attention heads", "6"],
         ["Parameters", "2.86M"]]) + "</div>"
    + caption("Each hold's embedding includes its position on the wall"),
    '<div class="small fill">' + table(
        ["Training rows", "Share"],
        [group("Given holds, redrawn every epoch"),
         ["None (from scratch)", "30%"],
         ["Start holds", "45%"],
         ["Random subset", "25%"],
         RULE,
         group("Grade, drawn independently"),
         ["Given", "50%"],
         ["Null (no grade)", "50%"]]) + "</div>",
    "1fr 1fr")
    + '<div style="margin-top:14px">' + bullets("Decoding rules mask invalid tokens, such as repeating a hold or a third start hold",
              "The same mask is applied in the training loss",
              "90/5/5 split") + "</div>",
    "Each hold-and-role pair is a token, and a climb is written in a fixed order: by role, then bottom to top, "
    "then left to right, so every climb has exactly one sequence and an exact likelihood. "
    "The model is a 6-layer transformer decoder with 2.86 million parameters. Each hold's embedding includes "
    "where it is on the wall. During training the given holds are redrawn every epoch, so one model learns to "
    "generate from nothing, from the start holds, or from any partial climb. A few decoding rules rule out things "
    "no real climb does, like using a hold twice, and the same rules are applied in the loss. Hiding the grade "
    "for half the rows lets the same model generate with or without a target grade."))

# figures/architecture.png is Figure 1 of the paper (paper/figures/architecture.tex), rendered at 330 dpi.
SLIDES.append(content("Architecture", image("architecture.png", "The network: input embedding, six decoder blocks "
                                            "and the output head", "width:100%")
    + caption("Pink: the body-sized convolution, added later in the project"),
    "Here is the whole network. On the left, each token's embedding is a learned vector for the hold, an MLP of "
    "its position, and a vector for its role; position, segment and the conditions (grade, angle and board) are "
    "added at every step. In the middle are six standard decoder blocks. On the right, the output layer reuses "
    "the embedding table to score every hold and role, and the decoding rules mask anything illegal before the "
    "softmax. The pink branch is the body-sized convolution, which I'll come back to."))

def nll_sum(low):
    """−Σ from `low` to n+1 of log p(s_t | s_<t, g, a), with the limits stacked on the sigma."""
    return (f'−<span class="sum"><small>n+1</small>∑<small>{low}</small></span> '
            'log <i>p</i>(<i>s<sub>t</sub></i> | <i>s</i><sub>&lt;<i>t</i></sub>, <i>g</i>, <i>a</i>)')


METRICS = f"""<div class="metrics">
<p class="formula">{nll_sum("<i>t</i>=1")}</p>
<p class="caption"><i>s<sub>t</sub></i>: the <i>t</i>-th hold; <i>s</i><sub><i>n</i>+1</sub>: end of climb<br>
<i>g</i>: grade, <i>a</i>: wall angle</p>
</div>"""

SLIDES.append(content("Comparing Climb Generators", two(
    '<div class="small">' + table(["Model", "Parameters", "Scratch ↓", "Starts ↓", "Mean ↓"],
          [group("Baselines", small=True),
           ["Random policy", "–", "84.66", "73.05", "78.86"],
           ["XGBoost", "–", "48.01", "40.73", "44.37"],
           ["LSTM", "4.05M", "44.96", "37.71", "41.34"],
           RULE,
           group("Prior work", small=True),
           ["GenClimb, retrained", "26.8M", "55.66", "–", "–"],
           ["Boardsesh climbgen, retrained", "0.47M", "46.93", "–", "–"],
           RULE,
           ["Transformer", "2.86M", best("44.58"), best("37.43"), best("41.00")]]) + "</div>"
    + caption("Test negative log-likelihood of held-out Kilter climbs, nats per climb, mean of three seeds"),
    METRICS, "auto 1fr")
    + '<div class="tight">' + bullets("Same split and scoring code for every model",
              "Random policy: picks uniformly among the holds the decoding rules allow",
              "GenClimb and Boardsesh climbgen cannot condition on the start holds",
              "Every transformer seed is better than every LSTM seed") + "</div>",
    "Because every model gives a likelihood, I could compare against other generators on the same split with the "
    "same scoring code. The random policy knows only the decoding rules, so it shows how much the models learn "
    "beyond them: the transformer is about 38 nats per climb better. GenClimb and Boardsesh's climbgen are open-source Kilter generators, both retrained on my split; neither can be given the start holds, so they have only a scratch score. The LSTM is close, but every transformer seed beats "
    "every LSTM seed."))

SLIDES.append(content("Adding Hold Labels", two(
    bullets("Labelled all 476 Kilter holds by hand",
            "Type: jug, edge, pinch, sloper or foot",
            "Grip direction on a 16-point compass",
            "Added as input features and retrained",
            "Validation: 40.91 → 40.91 nats per climb (0.00 ± 0.03), <b>no improvement</b>"),
    image("board_labels.png", "Every Kilter hold coloured by its labelled type", "height:400px") + BOARD_SOURCE,
    "1fr 400px"),
    "To give the model more information, I labelled every Kilter hold with a type and a grip direction and fed "
    "them in as features. It made no difference: the change is smaller than the noise between seeds."))

LIGHTBULB = """<svg class="bulb" viewBox="0 0 200 240" role="img" aria-label="A cartoon lightbulb">
<g stroke="#F2B705" stroke-width="7" stroke-linecap="round">
<line x1="100" y1="8" x2="100" y2="26"/><line x1="30" y1="38" x2="43" y2="51"/><line x1="170" y1="38" x2="157" y2="51"/>
<line x1="6" y1="100" x2="24" y2="100"/><line x1="194" y1="100" x2="176" y2="100"/>
</g>
<path d="M100 40 C62 40 40 68 40 100 C40 124 54 138 64 152 C70 160 72 168 72 176 L128 176 C128 168 130 160 136 152
C146 138 160 124 160 100 C160 68 138 40 100 40 Z" fill="#FFE066" stroke="#222" stroke-width="5"/>
<path d="M72 84 C74 66 86 56 100 54" fill="none" stroke="#FFF7CC" stroke-width="8" stroke-linecap="round"/>
<path d="M86 176 L86 140 C86 128 114 128 114 140 L114 176" fill="none" stroke="#222" stroke-width="4"/>
<rect x="72" y="176" width="56" height="14" rx="4" fill="#9A9A9A" stroke="#222" stroke-width="4"/>
<rect x="74" y="190" width="52" height="14" rx="4" fill="#B5B5B5" stroke="#222" stroke-width="4"/>
<rect x="78" y="204" width="44" height="14" rx="4" fill="#9A9A9A" stroke="#222" stroke-width="4"/>
<path d="M88 218 L112 218 L106 230 L94 230 Z" fill="#555" stroke="#222" stroke-width="4" stroke-linejoin="round"/>
</svg>"""

SLIDES.append(content("Why Didn't the Labels Help?",
    '<div class="idea">' + LIGHTBULB
    + "<p>Maybe the model already learned the hold types from the climbs.</p></div>",
    "The labels made no difference, which made me wonder: maybe the model had already worked out the hold types "
    "on its own, just from which holds setters use together. The next slide checks that."))

SLIDES.append(content("Predicting Hold Labels from Embeddings", two(
    '<div class="small">' + table(["Representation", "Type acc. ↑", "Grip err. ↓"],
          [["Position features", "21.6%", "40.8°"],
           ["Usage counts", "52.9%", "38.0°"],
           ["Untrained network", "22.4%", "40.5°"],
           RULE,
           ["LSTM", "71.2%", best("19.4°")],
           ["Transformer", "78.2%", "30.4°"],
           ["Transformer + convolution", best("81.6%"), "25.0°"]]) + "</div>"
    + caption("Learned hold embeddings, mean of three seeds. Type: balanced accuracy over jug, edge, sloper and pinch "
              "(chance 25%). Grip: mean absolute error.")
    + '<div class="tight compact">' + bullets("Type: logistic regression",
                                      "Grip: ridge regression on (cos, sin)",
                                      "5-fold cross-validation, repeated 5 times",
                                      "None of the models saw the labels") + "</div>",
    image("probe_confusion.png", "Confusion matrix of hold types predicted from the transformer with convolution's embeddings",
          "height:360px")
    + caption("Transformer + convolution: % of each labelled type, mean of three seeds")
    + '<p style="font-size:19px; margin:10px 0 0">Jugs, edges and slopers are often subjective and can change with wall angle</p>',
    "500px 1fr"),
    "The labels didn't help, so I checked whether the model already knew them. Logistic regression on each "
    "hold's learned embedding recovers the hold type at 71 to 82 percent, against 22 percent for position alone and 53 "
    "percent for usage counts, and ridge regression recovers the grip direction to within 19 to 30 degrees. "
    "Both are scored with 5-fold cross-validation over the holds, repeated five times, and the penalty "
    "is chosen inside each training fold. The model learned the hold types from the climbs. For the transformer with "
    "convolution, almost every pinch is recognised; most mistakes are jugs and edges confused with each other."))

SLIDES.append(content("Attention and Beta", two(
    bullets("Beta: the sequence of moves used to climb a problem",
            "Expected attention to connect holds used in consecutive moves",
            "Layer 1: mostly the previous token in the sorted order",
            "Layer 6: mostly <code>BOS</code> and <code>SEP</code>",
            "No visible move structure"),
    image("attention.png", "Head-averaged attention for Drawing the Priest in layers 1 and 6", "width:100%")
    + caption("Drawing the Priest, generated from scratch; mean over the six heads")
    + image("beta.png", "A beta for Drawing the Priest: which hand moves to which hold at each move",
            "width:100%; margin-top:4px")
    + caption("My beta for the same climb: each move takes one hand to the next hold"),
    "0.8fr 1.4fr"),
    "Climbers talk about beta, the order you actually use the holds. I hoped attention would show something like "
    "it. In the first layer each token mostly attends to the previous token in my sorted order; by the last layer "
    "most weight is on BOS and SEP. Nothing looks like a sequence of moves, which suggested giving the model a more "
    "direct sense of space. The strip below is how I climb it: each move takes one hand from its hold to "
    "the next, so I expected a hold's token to attend to the holds the hands were on just before it."))

SLIDES.append(content("Body-Sized Convolution", two(
    bullets("Convolution over an image of the partial climb",
            "Kernel: 23 × 23 cells of 4 in (2.34 m), about one body's reach",
            "Motivation: recognise common positions and moves",
            "Output added to each hold's logits; +3% parameters",
            "Test: 41.00 → 40.78 nats per climb (25% better), an improvement on all three seeds",
            "An 11 × 11 kernel obtained most of the gain"),
    image("board_kernel.png", "The 23 by 23 and 11 by 11 kernels drawn on the board", "height:400px")
    + caption("Faded: not generated yet. Dot: the next hold") + BOARD_SOURCE, "1fr 400px"),
    "At each step the climb so far is drawn as an image and convolved with a kernel about the reach of a 1.75 "
    "metre climber. The idea was that it could learn common positions and moves. It improved likelihood by 0.22 "
    "nats on every seed, so real climbs are about 25 percent more likely, with 3 percent more parameters. A half-size kernel got most of the gain, so it is the "
    "spatial context that helps rather than the exact size."))

SLIDES.append(content("Multi-Board Training", two(
    bullets("Kilter-only models overfit after epoch 13",
            "Added 355,481 Tension and MoonBoard climbs",
            "Each layout has its own hold tokens; the transformer, position network and convolution are shared",
            "Kilter test: 41.00 → 40.79 with all boards, 40.59 with the convolution as well"),
    image("curves.png", "Kilter validation loss by epoch for the four models", "width:100%")
    + caption("Mean of three seeds"), "1fr 1.1fr"),
    "The Kilter model runs out of data. Since it learns about holds from Kilter alone, I trained one model on all "
    "eight layouts. The shared parts mean a given offset between holds means the same thing on every wall. The "
    "all-boards models keep improving to epoch 15, and with both changes a held-out Kilter climb is about 1.5 "
    "times as likely."))

SLIDES.append(content("Grading on Kilter", two(
    bullets("Generator fine-tuned with a grade head")
    + table(["Grader", "RMSE ↓", "MAE ↓"],
            [["CNN (prior work)", "1.32", "0.97"], ["LightGBM", "1.29", "0.95"], ["BERT-style encoder", "1.26", "0.93"],
             RULE,
             ["Fine-tuned generator", best("1.24"), best("0.91")]])
    + caption("Test error in V-grades, mean of three seeds")
    + bullets("Rounded predictions: 37% exact, 83% within one grade"),
    image("confusion.png", "Confusion matrix of community grade against rounded predicted grade", "height:420px")
    + caption("16,897 test rows, one seed"), "1fr 450px"),
    "The same network can grade: I add a head that outputs a grade and fine-tune everything. It beats a BERT-style "
    "encoder, LightGBM and a CNN from prior Kilter work. Most errors are off by one grade, and the ends of the "
    "scale are pulled toward the middle, where labels are rare and noisy."))

SLIDES.append(content("Grading on MoonBoard 2016", two(
    bullets("PointGrade, the best prior work, scanned every MoonBoard hold in 3D",
            "We use only the holds' positions",
            "Pretrained on all boards, we match it in exact accuracy and beat it in ±1",
            "F1 is level (0.274 against 0.275)")
    + '<div class="figure">' + image("pointgrade_scanning.png",
                                     "PointGrade's authors scanning MoonBoard holds on a rotating disc",
                                     "width:88%; display:block; margin:0 auto")
    + caption("PointGrade's hold scanning (figure from Stotz et al. 2026)") + "</div>",
    '<div class="small">' + table(
        ["Model", "Exact ↑", "±1 ↑", "F1 ↑"],
        [group("Reported by PointGrade's authors"),
         ["GradeNet", "47.8%", "87.0%", "0.235"],
         ["PointNet++", "50.9%", "84.2%", "0.188"],
         ["PointGrade (3D hold scans)", "54.2%", "88.0%", best("0.275")],
         RULE,
         group("Ours, same split, mean of three seeds"),
         ["From scratch", "53.6%", "88.4%", "0.264"],
         ["Pretrained, MoonBoard 2016 held out", "52.5%", "89.7%", "0.254"],
         ["Pretrained, all boards", best("55.0%"), best("90.5%"), "0.274"]])
        + caption("Ten classes (V4–V13), 2,497 test problems, PointGrade's split")
        + caption("Pretrained on all boards vs PointGrade, two-sample z-test: exact p = 0.57, ±1 p = 0.004")
        + "</div>",
    "1fr 1.35fr"),
    "PointGrade is the best published MoonBoard grader and 3D-scanned every hold. On their exact split, the "
    "pretrained model reaches 55.0 percent exact and 90.5 within one grade. The exact difference is within noise, "
    "p 0.57, so we match it there; within one grade we are 2.5 points ahead, p 0.004. Trained from scratch the same network "
    "already gets 53.6, so pretraining adds little to the final numbers."))

SLIDES.append(content("Pretraining as a Starting Point", two(
    bullets("How useful is the generator as a foundation for a new task on another board?",
            "Test: fine-tune it to grade MoonBoard 2016",
            "Pretrained on all boards: best from-scratch error by epoch 29 instead of 81",
            "MoonBoard 2016 never seen: still there by epoch 58",
            "Both end lower than from scratch: 0.73 and 0.79 against 0.81"),
    image("grading_curves.png", "Validation MSE by fine-tuning epoch for the three starting points",
          "width:100%")
    + caption("MoonBoard 2016 validation MSE, mean of three seeds. Dotted: lowest from scratch (epoch 81)"),
    "1fr 1.15fr"),
    "The question here is how good this model is as a foundation for other tasks and boards. Grading MoonBoard "
    "2016 is both a new task and a different board. Fine-tuned from the all-boards model, it reaches the best "
    "error the from-scratch model ever gets, at epoch 29 instead of 81. Even pretrained without any MoonBoard 2016 "
    "climbs, so only the shared position network, convolution and transformer carry over, it gets there by epoch "
    "58. Both pretrained models also end with a lower validation error, though the test accuracy gains are "
    "modest."))

SLIDES.append(content("Ablations", table(
    ["Model", "Kilter", "Tension (mean)", "MoonBoard (mean)"],
    [["Full model (nats per climb)", "40.59", "34.48", "20.79"],
     RULE,
     ["No given holds in training", "+1.48", "+1.56", "+1.02"],
     ["Each board trained alone*", "+0.17", "+1.06", "+0.90"],
     ["No convolution", "+0.20", "+0.18", "+0.07"],
     ["No hold geometry", "+0.07", "+0.15", "+0.06"],
     ["No rule mask in the loss", "+0.07", "+0.12", "+0.01"],
     ["No null grades", "0.00", "+0.02", "−0.01"]])
    + caption("Below the rule: change in test nats per climb (positive is worse), mean of three seeds. *Most "
              "single-board runs were "
              "still improving when training stopped.")
    + bullets("Training on completions matters most",
              "The convolution helps least on the smaller MoonBoard walls (+0.07 against +0.20 on Kilter)"),
    "Removing one part at a time: training on completions matters most. Training each board alone is next, though "
    "those runs were undertrained, so that is probably overstated. The convolution and hold positions help a "
    "little everywhere, but the convolution helps least on the MoonBoards, whose walls are smaller and whose "
    "holds sit on the grid only approximately. Hiding half the grades costs nothing."))

SLIDES.append(content("User Study", two(
    bullets("3 participants, 5 generated climbs each, Kilter at 45°",
            "Each gave a grade and a quality score (0–5)",
            "6 of 15 grades matched",
            "On average, 1.1 grades harder than requested",
            "Mean quality 3.35",
            "Climbs with matching grades were rated higher (4.1 vs 2.8)"),
    image("user_study.png", "Grades and quality ratings for the 15 generated climbs", "height:400px; display:block; margin:0 auto"),
    "1fr 400px"),
    "Likelihood says the model predicts real climbs well, not that its own climbs are good. As a first check, three "
    "participants each tried five generated climbs. It's only three people, so this is descriptive, but the model "
    "tends to set climbs harder than requested."))

SLIDES.append(content("Conclusions", '<div class="tight">'
    + bullets("Trained one transformer on climbs from eight board layouts",
              "Used it to generate, complete and grade climbs",
              "Compared generators by how likely they find held-out climbs; mine scored best",
              "Fine-tuned it to grade MoonBoard climbs about as well as PointGrade")
    + "<h2>Limitations</h2>"
    + bullets("Likelihood shows the model predicts real climbs, not that its own climbs are good",
              "The user study had only three participants and 15 climbs",
              "Generated climbs tend to be harder than the requested grade",
              "Grading is the only other task I tested")
    + "</div>",
    "To sum up: I trained one transformer on climbs from eight layouts and used it to generate, complete and "
    "grade climbs. It gave held-out climbs the highest likelihood of the generators I compared, and after "
    "fine-tuning it graded MoonBoard climbs about as well as PointGrade. The main limitation is that likelihood "
    "does not tell you whether a generated climb is good, and the user study was too small to answer that. "
    "Grading is also the only other task I tried."))

SLIDES.append(f"""<section class="slide closing">
<div class="left"><h1>THANK<br>YOU ALL</h1><div class="line"></div>
<p><b>Contact Information</b></p><p>John Aydin – jaaydin@email.sc.edu</p>
<p><b>Code</b></p><p>github.com/John-A-Aydin/kilter-proj</p></div>
<div class="right"><h1>LEARN<br>MORE HERE!</h1>
<div class="qr">{image("qr_github.png", "QR code for github.com/John-A-Aydin/kilter-proj")}<p>GitHub</p></div></div>
<aside class="notes">Thanks! The code and a demo site are on GitHub. Happy to take questions.</aside>
</section>""")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;700&family=Poppins:wght@400;600&display=swap');
:root { --garnet: #73000A; --ink: #000; --muted: #555; }
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: #222; font-family: Nunito, Arial, sans-serif; color: var(--ink); }
.deck { position: absolute; left: 50%; top: 50%; width: 1280px; height: 720px; transform-origin: center; }
.slide { position: absolute; inset: 0; background: #fff; display: none; overflow: hidden; }
.slide.active { display: block; }
.slide::after { content: attr(data-number); position: absolute; right: 24px; bottom: 16px; font-size: 16px;
  font-weight: 700; }
aside.notes { display: none; }
.content .sidebar { position: absolute; left: 0; top: 0; width: 101px; height: 100%; background: var(--garnet); }
.content h1 { position: absolute; left: 133px; top: 63px; width: 1090px; height: 120px; margin: 0;
  display: flex; align-items: center; font-family: Poppins, Arial, sans-serif; font-weight: 400; font-size: 46px; }
.content .body { position: absolute; left: 133px; top: 190px; width: 1090px; bottom: 50px; font-size: 25px; }
h2 { font-size: 26px; margin: 0 0 12px; font-weight: 700; }
ul { margin: 0 0 14px; padding-left: 30px; list-style: none; }
li { position: relative; line-height: 1.3; margin-bottom: 12px; }
li::before { content: "●"; position: absolute; left: -30px; font-size: 18px; top: 4px; }
code { font-family: "Courier New", monospace; font-size: 0.9em; }
.two { display: grid; gap: 36px; align-items: start; }
.figure { text-align: center; }
.figure img { max-width: 100%; display: block; margin: 0 auto; }
.figure ul { text-align: left; }
.tight h2 { margin-top: 0; }
.tight h2 + ul { margin-top: 2px; }
.tight ul + h2 { margin-top: 14px; }
.formula { font-size: 20px; margin: 4px 0 0 30px; }
.metrics { text-align: left; }
.metrics h2 { margin: 0; }
.metrics .formula { font-size: 24px; margin: 0 0 8px; }
.figure .metrics .caption { text-align: left; line-height: 1.35; margin: 0; }
.sum { display: inline-flex; flex-direction: column; align-items: center; vertical-align: middle; line-height: 1; font-size: 1.5em; }
.sum small { font-size: 0.45em; }
.tight .formula + .caption { margin: 2px 0 12px 30px; text-align: left; }
.tight li { margin-bottom: 6px; }
.compact li { margin-bottom: 2px; }
.tight ul { margin-bottom: 0; }
.caption { font-size: 15px; color: var(--muted); margin: 6px 0 10px; }
.figure .caption { text-align: center; }
table { border-collapse: collapse; font-size: 22px; margin: 4px 0 6px; }
th, td { padding: 6px 18px 6px 0; }
thead th { border-top: 2px solid #000; border-bottom: 1px solid #000; font-weight: 700; }
tbody tr:last-child td { border-bottom: 2px solid #000; }
tr.ruled td { border-top: 1px solid #000; }
table.layouts { width: 100%; table-layout: fixed; font-size: 18px; }
table.layouts th, table.layouts td { padding: 5px 2px; text-align: center; }
table.layouts thead th { font-size: 16px; white-space: nowrap; }
table.layouts th:first-child, table.layouts td:first-child { text-align: left; width: 160px; }
table.layouts thead tr:first-child th { border-bottom: none; padding-bottom: 0; }
table.layouts th.family { border-top: 2px solid #000; }
table.layouts th.family span { display: block; border-bottom: 1px solid #000; margin: 0 8px; padding-bottom: 2px; }
table.layouts thead tr:first-child th:first-child { border-top: 2px solid #000; }
table.layouts thead tr:last-child th { border-top: none; border-bottom: 1px solid #000; font-weight: 600; }
table.layouts tr.pictures td { padding: 6px 6px 4px; vertical-align: bottom; }
table.layouts .layout img { display: block; }
td.group { font-style: italic; padding-top: 8px; text-align: left; }
td.group.small { font-size: 0.72em; color: var(--muted); padding-top: 6px; padding-bottom: 0; }
.small table { font-size: 19px; }
.fill table { width: 100%; }
.vscale { margin-top: 4px; }
.vscale .chips { display: grid; grid-template-columns: repeat(18, 1fr); gap: 3px; }
.vscale .chips span { font-size: 15px; font-weight: 700; text-align: center; padding: 3px 0; border-radius: 4px; }
.vscale .marks { position: relative; height: 22px; font-size: 15px; color: var(--muted); font-style: italic; }
.vscale .marks span { position: absolute; top: 4px; white-space: nowrap; }
.idea { display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100%; gap: 28px; }
.idea .bulb { height: 300px; }
.idea p { font-size: 30px; margin: 0; text-align: center; }
.paragraphs p { margin: 0 0 18px; line-height: 1.35; }
.title-slide h1 { position: absolute; left: 100px; top: 64px; margin: 0; font-family: Poppins, Arial, sans-serif;
  font-weight: 400; font-size: 44px; line-height: 1.25; }
.title-slide .rule { position: absolute; left: 110px; top: 300px; width: 130px; height: 3px; background: var(--garnet); }
.title-slide .presenter { position: absolute; left: 112px; top: 310px; font-size: 20px; }
.title-slide .band { position: absolute; left: 0; right: 0; bottom: 0; height: 159px; background: var(--garnet); }
.title-slide > img { position: absolute; right: 0; bottom: 159px; width: 576px; height: 360px; object-fit: cover; }
.title-slide .band img { position: absolute; left: 100px; top: 52px; width: 317px; }
.title-slide .band p { position: absolute; right: 40px; top: 48px; margin: 0; color: #fff; font-size: 20px; }
.title-slide::after, .closing::after { display: none; }
.closing .left { position: absolute; left: 0; top: 0; width: 694px; height: 100%; padding: 30px 48px; font-size: 22px; }
.closing .left h1, .closing .right h1 { font-family: Poppins, Arial, sans-serif; font-weight: 400; font-size: 48px;
  margin: 0; line-height: 1.15; }
.closing .line { width: 580px; height: 3px; background: #000; margin: 24px 0 34px; }
.closing .left p { margin: 0 0 8px; padding-left: 10px; }
.closing .right { position: absolute; right: 0; top: 0; width: 586px; height: 100%; background: var(--garnet);
  color: #fff; padding: 30px 48px; }
.closing .qr { width: 300px; margin: 40px auto 0; background: #000; border-radius: 14px; padding: 18px 18px 6px; text-align: center; }
.closing .qr img { width: 100%; border-radius: 6px; display: block; }
.closing .qr p { margin: 8px 0; font-size: 26px; }
.notes-panel { position: fixed; left: 0; right: 0; bottom: 0; max-height: 35%; overflow: auto; background: #fffbe6;
  border-top: 2px solid #999; padding: 12px 20px; font-size: 17px; display: none; z-index: 10; }
body.show-notes .notes-panel { display: block; }
@media print {
  @page { size: 1280px 720px; margin: 0; }
  html, body { background: #fff; }
  .deck { position: static; transform: none !important; width: auto; height: auto; }
  .slide { display: block; position: relative; width: 1280px; height: 720px; page-break-after: always; }
  .notes-panel { display: none !important; }
}
"""

JS = """
const slides = [...document.querySelectorAll('.slide')];
const deck = document.querySelector('.deck');
const panel = document.querySelector('.notes-panel');
slides.forEach((s, i) => s.dataset.number = i + 1);
let current = Math.min(Math.max(parseInt(location.hash.slice(1)) - 1 || 0, 0), slides.length - 1);
function show(i) {
  current = Math.min(Math.max(i, 0), slides.length - 1);
  slides.forEach((s, j) => s.classList.toggle('active', j === current));
  history.replaceState(null, '', '#' + (current + 1));
  const notes = slides[current].querySelector('aside.notes');
  panel.textContent = notes ? notes.textContent : '';
}
function fit() {
  const scale = Math.min(innerWidth / 1280, innerHeight / 720);
  deck.style.transform = `translate(-50%, -50%) scale(${scale})`;
}
addEventListener('resize', fit);
addEventListener('keydown', e => {
  if (['ArrowRight', 'ArrowDown', 'PageDown', ' '].includes(e.key)) { e.preventDefault(); show(current + 1); }
  else if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(e.key)) { e.preventDefault(); show(current - 1); }
  else if (e.key === 'Home') show(0);
  else if (e.key === 'End') show(slides.length - 1);
  else if (e.key === 'n' || e.key === 'N') document.body.classList.toggle('show-notes');
  else if (e.key === 'f' || e.key === 'F') document.fullscreenElement ? document.exitFullscreen()
                                                                       : document.documentElement.requestFullscreen();
});
deck.addEventListener('click', e => show(current + (e.clientX > innerWidth / 2 ? 1 : -1)));
fit(); show(current);
"""


def main():
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>A Model for Generating and Grading Climbs on Standardized Climbing Boards</title>
<style>{CSS}</style>
</head>
<body>
<div class="deck">
{chr(10).join(SLIDES)}
</div>
<div class="notes-panel"></div>
<script>{JS}</script>
</body>
</html>
"""
    OUTPUT.write_text(page)
    print("wrote", OUTPUT, f"({len(SLIDES)} slides, {len(page) // 1024} KB)")


if __name__ == "__main__":
    main()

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
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}" style="{style}">'


def bullets(*items):
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


RULE = "rule"          # a row of a table: a thin rule between two groups of rows


def best(value):
    """A table cell marked as the best in its column."""
    return f"<b>{value}</b>"


def group(label):
    """A table row naming the group of rows below it, as in the paper's tables."""
    return ("group", label)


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
            body.append(f'<tr{cls}><td class="group" colspan="{len(header)}">{row[1]}</td></tr>')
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
<h1>Board-FM: A Foundation Model<br>for Standardized Climbing Boards</h1>
<div class="rule"></div>
<p class="presenter">Presented by John Aydin</p>
<div class="band">{image("usc_logo.png", "University of South Carolina")}<p>CSCE 883 Final Project</p></div>
<aside class="notes">My project is Board-FM: one model for standardized climbing boards that can generate climbs,
finish partial ones and grade them. I'll go through it in the order it happened, including what didn't work.</aside>
</section>""")

SLIDES.append(content("Background", two(
    bullets("A climbing board is a steep wall of LED-lit holds",
            "<b>Standardized</b>: every copy of a layout has the same holds in the same places",
            "A climb is a set of holds, each with a role: start, hand, finish or foot",
            "The app lights up the climb, so it can be repeated on any copy, anywhere",
            "Each climb is logged with its wall angle, ascents and community grade"),
    image("board_climb.png", "Drawing the Priest, V6 at 40 degrees, on the Kilter board", "height:380px")
    + caption("Drawing the Priest (V6, 40°): start green, hand cyan, finish magenta, foot orange") + BOARD_SOURCE,
    "1fr 400px"),
    "A climbing board is a steep wall covered in holds, with an LED at each hold. What makes it standardized is "
    "that every copy of a layout, like the Kilter Board Original, has exactly the same holds in exactly the same "
    "places. A climb is a set of those holds, each with a role, and the app lights them up, so a climb set in one "
    "gym can be climbed on any copy of the board in the world. Each climb is logged with its wall angle, how many "
    "people have climbed it and a community grade. This is Drawing the Priest, a V6 at 40 degrees."))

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


SLIDES.append(content("Datasets", datasets_table()
    + caption("A row is a climb at one wall angle with a consensus grade."),
    "There are three board families and eight layouts. Kilter is the main board of the project, with the most "
    "climbs on a single layout. Tension has three layouts and the MoonBoard four editions, which are smaller, have "
    "fewer holds per climb, no foot holds and only two wall angles. All climbs come from the public Boardsesh "
    "snapshots. Each example is a climb at one wall angle with a consensus grade."))

SLIDES.append(content("Related Work", """<div class="two" style="grid-template-columns:1fr 1fr"><div>
<h2>Grade prediction</h2>""" + bullets(
    "Mostly on the MoonBoard",
    "CNNs on the hold grid, LSTMs over move sequences, transformer encoders",
    "PointGrade adds 3D scans of every hold (54.2% exact accuracy)",
    "Kilter: a two-branch CNN") + """</div><div><h2>Climb generation</h2>""" + bullets(
    "Much less work",
    "LSTMs, VAEs, open-source Kilter transformers and diffusion models",
    "Evaluated mostly by inspection",
    "No held-out likelihood or shared comparison") + "</div></div>",
    "Grading has had most of the attention, almost all on the MoonBoard. Generation has had much less, and the "
    "generators are mostly judged by looking at samples. Nobody had one model doing both, across boards, or a "
    "number to compare generators with."))

SLIDES.append(content("Problem Formulation", two(
    bullets("A climb is a set of (hold, role) pairs",
            "Sorted by role, then bottom to top, then left to right",
            "Sequence: <code>BOS</code> given holds <code>SEP</code> remaining holds <code>EOS</code>",
            "Conditioned on grade, wall angle and board",
            "Metric: negative log-likelihood of held-out climbs, in nats per climb (lower is better)"),
    image("board_order.png", "The climb with each hold numbered by its position in the sequence", "height:400px")
    + caption("Numbers give each hold's position in the sequence") + BOARD_SOURCE, "1fr 400px"),
    "I treat a climb like a sentence. Each hold-and-role pair is a token, and the climb is sorted into a fixed "
    "order. The model predicts the next hold given the grade and angle. Every real climb then gets an exact "
    "likelihood, so generators can be compared on held-out climbs. 0.5 nats less means a real climb is about "
    "1.65 times as likely. Giving the model some holds before SEP lets it complete a climb."))

SLIDES.append(content("Transformer", bullets(
    "Causal transformer decoder: 6 layers, width 192, 2.86M parameters",
    "Each hold's embedding includes its position on the wall",
    "Given holds redrawn every epoch: none, the start holds, or a random subset",
    "Decoding rules mask what no training climb does, such as repeating a hold or adding a third start hold",
    "The same mask is applied in the training loss",
    "Grade replaced by a null value for half of the rows, so it can also generate without a grade"),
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

SLIDES.append(content("Comparison of Generators", table(
    ["Model", "Parameters", "Scratch", "Starts", "Mean"],
    [["Random policy", "–", "84.66", "73.05", "78.86"],
     ["GenClimb, retrained", "26.8M", "55.66", "–", "–"],
     ["XGBoost", "–", "48.01", "40.73", "44.37"],
     ["LSTM", "4.05M", "44.96", "37.71", "41.34"],
     RULE,
     ["Transformer", "2.86M", best("44.58"), best("37.43"), best("41.00")]])
    + caption("Test negative log-likelihood of held-out Kilter climbs, nats per climb, mean of three seeds")
    + bullets("Same split and scoring code for every model",
              "Random policy: picks uniformly among the holds the decoding rules allow",
              "GenClimb is a published Kilter generator; it cannot condition on given holds",
              "Every transformer seed is better than every LSTM seed"),
    "Because every model gives a likelihood, I could compare against other generators on the same split with the "
    "same scoring code. The random policy knows only the decoding rules, so it shows how much the models learn "
    "beyond them: the transformer is about 38 nats per climb better. GenClimb was retrained on my split. The LSTM is close, but every transformer seed beats "
    "every LSTM seed."))

SLIDES.append(content("Hold Labels", two(
    bullets("Labelled all 476 Kilter holds by hand",
            "Type: jug, edge, pinch, sloper or foot",
            "Grip direction on a 16-point compass",
            "Added as input features and retrained",
            "Test: 40.77 → 40.76 nats per climb (−0.01 ± 0.04), no improvement"),
    image("board_labels.png", "Every Kilter hold coloured by its labelled type", "height:400px") + BOARD_SOURCE,
    "1fr 400px"),
    "To give the model more information, I labelled every Kilter hold with a type and a grip direction and fed "
    "them in as features. It made no difference: the change is smaller than the noise between seeds."))

SLIDES.append(content("Linear Probes", two(
    table(["Representation", "Type acc.", "Grip err."],
          [["Position features", "21.6%", "40.8°"],
           ["Usage counts", "52.9%", "38.0°"],
           ["Untrained network", "22.4%", "40.5°"],
           RULE,
           ["LSTM", "71.2%", best("19.4°")],
           ["Transformer", "78.2%", "30.4°"],
           ["Transformer + convolution", best("81.6%"), "25.0°"]])
    + caption("Hold vectors, mean of three seeds. Chance accuracy is 25%."),
    bullets("Linear probe on each hold's learned vector",
            "Hold type: balanced accuracy over edge, jug, pinch and sloper",
            "Grip direction: mean angular error",
            "None of the models saw the labels"), "1.25fr 1fr"),
    "The labels didn't help, so I checked whether the model already knew them. A linear probe on each hold's "
    "learned vector recovers the hold type at 71 to 82 percent, against 22 percent for position alone and 53 "
    "percent for usage counts. The model learned the hold types from the climbs."))

SLIDES.append(content("Attention and Beta", two(
    bullets("Beta: the sequence of moves used to climb a problem",
            "Expected attention to connect holds used in consecutive moves",
            "Layer 1: mostly the previous token in the sorted order",
            "Layer 6: mostly <code>BOS</code> and <code>SEP</code>",
            "No visible move structure"),
    image("attention.png", "Head-averaged attention for Drawing the Priest in layers 1 and 6", "width:100%")
    + caption("Drawing the Priest, generated from scratch; mean over the six heads"), "0.8fr 1.4fr"),
    "Climbers talk about beta, the order you actually use the holds. I hoped attention would show something like "
    "it. In the first layer each token mostly attends to the previous token in my sorted order; by the last layer "
    "most weight is on BOS and SEP. Nothing looks like a sequence of moves, which suggested giving the model a more "
    "direct sense of space."))

SLIDES.append(content("Body-Sized Convolution", two(
    bullets("Convolution over an image of the partial climb",
            "Kernel: 23 × 23 cells of 4 in (2.34 m), about one body's reach",
            "Motivation: recognise common positions and moves",
            "Output added to each hold's logits; +3% parameters",
            "Test: 41.00 → 40.78 nats per climb, better on all three seeds",
            "An 11 × 11 kernel obtained most of the gain"),
    image("board_kernel.png", "The 23 by 23 and 11 by 11 kernels drawn on the board", "height:400px")
    + BOARD_SOURCE, "1fr 400px"),
    "At each step the climb so far is drawn as an image and convolved with a kernel about the reach of a 1.75 "
    "metre climber. The idea was that it could learn common positions and moves. It improved likelihood by 0.22 "
    "nats on every seed, with 3 percent more parameters. A half-size kernel got most of the gain, so it is the "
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
    + table(["Grader", "RMSE", "MAE"],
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
            "Pretrained on all boards, we beat it in exact and ±1 accuracy",
            "F1 is level (0.274 against 0.275)"),
    '<div class="small">' + table(
        ["Model", "Exact", "±1", "F1"],
        [group("Reported by PointGrade's authors"),
         ["GradeNet", "47.8%", "87.0%", "0.235"],
         ["PointNet++", "50.9%", "84.2%", "0.188"],
         ["PointGrade (3D hold scans)", "54.2%", "88.0%", best("0.275")],
         RULE,
         group("Ours, same split, mean of three seeds"),
         ["From scratch", "53.6%", "88.4%", "0.264"],
         ["Pretrained, MoonBoard 2016 held out", "52.5%", "89.7%", "0.254"],
         ["Pretrained, all boards", best("55.0%"), best("90.5%"), "0.274"]])
        + caption("Ten classes (V4–V13), 2,497 test problems, PointGrade's split") + "</div>",
    "1fr 1.35fr"),
    "PointGrade is the best published MoonBoard grader and 3D-scanned every hold. On their exact split, the "
    "pretrained model reaches 55.0 percent exact and 90.5 within one grade. Trained from scratch the same network "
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
              "Joint training helps the smaller boards most"),
    "Removing one part at a time: training on completions matters most. Training each board alone is next, though "
    "those runs were undertrained, so that is probably overstated. The convolution and hold positions help a "
    "little everywhere, and hiding half the grades costs nothing."))

SLIDES.append(content("User Study", two(
    bullets("3 participants, 5 generated climbs each, Kilter at 45°",
            "Each gave a grade and a quality score (0–5)",
            "6 of 15 graded as requested; on average 1.1 grades harder",
            "Mean quality 3.35",
            "Climbs graded as requested were rated higher (4.1 vs 2.8)"),
    image("user_study.png", "Grades and quality ratings for the 15 generated climbs", "height:400px; display:block; margin:0 auto"),
    "1fr 400px"),
    "Likelihood says the model predicts real climbs well, not that its own climbs are good. As a first check, three "
    "participants each tried five generated climbs. It's only three people, so this is descriptive, but the model "
    "tends to set climbs harder than requested."))

SLIDES.append(content("Conclusions / Takeaways", """<div class="paragraphs">
<p>One transformer generates, completes and grades climbs across eight board layouts.</p>
<p>Writing climbs as token sequences gives an exact likelihood, which makes generators comparable.</p>
<p>The model learns hold types without labels, so adding hand labels did not help.</p>
<p>A body-sized convolution and training on all boards each improved likelihood; a larger model and longer
training did not.</p>
<p>Next step: a larger, blind study with real climbers.</p></div>""",
    "To wrap up: one network does generation, completion and grading; the likelihood makes generators comparable; "
    "the model learns hold types on its own; spatial context and more data helped. The next step is a real study "
    "with climbers."))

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
.small table { font-size: 19px; }
.paragraphs p { margin: 0 0 18px; line-height: 1.35; }
.title-slide h1 { position: absolute; left: 100px; top: 150px; margin: 0; font-family: Poppins, Arial, sans-serif;
  font-weight: 400; font-size: 44px; line-height: 1.25; }
.title-slide .rule { position: absolute; left: 110px; top: 395px; width: 130px; height: 3px; background: var(--garnet); }
.title-slide .presenter { position: absolute; left: 112px; top: 405px; font-size: 20px; }
.title-slide .band { position: absolute; left: 0; right: 0; bottom: 0; height: 159px; background: var(--garnet); }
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
<title>Board-FM: A Foundation Model for Standardized Climbing Boards</title>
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

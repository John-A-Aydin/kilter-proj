"""Tension and MoonBoard climbs in the Kilter training format, for the multi-board model (docs/multi_board.md).

**Sources.** Every layout comes from Boardsesh's public nightly snapshots, the source download.py uses
for Kilter: one SQLite file of climbs and per-angle statistics, and one of computed grades, per board
and layout. Tension geometry is the Tension app's database (BoardLib, ``tensionboard2``), as Kilter's is
the Kilter app's. MoonBoard geometry is Moon's standard panel (Standard MoonBoard Panel Specifications,
metric): columns A to K 200 mm apart, 200 mm from the left edge; three 1220 mm panels of six rows each,
rows 200 mm apart, the first 100 mm above its panel's bottom edge (so rows 6-7 and 12-13 are 220 mm
apart). A MoonBoard placement is a grid cell, ``p = row * 11 + column + 1`` with row 0 at the bottom:
every finish hold of layout 2 is in row 17, the top.

**Rows**, as for Kilter: one per climb and angle with at least one ascent at that angle, listed, not a
draft and not hidden. The grade is the angle's ``display_difficulty``, else its benchmark difficulty,
else its average difficulty, else Boardsesh's computed grade, converted with the Aurora difficulty
table (all three boards use the same numbers: 16 = 6a/V3, 19 = 6b+/V4); a row with none is kept with no
grade. Roles become Kilter's codes (hand 0, foot 1, start 2, finish 3); MoonBoard has no foot role.
Climbs drawn as several frames, and the few outside the decoding rules every Kilter climb satisfies
(1-2 starts, 1-2 finishes, at most 40 holds), are left out and counted in summary.json.
Coordinates are inches, the Aurora boards' own unit, measured from each board's lower left.

Outputs in data/training/multiboard/: climbs.jsonl.gz (Kilter's row format plus ``board`` and
``layout_id``) and holds.csv (each board's holds and positions). The pinned inputs are in
data/multiboard-lock.json.

    uv run --frozen python data/multiboard.py download      # fetch the newest snapshots and pin them
    uv run --frozen python data/multiboard.py download --lock data/multiboard-lock.json   # the pinned ones
    uv run --frozen python data/multiboard.py prepare
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import sys

import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from prepare import decode_frames  # noqa: E402

RAW = ROOT / "raw" / "multiboard"
OUTPUT = ROOT / "training" / "multiboard"
LOCK = ROOT / "multiboard-lock.json"
MANIFEST_URL = "https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json"
TENSION_APP = ROOT / "raw" / "tension.sqlite3"
KILTER_APP = ROOT / "raw" / "kilter.sqlite3"
BOARDS = (
    ("tension", 9, "Tension Board 1"),
    ("tension", 10, "Tension Board 2 Mirror"),
    ("tension", 11, "Tension Board 2 Spray"),
    ("moonboard", 2, "MoonBoard 2016"),
    ("moonboard", 3, "MoonBoard 2024"),
    ("moonboard", 4, "MoonBoard Masters 2017"),
    ("moonboard", 5, "MoonBoard Masters 2019"),
)
HAND, FOOT, START, FINISH = range(4)
ROLE_NAMES = {"middle": HAND, "hand": HAND, "foot": FOOT, "start": START, "finish": FINISH}
MOONBOARD_ROLES = {42: START, 43: HAND, 44: FINISH}
MM_PER_INCH = 25.4


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch(url, destination, gzipped):
    """Download one snapshot file, gunzipping it when the manifest says it is gzip."""
    response = requests.get(url, timeout=(30, 600))
    response.raise_for_status()
    # The files are served with Content-Encoding: gzip, which requests usually undoes already.
    data = gzip.decompress(response.content) if gzipped and response.content[:2] == b"\x1f\x8b" else response.content
    destination.write_bytes(data)
    with sqlite3.connect(f"{destination.resolve().as_uri()}?mode=ro", uri=True) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"SQLite integrity check failed: {destination}")
    return {"url": url, "bytes": len(response.content), "sha256": sha256(destination)}


def download(lock_path=None):
    RAW.mkdir(parents=True, exist_ok=True)
    if lock_path:
        lock = json.loads(Path(lock_path).read_text())
        for entry in lock["snapshots"]:
            for kind in ("climbs", "grades"):
                path = RAW / entry[kind]["file"]
                if not path.exists() or sha256(path) != entry[kind]["sha256"]:
                    fetch(entry[kind]["url"], path, entry[kind]["gzip"])
                if sha256(path) != entry[kind]["sha256"]:
                    raise ValueError(f"{path} does not match the lock")
        print(f"All {len(lock['snapshots'])} pinned snapshots present and checked.")
        return
    manifest = requests.get(MANIFEST_URL, timeout=60).json()
    entries = {(e["boardType"], e["layoutId"]): e for e in manifest["entries"]}
    snapshots = []
    for board, layout, name in BOARDS:
        entry = entries[(board, layout)]
        record = {"board": board, "layout_id": layout, "name": name, "built_at": entry["builtAt"],
                  "schema_version": entry["schemaVersion"],
                  "tables": {k: v.get("rowCount") for k, v in entry["tables"].items()}}
        for kind, source in (("climbs", entry), ("grades", entry["grades"])):
            file = f"{board}_{layout}.{kind}.sqlite3"
            gzipped = source["contentEncoding"] == "gzip"
            record[kind] = {"file": file, "gzip": gzipped, **fetch(source["url"], RAW / file, gzipped)}
        snapshots.append(record)
        print(json.dumps({"board": board, "layout": layout, "built_at": entry["builtAt"]}), flush=True)
    LOCK.write_text(json.dumps({
        "manifest": MANIFEST_URL, "generated_at": manifest["generatedAt"], "snapshots": snapshots,
        "tension_app": {"file": "data/raw/tension.sqlite3", "sha256": sha256(TENSION_APP),
                        "source": "boardlib.db.aurora.download_database('tension')"},
    }, indent=2) + "\n")
    print(f"Pinned {len(snapshots)} snapshots in {LOCK.relative_to(ROOT.parent)}")


# ---------------------------------------------------------------- geometry

def tension_geometry(layout):
    """Placement -> hold record, and role id -> role code, from the Tension app's database."""
    with sqlite3.connect(f"{TENSION_APP.resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        product = db.execute("SELECT product_id FROM layouts WHERE id = ?", (layout,)).fetchone()["product_id"]
        roles = {r["id"]: ROLE_NAMES[r["name"]] for r in
                 db.execute("SELECT id, name FROM placement_roles WHERE product_id = ?", (product,))}
        rows = db.execute("""SELECT p.id, p.set_id, h.name, h.x, h.y FROM placements p JOIN holes h ON h.id = p.hole_id
                             WHERE p.layout_id = ? ORDER BY p.id""", (layout,)).fetchall()
    left, bottom = min(r["x"] for r in rows), min(r["y"] for r in rows)
    holds = {r["id"]: {"x_in": float(r["x"] - left), "y_in": float(r["y"] - bottom), "set_id": r["set_id"],
                       "hole_name": r["name"]} for r in rows}
    return holds, roles


def moonboard_position(placement):
    """(x, y) in inches of a MoonBoard grid cell, from the lower left of the lowest hold row's panel."""
    row, column = divmod(placement - 1, 11)
    if not 0 <= row < 18:
        raise ValueError(f"MoonBoard placement {placement} is off the 11 x 18 grid")
    panel, within = divmod(row, 6)
    x_mm = 200 + 200 * column
    y_mm = 1220 * panel + 100 + 200 * within
    return x_mm / MM_PER_INCH, y_mm / MM_PER_INCH


def moonboard_geometry(placements):
    holds = {}
    for p in sorted(placements):
        x, y = moonboard_position(p)
        row, column = divmod(p - 1, 11)
        holds[p] = {"x_in": x, "y_in": y, "set_id": None, "hole_name": f"{'ABCDEFGHIJK'[column]}{row + 1}"}
    return holds, dict(MOONBOARD_ROLES)


# ---------------------------------------------------------------- rows

def grade_table():
    """Aurora difficulty number -> V grade label, from the Kilter app's table (the Tension app's is the same)."""
    with sqlite3.connect(f"{KILTER_APP.resolve().as_uri()}?mode=ro", uri=True) as db:
        table = dict(db.execute("SELECT difficulty, boulder_name FROM difficulty_grades"))
    with sqlite3.connect(f"{TENSION_APP.resolve().as_uri()}?mode=ro", uri=True) as db:
        if dict(db.execute("SELECT difficulty, boulder_name FROM difficulty_grades")) != table:
            raise ValueError("The Kilter and Tension difficulty tables differ")
    return {difficulty: name.split("/")[-1] for difficulty, name in table.items()}


QUERY = """
SELECT c.uuid, c.name, c.setter_username, c.frames, s.angle, s.ascensionist_count,
       s.display_difficulty, s.benchmark_difficulty, s.difficulty_average, g.local_grade
FROM board_climbs c
JOIN board_climb_stats s ON s.board_type = c.board_type AND s.climb_uuid = c.uuid
LEFT JOIN grades.board_climb_grades g ON g.board_type = c.board_type AND g.climb_uuid = c.uuid AND g.angle = s.angle
WHERE c.board_type = :board AND c.layout_id = :layout AND c.is_listed = 1
  AND COALESCE(c.is_draft, 0) = 0 AND COALESCE(c.is_hidden, 0) = 0
  AND s.ascensionist_count > 0 AND s.angle IS NOT NULL
ORDER BY c.uuid, s.angle
"""


def layout_rows(board, layout, grades):
    climbs, grade_file = RAW / f"{board}_{layout}.climbs.sqlite3", RAW / f"{board}_{layout}.grades.sqlite3"
    with sqlite3.connect(f"{climbs.resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("ATTACH DATABASE ? AS grades", (f"{grade_file.resolve().as_uri()}?mode=ro",))
        rows = db.execute(QUERY, {"board": board, "layout": layout}).fetchall()
    if board == "moonboard":
        used = {int(p) for r in rows for p in re.findall(r"p(\d+)r", r["frames"] or "")}
        holds, roles = moonboard_geometry(used)
    else:
        holds, roles = tension_geometry(layout)
    out, skipped = [], Counter()
    for r in rows:
        try:
            frames = decode_frames(r["frames"])
        except ValueError:
            skipped["malformed frames"] += 1
            continue
        if len(frames) != 1:
            skipped["several frames"] += 1
            continue
        frame = frames[0]
        if any(p not in holds for p in frame):
            skipped["unknown placement"] += 1
            continue
        if any(role not in roles for role in frame.values()):
            skipped["unknown role"] += 1
            continue
        counts = Counter(roles[role] for role in frame.values())
        if not (1 <= counts[START] <= 2 and 1 <= counts[FINISH] <= 2 and len(frame) <= 40):
            # The decoding rules every Kilter training climb satisfies (kilter.sampling.allowed_tokens).
            skipped["outside the decoding rules"] += 1
            continue
        difficulty = next((d for d in (r["display_difficulty"], r["benchmark_difficulty"], r["difficulty_average"],
                                       r["local_grade"]) if d is not None), None)
        grade = grades.get(int(round(difficulty))) if difficulty is not None else None
        status = "reported" if r["display_difficulty"] is not None or r["benchmark_difficulty"] is not None \
            or r["difficulty_average"] is not None else ("computed" if r["local_grade"] is not None else "unavailable")
        out.append({"climb_angle_id": f"{r['uuid']}:{r['angle']}", "climb_uuid": r["uuid"], "board": board,
                    "layout_id": layout, "angle": int(r["angle"]), "grade_hueco": grade,
                    "grade_status": status if grade else "unavailable", "ascensionist_count": int(r["ascensionist_count"]),
                    "name": r["name"], "setter_username": r["setter_username"],
                    "frames": [[{"hold_use_type": roles[role], "hold_token": p} for p, role in sorted(frame.items())]]})
    return out, holds, skipped


def prepare():
    grades = grade_table()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report, hold_rows = {}, []
    with gzip.GzipFile(OUTPUT / "climbs.jsonl.gz", "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8") as out:
        for board, layout, name in BOARDS:
            rows, holds, skipped = layout_rows(board, layout, grades)
            for row in rows:
                out.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
            used = {h["hold_token"] for row in rows for h in row["frames"][0]}
            hold_rows += [{"board": board, "layout_id": layout, "hold_token": p, **holds[p]} for p in sorted(holds)]
            roles = Counter(h["hold_use_type"] for row in rows for h in row["frames"][0])
            report[f"{board}_{layout}"] = {
                "name": name, "rows": len(rows), "climbs": len({r["climb_uuid"] for r in rows}),
                "angles": dict(sorted(Counter(r["angle"] for r in rows).items())),
                "holds": len(holds), "holds_used": len(used),
                "roles": {k: roles[v] for k, v in (("hand", HAND), ("foot", FOOT), ("start", START), ("finish", FINISH))},
                "grades": dict(sorted(Counter(r["grade_hueco"] for r in rows if r["grade_hueco"]).items(),
                                      key=lambda kv: int(kv[0][1:]))),
                "ungraded": sum(r["grade_hueco"] is None for r in rows), "skipped": dict(skipped),
            }
            print(json.dumps({f"{board}_{layout}": {k: report[f"{board}_{layout}"][k] for k in ("rows", "climbs", "holds_used", "skipped")}}), flush=True)
    with (OUTPUT / "holds.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["board", "layout_id", "hold_token", "x_in", "y_in", "set_id", "hole_name"])
        writer.writeheader()
        writer.writerows(hold_rows)
    (OUTPUT / "summary.json").write_text(json.dumps({"lock_sha256": sha256(LOCK), "layouts": report}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("download", "prepare"))
    parser.add_argument("--lock", help="With download: fetch exactly the snapshots pinned in this lock file")
    args = parser.parse_args()
    download(args.lock) if args.step == "download" else prepare()


if __name__ == "__main__":
    main()

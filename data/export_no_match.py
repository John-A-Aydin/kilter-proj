"""Write each training climb's no-match flag: 1 when the setter marked it "no matching", 0 when matching is allowed.

The flag is the climb's ``characteristics`` in the pinned Boardsesh snapshot that built
data/training/ (``["no_match"]``, Kilter's one characteristic). The script refuses a snapshot whose
SHA-256 differs from data/raw/sources.json, or a training climb the snapshot does not have. The
Kilter app's own ``is_nomatch`` agrees on 99.4% of the climbs both have; the snapshot is newer, and
is what the training rows came from.

Output: data/training/climb_no_match.csv.gz, one row per training climb (climb_uuid, no_match),
sorted by UUID; byte-identical when regenerated.

    uv run --frozen python data/export_no_match.py
"""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "raw" / "kilter_original.snapshot.sqlite3"
SOURCES = ROOT / "raw" / "sources.json"
CLIMBS = ROOT / "training" / "climbs.jsonl.gz"
OUTPUT = ROOT / "training" / "climb_no_match.csv.gz"


def main():
    with SNAPSHOT.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != json.loads(SOURCES.read_text())["snapshot_sha256"]:
        raise ValueError(f"{SNAPSHOT} is not the snapshot pinned in {SOURCES}")
    with sqlite3.connect(f"{SNAPSHOT.resolve().as_uri()}?mode=ro", uri=True) as db:
        characteristics = dict(db.execute("SELECT uuid, characteristics FROM board_climbs WHERE board_type = 'kilter'"))
    with gzip.open(CLIMBS, "rt") as source:
        uuids = sorted({json.loads(line)["climb_uuid"] for line in source})
    missing = [u for u in uuids if u not in characteristics]
    if missing:
        raise ValueError(f"{len(missing)} training climbs are not in the snapshot, such as {missing[0]}")
    flags = {u: int("no_match" in json.loads(characteristics[u] or "[]")) for u in uuids}
    with gzip.GzipFile(OUTPUT, "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["climb_uuid", "no_match"])
        writer.writerows((u, flags[u]) for u in uuids)
    print(json.dumps({"climbs": len(uuids), "no_match": sum(flags.values())}))


if __name__ == "__main__":
    main()

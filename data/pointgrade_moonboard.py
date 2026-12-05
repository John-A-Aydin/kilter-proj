"""PointGrade's MoonBoard 2016 problems and split, in this repository's hold and role codes.

PointGrade (Stotz et al., arXiv 2609.17770) grades MoonBoard 2016 problems into ten classes, V4 to V13, on
20,157 training, 2,442 evaluation and 2,497 test problems from Duh and Chang's MoonBoardRNN project
(https://github.com/jrchang612/MoonBoardRNN, Apache-2.0, CS230 2020). Those three counts are exactly the
sizes of MoonBoardRNN's GradeNet split files, ``preprocessing/{training,dev,test}_seq_n_12_rmrp0``, so this
script uses that split, problem for problem.

It downloads, from the pinned commit below, the split files (problem ids and class labels) and the scraped
problems (``raw_data/moonGen_scrape_2016_final``: holds and grades), checks their SHA-256, and writes
data/training/pointgrade/problems.jsonl.gz: one row per problem with its MoonBoard id, split, class, the
setter's Font grade, the V grade (V4 + class) and its holds as (placement, role). Setters' names and profiles
in the scrape are not kept.

The files are Python pickles. They are read with an unpickler that refuses everything except plain Python
values and numpy arrays, so a changed file cannot run code.

Codes: a MoonBoard placement is ``row * 11 + column + 1`` with row 0 at the bottom, as in
data/multiboard.py; the scrape's ``start`` / ``mid`` / ``end`` holds become this repository's start (2),
hand (0) and finish (3). Class labels: 0 = 6B+ (and nine 6B problems) = V4, 1 = 6C/6C+ = V5, 2 = 7A = V6,
3 = 7A+ = V7, 4 = 7B/7B+ = V8, 5 = 7C = V9, 6 = 7C+ = V10, 7 = 8A = V11, 8 = 8A+ = V12, 9 = 8B = V13.

    .venv/bin/python data/pointgrade_moonboard.py
"""
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "training" / "pointgrade"
COMMIT = "f25af6dd163c247e8bc150e612ac232618502031"
SOURCE = f"https://raw.githubusercontent.com/jrchang612/MoonBoardRNN/{COMMIT}"
FILES = {   # path in the repository -> SHA-256 at COMMIT
    "raw_data/moonGen_scrape_2016_final": "19c5322b6d0d446ac63d1291268ff4eb800687dec0df4c3bc63404e3080318ec",
    "preprocessing/training_seq_n_12_rmrp0": "e6757e1bdfa1ea24e4917cc6792adb2a4ff3b8b0a27c47637d1d209a3721f8c6",
    "preprocessing/dev_seq_n_12_rmrp0": "b3462c2e088634581cf7ad4137f38b09bc623d6cb6eb9d9145348bf847ca7e74",
    "preprocessing/test_seq_n_12_rmrp0": "cd88e6d2ccc85e26d37441431d2b2dfba3b1e1262dace02262fc67ca3326db0c",
}
SPLITS = {"train": "preprocessing/training_seq_n_12_rmrp0", "validation": "preprocessing/dev_seq_n_12_rmrp0",
          "test": "preprocessing/test_seq_n_12_rmrp0"}
ROLES = {"start": 2, "mid": 0, "end": 3}
SIZES = {"train": 20157, "validation": 2442, "test": 2497}


class SafeUnpickler(pickle.Unpickler):
    """Plain Python values and numpy arrays only."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Refusing {module}.{name}")
        return getattr(np.core.multiarray, name) if module == "numpy.core.multiarray" else getattr(np, name)


def fetch(path, directory):
    target = directory / Path(path).name
    with urllib.request.urlopen(f"{SOURCE}/{path}") as response:
        target.write_bytes(response.read())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != FILES[path]:
        raise ValueError(f"{path}: SHA-256 {digest}, expected {FILES[path]}")
    with target.open("rb") as file:
        return SafeUnpickler(file).load()


def main():
    with tempfile.TemporaryDirectory() as directory:
        loaded = {path: fetch(path, Path(directory)) for path in FILES}
    scrape = loaded["raw_data/moonGen_scrape_2016_final"]
    rows = []
    for split, path in SPLITS.items():
        table = loaded[path]
        if len(table["keys"]) != SIZES[split]:
            raise ValueError(f"{split}: {len(table['keys'])} problems, expected {SIZES[split]}")
        for key, label in zip(table["keys"], table["Y"]):
            problem = scrape[str(key)]
            holds = sorted((int(y) * 11 + int(x) + 1, ROLES[part]) for part in ROLES for x, y in problem[part])
            rows.append({"problem_id": int(key), "split": split, "grade_class": int(label),
                         "v_grade": int(label) + 4, "font_grade": problem["grade"], "user_font_grade": problem["user_grade"],
                         "is_benchmark": bool(problem["is_benchmark"]), "repeats": int(problem["repeats"]),
                         "holds": holds})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # mtime 0, so the same problems always give the same file.
    with (OUTPUT / "problems.jsonl.gz").open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as file:
        for row in rows:
            file.write((json.dumps(row) + "\n").encode())
    summary = {"source": "https://github.com/jrchang612/MoonBoardRNN", "commit": COMMIT, "license": "Apache-2.0",
               "files_sha256": FILES, "problems": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
               "classes": {s: {f"V{g}": sum(r["split"] == s and r["v_grade"] == g for r in rows) for g in range(4, 14)}
                           for s in SPLITS},
               "problems_sha256": hashlib.sha256((OUTPUT / "problems.jsonl.gz").read_bytes()).hexdigest()}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["problems"]))


if __name__ == "__main__":
    main()

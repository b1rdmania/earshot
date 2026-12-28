"""Benchmark one backend per process so peak RSS includes only that backend."""

import csv
import hashlib
import itertools
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from earshot.specialists import audio, embed, instrument, mos, words

base = Path("local/validation03")
root = Path("local/models")
name = sys.argv[1]
out = base / "report"
source = out / "inputs.csv"
if not source.exists():
    source = out / "scores.csv"
with source.open() as f:
    rows = list(csv.DictReader(f))


def clips(task):
    selected = [r for r in rows if r["task"] == task]
    if len(selected) != (480 if task == "naturalness" else 60):
        raise ValueError("Run validation/prepare.py with the required datasets")
    for i, row in enumerate(selected, 1):
        if i % 40 == 0:
            print(name, i, flush=True)
        p = base / (row["clip"] + ".wav")
        if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(p)
        yield row, audio(p)


start = time.perf_counter()
if name in ("dns", "utmos"):
    pairs = {}
    for row, y in clips("naturalness"):
        pairs.setdefault(row["clip"].split("-", 2)[2], []).append(
            (float(row["human_mean"]), mos(root, name, y))
        )
    assert len(pairs) == 120 and all(len(v) == 4 for v in pairs.values())
    diff = [
        (a - c, b - d)
        for v in pairs.values()
        for (a, b), (c, d) in itertools.combinations(v, 2)
        if abs(a - c) > 1e-8
    ]
    result = dict(correct=sum(x * y > 0 for x, y in diff), total=len(diff))
    (out / (name + "-pairs.json")).write_text(json.dumps(pairs))
elif name == "speaker":
    vectors = [(r["clip"].split("-")[-1], embed(root, y)) for r, y in clips("digits")]
    scores = [
        (a == b, float(x @ y)) for (a, x), (b, y) in itertools.combinations(vectors, 2)
    ]
    same = np.array([s for ok, s in scores if ok])
    other = np.array([s for ok, s in scores if not ok])
    result = dict(
        same=len(same),
        different=len(other),
        auc=float(((same[:, None] > other) + 0.5 * (same[:, None] == other)).mean()),
    )
elif name == "yamnet":
    labels = [
        (r["label"], instrument(root, y)["family"]) for r, y in clips("instruments")
    ]
    result = dict(
        correct=sum(a == b for a, b in labels),
        answered=sum(b != "unclear" for a, b in labels),
        total=len(labels),
    )
elif name == "whisper":
    from earshot.agent import align

    texts = {
        r["file_name"]: r["text"] for r in csv.DictReader((base / "ratings.csv").open())
    }
    checks = [
        align(texts[r["clip"][4:].replace("-", "/", 1) + ".wav"], words(root, y, "en"))
        for r, y in clips("naturalness")
        if r["clip"].startswith("ljs-gt-")
    ]
    result = dict(
        errors=sum(len(c["edits"]) for c in checks),
        words=sum(c["reference_words"] for c in checks),
        exact=sum(not c["edits"] for c in checks),
        total=len(checks),
    )
else:
    raise ValueError(name)
result.update(
    seconds=round(time.perf_counter() - start, 2),
    peak_mib=round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024)
    ),
)
print(name, result, flush=True)
(out / (name + ".json")).write_text(json.dumps(result))

"""Evaluate an exploratory UTMOS abstention rule on a sentence split."""

import csv
import itertools
import json
import random
from pathlib import Path

root = Path("local/validation03/report")
pairs = json.loads((root / "utmos-pairs.json").read_text())
order = {}
with (root / "inputs.csv").open() as f:
    for row in csv.DictReader(f):
        if row["task"] == "naturalness":
            _, condition, key = row["clip"].split("-", 2)
            order.setdefault(key, []).append(condition)
keys = sorted(pairs)
random.Random(713).shuffle(keys)
for label, group in [("development", keys[:60]), ("reserved", keys[60:])]:
    diffs = []
    for key in group:
        subset = [v for v, c in zip(pairs[key], order[key], strict=True) if c != "gt"]
        diffs.extend(
            (a - c, b - d)
            for (a, b), (c, d) in itertools.combinations(subset, 2)
            if abs(a - c) > 1e-8
        )
    for minimum in [0, 0.3]:
        decisions = [h * m > 0 for h, m in diffs if abs(m) > minimum]
        print(label, minimum, sum(decisions), len(decisions), len(diffs))

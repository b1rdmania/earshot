"""Collect aggregate scores only. Resample complete utterances, never isolated pairs."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np

root = Path("local/validation03/report")
board = {}
for name in ("utmos", "dns", "whisper", "speaker", "yamnet"):
    data = json.loads((root / f"{name}.json").read_text())
    if name in ("utmos", "dns"):
        pairs = json.loads((root / f"{name}-pairs.json").read_text())
        order = {}
        source = root / "inputs.csv"
        with (source if source.exists() else root / "scores.csv").open() as f:
            for row in csv.DictReader(f):
                if row["task"] == "naturalness":
                    _, condition, key = row["clip"].split("-", 2)
                    order.setdefault(key, []).append(condition)
        synthetic = []
        for key, values in pairs.items():
            subset = [v for v, c in zip(values, order[key], strict=True) if c != "gt"]
            synthetic.extend(
                (h - i) * (m - j) > 0
                for (h, m), (i, j) in itertools.combinations(subset, 2)
                if abs(h - i) > 1e-8
            )
        data.update(synthetic_correct=sum(synthetic), synthetic_total=len(synthetic))
        groups = []
        for group in pairs.values():
            votes = [
                (h - i) * (m - j) > 0
                for (h, m), (i, j) in itertools.combinations(group, 2)
                if abs(h - i) > 1e-8
            ]
            groups.append([sum(votes), len(votes)])
        if len(groups) != 120 or list(np.sum(groups, axis=0)) != [data["correct"], 692]:
            raise ValueError("Unexpected pair counts")
        samples = np.random.default_rng(2026).integers(0, 120, (2000, 120))
        wins, counts = np.array(groups)[samples].sum(axis=1).T
        data["agreement_ci95"] = (
            np.quantile(wins / counts, [0.025, 0.975]).round(4).tolist()
        )
        data["agreement"] = round(data["correct"] / data["total"], 4)
    if name == "whisper":
        data["wer"] = round(data["errors"] / data["words"], 4)
    board[name] = data
print(json.dumps(board, indent=2, allow_nan=False))

"""Measure frozen predictions against listener labels. No model imports."""

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def predictions(folder, name):
    rows = json.loads((folder / (name + ".json")).read_text())["takes"]
    values = {Path(r["path"]).stem: r["naturalness"] for r in rows}
    if len(values) != len(rows) or not all(map(math.isfinite, values.values())):
        raise ValueError("Invalid scores")
    return values


def votes(rows, models):
    results = defaultdict(list)
    for row in rows:
        a, b = row["sha256_a"], row["sha256_b"]
        if any(a not in m or b not in m for m in models):
            continue
        picks = [1 if m[a] > m[b] else -1 if m[a] < m[b] else 0 for m in models]
        for name in ("tiny", "full"):
            picks.append({"A": 1, "B": -1}.get(row[name + "_four_order_pick"], 0))
        picks.append(-1)
        for side, key in [(1, "votes_a"), (-1, "votes_b")]:
            results[row["sentence_id"]].extend(
                [[int(p == side) for p in picks]] * row[key]
            )
    return results


def taiwan(folder, name="earshot1"):
    import numpy as np

    models = [predictions(folder, key) for key in (name, "utmos")]
    if len(models[0]) != 98 or models[0].keys() != models[1].keys():
        raise ValueError("Expected the same 98 in-range recordings")
    rows = json.loads((folder / "pairs.json").read_text())
    groups = votes(rows, models)
    totals = np.array([np.sum(g, axis=0) for g in groups.values() if g])
    counts = np.array([len(g) for g in groups.values() if g])
    idx = np.random.default_rng(30).integers(len(counts), size=(5000, len(counts)))
    rates = totals[idx].sum(1) / counts[idx].sum(1)[:, None]
    print("Decisive votes, sentences", counts.sum(), len(counts))
    print(f"{name}, UTMOS, Jev Tiny, Jev full, always B", totals.sum(0))
    print(f"{name} 95% interval", np.percentile(rates[:, 0], [2.5, 97.5]))
    print(
        "Delta vs UTMOS 95% interval",
        np.percentile(rates[:, 0] - rates[:, 1], [2.5, 97.5]),
    )


def spanish(folder, name):
    model = predictions(folder, name)
    groups = defaultdict(list)
    rows = json.loads((folder / "labels.json").read_text())
    if len(model) != 408 or len(rows) != 408:
        raise ValueError("Expected 408 scores and labels")
    for digest, speaker, rating in rows:
        groups[speaker].append((rating, model[digest]))
    overall, within, per_voice = correlations(groups)
    for speaker, value in sorted(per_voice.items()):
        print(speaker, len(groups[speaker]), round(value, 3))
    print(name, "within speakers", within)
    print(name, "overall", overall)


def correlations(groups):
    """Pool residuals after removing each speaker's mean from both series."""
    human, predicted, x, y = [], [], [], []
    per_voice = {}
    for speaker, values in groups.items():
        a, b = zip(*values)
        human.extend(a)
        predicted.extend(b)
        per_voice[speaker] = statistics.correlation(a, b)
        ma, mb = statistics.mean(a), statistics.mean(b)
        x.extend(t - ma for t in a)
        y.extend(t - mb for t in b)
    return (
        statistics.correlation(human, predicted),
        statistics.correlation(x, y),
        per_voice,
    )


if __name__ == "__main__":
    if sys.argv[1] == "tw":
        taiwan(Path(sys.argv[2]), *sys.argv[3:])
    elif sys.argv[1] == "es":
        spanish(Path(sys.argv[2]), sys.argv[3])

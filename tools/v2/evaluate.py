"""Held-out pairwise judgments. Bootstrap the source utterance, never individual pairs."""

import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
from data import balanced, test_rows

from earshot.earshot2 import load_weights, predict


def report(rows, scores):
    totals = defaultdict(lambda: np.zeros(1 + len(scores), dtype=int))
    langs = defaultdict(lambda: np.zeros(2, dtype=int))
    strong = []
    from earshot.earshot2 import MIN_GAP

    calls = []
    called_ties = 0
    for r in rows:
        a, b = r["ids"]
        clear = abs(scores[0][a] - scores[0][b]) >= MIN_GAP
        if not r["score"]:
            called_ties += int(clear)
            continue
        hit = [(s[a] - s[b]) * r["score"] > 0 for s in scores]
        if clear:
            calls.append(hit[0])
        totals[r["group"]] += [1, *hit]
        langs[r["lang"]] += [1, hit[0]]
        if abs(r["score"]) >= 1:
            strong.append(hit)
    print("gap rule correct, calls, called ties", sum(calls), len(calls), called_ties)
    t = np.stack(list(totals.values()))
    print("pairs, correct", t.sum(0), "strong", len(strong), np.sum(strong, axis=0))
    print(
        "tie pairs",
        len(rows) - t.sum(0)[0],
        "always A",
        sum(r["score"] > 0 for r in rows),
    )
    for key, (n, hits) in sorted(langs.items()):
        print(key, hits, n, round(hits / n, 3))
    draws = (
        np.random.default_rng(211).multinomial(
            len(t), np.full(len(t), 1 / len(t)), size=5000
        )
        @ t
    )
    rates = draws[:, 1:] / draws[:, :1]
    print(
        "95% interval: first method, deltas vs others",
        np.percentile(
            np.column_stack([rates[:, 0], rates[:, :1] - rates[:, 1:]]),
            [2.5, 97.5],
            axis=0,
        ),
    )


def evaluate(root):
    rows = test_rows(root)
    hashes = sorted({h for r in rows for h in r["ids"]})
    x = np.stack([np.load(root / "features" / (h + ".npy")) for h in hashes])
    scores = dict(
        zip(hashes, predict(load_weights(root / "earshot2.npz"), x), strict=True)
    )
    report(rows, [scores])
    selected = balanced(rows)
    subset = [r for r in rows if r["group"] in selected]
    report(subset, [scores, *baselines(root, subset)])


def baselines(root, subset):
    for name in ("earshot1", "utmos"):
        takes = json.loads((root / "baseline" / (name + ".json")).read_text())["takes"]
        baseline = {Path(t["path"]).stem: t["naturalness"] for t in takes}
        if set(baseline) != {h for r in subset for h in r["ids"]}:
            raise ValueError("Incomplete baseline")
        yield baseline


def tts(root):
    train = json.loads((root / "train.json").read_text())
    test = json.loads((root / "test.json").read_text())
    prior = defaultdict(list)
    for g in train:
        for r in g:
            prior[r["system"]].append(r["score"])
    means = {k: mean(v) for k, v in prior.items()}
    rows = []
    baseline = {}
    for g in test:
        for r in g:
            baseline[r["ids"][0]] = means[r["system"]]
        for a, b in combinations(g, 2):
            rows.append(
                {
                    "ids": [a["ids"][0], b["ids"][0]],
                    "score": a["score"] - b["score"],
                    "lang": "eng",
                    "group": a["group"],
                    "same": a["model"] == b["model"],
                }
            )
    ids = sorted(baseline)
    x = np.stack([np.load(root / "features" / (i + ".npy")) for i in ids])
    scores = dict(
        zip(ids, predict(load_weights(root / "earshot2.npz"), x), strict=True)
    )
    report(rows, [scores, baseline])
    print("Same base model")
    report([r for r in rows if r["same"]], [scores, baseline])
    print(
        "Exploratory: same base model, historical system averages less than 0.1 apart"
    )
    close = [
        r
        for r in rows
        if r["same"] and abs(baseline[r["ids"][0]] - baseline[r["ids"][1]]) < 0.1
    ]
    report(close, [scores, baseline])
    print("Top-of-ten human rating: random, model, system mean, oracle")
    print(
        np.mean(
            [
                [
                    mean(r["score"] for r in g),
                    *[
                        max(g, key=lambda r: m[r["ids"][0]])["score"]
                        for m in (scores, baseline)
                    ],
                    max(r["score"] for r in g),
                ]
                for g in test
            ],
            axis=0,
        )
    )
    subset = rows[: 20 * 45]
    print("Matched subset: model, Earshot-1, UTMOS")
    report(subset, [scores, *baselines(root, subset)])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "somos":
        tts(Path(sys.argv[1]))
    else:
        evaluate(Path(sys.argv[1]))

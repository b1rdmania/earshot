"""Measure agreement and uncertainty using one cluster per source sentence."""

import collections
import csv
import itertools
import json
from pathlib import Path

import numpy as np

root = Path("local/validation03")


def load(name):
    rows = json.loads((root / (name + ".json")).read_text())
    predictions = {
        s["key"]: s["scores"]
        for s in map(json.loads, (root / (name + ".jsonl")).read_text().splitlines())
    }
    assert len(rows) == len(predictions)
    return [(r, predictions[r["key"]]) for r in rows]


def ranks(x):
    a = x.ravel()
    _, idx, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1) / 2)[idx]


def rho(h, j):
    return np.corrcoef(ranks(h), ranks(j))[0, 1]


def interval(seq):
    return np.quantile(seq, [0.025, 0.975]).round(3).tolist()


def speech():
    ratings = collections.defaultdict(list)
    for r in csv.DictReader((root / "ratings.csv").open()):
        if r["state"] == "Approved":
            ratings[r["score_dimension"], r["file_name"]].append(int(r["score"]))
    rows = load("speech")
    items = sorted(set(r["file"].split("/")[1] for r, _ in rows))
    conditions = ["gt", "wg", "impl", "expl"]
    assert len(items) == 120
    for dim in ["naturalness", "intelligibility"]:
        human = np.array(
            [[np.mean(ratings[dim, c + "/" + i]) for c in conditions] for i in items]
        )
        pred = {r["file"]: s[dim]["expected_rating"] for r, s in rows}
        model = np.array([[pred[c + "/" + i] for c in conditions] for i in items])
        assert np.isfinite(human).all() and np.isfinite(model).all()
        print(dim)
        for key, h, j in [
            ("overall", human, model),
            ("synthetic", human[:, 1:], model[:, 1:]),
        ] + [(c, human[:, i], model[:, i]) for i, c in enumerate(conditions)]:
            print(
                key,
                "N,human,jev,h_sd,j_sd,rho,pearson,mae,constant_mae",
                h.size,
                *np.round(
                    [
                        h.mean(),
                        j.mean(),
                        h.std(),
                        j.std(),
                        rho(h, j),
                        np.corrcoef(h.ravel(), j.ravel())[0, 1],
                        np.abs(h - j).mean(),
                        np.abs(h - np.median(h)).mean(),
                    ],
                    3,
                ),
            )
        bootstrap = np.random.default_rng(2026).integers(
            0, len(items), (2000, len(items))
        )
        print("rho 95%", interval([rho(human[ix], model[ix]) for ix in bootstrap]))
        for start in (0, 1):
            a, b = zip(*itertools.combinations(range(start, 4), 2))
            diff = human[:, a] - human[:, b]
            m = model[:, a] - model[:, b]
            for cutoff in [0, 0.5]:
                mask = (np.abs(diff) > 1e-8) & (np.abs(diff) >= cutoff - 1e-8)
                win = (diff * m > 0) & mask
                print(
                    "paired",
                    start,
                    cutoff,
                    win.sum(),
                    mask.sum(),
                    round(win.sum() / mask.sum(), 3),
                    interval(
                        win[bootstrap].sum(axis=(1, 2))
                        / mask[bootstrap].sum(axis=(1, 2))
                    ),
                )
        correct = np.argmax(model, axis=1) == 0
        print(
            "original top",
            correct.sum(),
            "human original strictly top",
            np.sum(human[:, 0] > human[:, 1:].max(axis=1)),
        )
        print(
            "impl vs expl human prefers impl",
            np.sum(human[:, 2] > human[:, 3]),
            "model",
            np.sum(model[:, 2] > model[:, 3]),
        )


def discrete(name):
    rows = load(name)
    for suite in rows[0][1]:
        results = []
        for r, s in rows:
            if suite == "classify":
                label = "speech" if r["label"] == "no music" else "music"
            else:
                label = r["label"]
            j = s[suite]
            results.append(
                (label, j["pick"], j["stable"], j["probabilities"][label], r["source"])
            )
        for key in ["all"] + sorted(set(x[0] for x in results)):
            group = [x for x in results if key == "all" or x[0] == key]
            print(
                name,
                suite,
                key,
                len(group),
                "correct",
                sum(x[0] == x[1] for x in group),
                "stable",
                sum(x[2] for x in group),
                "stable correct",
                sum(x[2] and x[0] == x[1] for x in group),
                "mean p",
                round(np.mean([x[3] for x in group]), 3),
                "picks",
                dict(collections.Counter(x[1] for x in group)),
            )
        if name != "pilot":
            for source in sorted(set(x[4] for x in results)):
                group = [x for x in results if x[4] == source]
                print(source, sum(x[0] == x[1] for x in group), len(group))


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        speech() if name == "speech" else discrete(name)

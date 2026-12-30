"""Compare the proxy with v2 on the same groups, never claim seed accuracy."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from earshot.earshot2 import load_weights, predict
from tools.v2.data import check_split
from tools.v3.train import matched, priors


def evaluate(root, candidate):
    train, test = [
        json.loads((root / (part + ".json")).read_text()) for part in ("train", "test")
    ]
    check_split(train, test)
    baseline = priors(train)
    ids = [r["ids"][0] for group in test for r in group]
    x = np.stack([np.load(root / "features" / (i + ".npy")) for i in ids])
    scores = []
    for weights in (
        load_weights(candidate, tasks=("somos-residual",)),
        load_weights(root / "earshot2.npz"),
    ):
        scores.append(dict(zip(ids, predict(weights, x), strict=True)))
    totals = np.zeros((2, len(test), 3), dtype=int)
    idx = {g[0]["group"]: i for i, g in enumerate(test)}
    for g in matched(test, baseline):
        for a, b in combinations(g, 2):
            gap = a["score"] - b["score"]
            for j, delta in enumerate(
                [gap, gap + baseline[a["system"]] - baseline[b["system"]]]
            ):
                if abs(delta) < 1e-8:
                    continue
                hit = [
                    int(delta * (s[a["ids"][0]] - s[b["ids"][0]]) > 0) for s in scores
                ]
                totals[j, idx[a["group"]]] += [1, *hit]
    for label, t in zip(
        ["relative to settings average", "raw listener means"], totals, strict=True
    ):
        draws = (
            np.random.default_rng(31).multinomial(
                len(t), np.full(len(t), 1 / len(t)), size=5000
            )
            @ t
        )
        print(
            label,
            "total, v3, v2",
            t.sum(0),
            "delta CI",
            np.percentile((draws[:, 1] - draws[:, 2]) / draws[:, 0], [2.5, 97.5]),
        )


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))

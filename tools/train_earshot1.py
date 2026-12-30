"""Fit a ridge readout and compare out-of-fold pairs on LJS-MOS-120."""

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


def fit(x, y):
    center = x.mean(0)
    scale = x.std(0).clip(min=1e-5)
    z = (x - center) / scale
    kernel = z @ z.T / z.shape[1]
    dual = np.linalg.solve(kernel + 0.2 * np.eye(len(z)), y - y.mean())
    weight = (z.T @ dual) / z.shape[1] / scale
    return weight, y.mean() - center @ weight


def compare(human, scores, synthetic):
    pairs = list(combinations([0, 2, 3] if synthetic else range(4), 2))
    i, j = np.array(pairs).T
    diff = human[:, i] - human[:, j]
    valid = abs(diff) > 1e-8
    correct = ((scores[:, i] - scores[:, j]) * diff[:, :, None] > 0) & valid[:, :, None]
    count = correct.sum(1)
    print(
        "synthetic" if synthetic else "all",
        "Earshot-1, UTMOS, training system mean",
        count.sum(0),
        "/",
        valid.sum(),
    )
    ids = np.random.default_rng(30).integers(len(human), size=(5000, len(human)))
    rates = count[ids].sum(1) / valid.sum(1)[ids].sum(1)[:, None]
    print(
        "paired delta 95% vs UTMOS, system mean",
        np.percentile(rates[:, :1] - rates[:, 1:], [2.5, 97.5], axis=0),
    )


def unseen_pairs(x, y, fold):
    """Withhold both compared synthesizers and the evaluation sentences."""
    systems = np.arange(len(y)) % 4
    totals = []
    for i, j in combinations([0, 2, 3], 2):
        keep = (systems != i) & (systems != j)
        prediction = np.zeros(len(y))
        for k in range(5):
            test = fold == k
            train = keep & ~test
            w, b = fit(x[train], y[train])
            prediction[test] = x[test] @ w + b
        truth = y[i::4] - y[j::4]
        diff = prediction[i::4] - prediction[j::4]
        valid = abs(truth) > 1e-8
        totals.append([int(((truth * diff > 0) & valid).sum()), int(valid.sum())])
    print("Two unseen generators per pair", totals, np.sum(totals, axis=0))


def train(report, out):
    with (report / "inputs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == "naturalness"]
    labels = json.loads((report / "utmos-pairs.json").read_text())
    if len(rows) != 480 or len(labels) != 120:
        raise ValueError("Expected complete LJS-MOS-120")
    groups = {}
    for r in rows:
        _, system, sentence = r["clip"].split("-", 2)
        groups.setdefault(sentence, []).append((system, r))
    x = []
    y = []
    baseline = []
    for sentence in sorted(groups):
        group = groups[sentence]
        if [s for s, _ in group] != ["expl", "gt", "impl", "wg"]:
            raise ValueError("Unexpected render order")
        for (_, r), (human, utmos) in zip(group, labels[sentence], strict=True):
            if float(r["human_mean"]) != human:
                raise ValueError("Mismatched benchmark")
            x.append(
                np.load(out / "features" / (r["sha256"] + ".npy"), allow_pickle=False)
            )
            y.append(human)
            baseline.append(utmos)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if x.shape != (480, 2048) or not np.isfinite(x).all():
        raise ValueError("Bad encoder features")
    scores = np.zeros((len(y), 3))
    scores[:, 1] = baseline
    fold = np.repeat(np.arange(120) % 5, 4)
    for k in range(5):
        test = fold == k
        w, b = fit(x[~test], y[~test])
        scores[test, 0] = x[test] @ w + b
        scores[test, 2] = np.tile(y[~test].reshape(-1, 4).mean(0), 24)
    for synthetic in (True, False):
        compare(y.reshape(-1, 4), scores.reshape(-1, 4, 3), synthetic)
    for i, system in [(0, "expl"), (2, "impl"), (3, "wg")]:
        values = np.column_stack([y[i::4], scores[i::4, :2]])
        print(
            system,
            "within-generator Pearson r (Earshot-1, UTMOS)",
            np.corrcoef(values.T)[0, 1:],
        )
    unseen_pairs(x, y, fold)
    np.savez(out / "evaluation.npz", scores=scores, labels=y, fold=fold)
    w, b = fit(x, y)
    np.savez(out / "earshot1.npz", weight=w, bias=b, format="earshot1-ljs-v1")


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:]))

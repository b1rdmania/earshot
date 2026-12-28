"""Equal-weight averages over permutations, aligned by label."""

from itertools import permutations
from math import log
from statistics import fmean


def orders(pair):
    a, b = pair
    original = [(a, b, "unclear"), (b, a, "unclear")]
    return [
        list(o)
        for o in original + [o for o in permutations(original[0]) if o not in original]
    ]


def winner(scores):
    best = max(scores.values())
    leaders = [w for w, p in scores.items() if p == best]
    return leaders[0] if len(leaders) == 1 else None


def summarize(labels, runs):
    """Align by label before averaging. One order gives no stability evidence."""
    probs = {w: fmean(r["scores"][w] for r in runs) for w in labels}
    pick = winner(probs)
    entropy = -sum(p * log(p) for p in probs.values() if p > 0) / log(len(labels))
    if len(runs) == 1:
        return probs, pick, entropy, None, None
    ranges = {}
    for w in labels:
        values = [r["scores"][w] for r in runs]
        ranges[w] = max(values) - min(values)
    stable = pick is not None and all(winner(r["scores"]) == pick for r in runs)
    return probs, pick, entropy, ranges, stable


def metrics(row):
    runs = row["jev"]
    labels = row["pair"] + ["unclear"]
    if [r["labels"] for r in runs] != orders(row["pair"]):
        raise ValueError("Need all six orders")
    probs, pick, entropy, ranges, stable = summarize(labels, runs)
    target = row["target"]
    (other,) = [w for w in row["pair"] if w != target]
    return dict(
        target_p=probs[target],
        other=other,
        other_p=probs[other],
        unclear_p=probs["unclear"],
        margin=probs[target] - probs[other],
        entropy=entropy,
        pick=pick or "tie",
        swing=ranges[target],
        stable=stable,
    )

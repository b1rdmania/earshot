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


def metrics(row):
    runs = row["jev"]
    labels = row["pair"] + ["unclear"]
    if [r["labels"] for r in runs] != orders(row["pair"]):
        raise ValueError("Need all six orders")
    probs = {w: fmean(r["scores"][w] for r in runs) for w in labels}
    target = row["target"]
    (other,) = [w for w in row["pair"] if w != target]
    values = [r["scores"][target] for r in runs]
    leaders = [w for w in labels if probs[w] == max(probs.values())]
    return dict(
        target_p=probs[target],
        other=other,
        other_p=probs[other],
        unclear_p=probs["unclear"],
        margin=probs[target] - probs[other],
        entropy=-sum(p * log(p) for p in probs.values() if p > 0) / log(3),
        pick=leaders[0] if len(leaders) == 1 else "tie",
        swing=max(values) - min(values),
        stable=len({r["pick"] for r in runs}) == 1,
    )

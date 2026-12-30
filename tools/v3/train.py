"""Proxy only. SOMOS has setting variation but no identical-setting retries."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from tools.v2.data import check_split


def priors(groups):
    ratings = defaultdict(list)
    for group in groups:
        for row in group:
            ratings[row["system"]].append(row["score"])
    return {s: mean(v) for s, v in ratings.items()}


def matched(groups, baseline):
    for group in groups:
        by_model = defaultdict(list)
        for row in group:
            by_model[row["model"]].append(
                {**row, "score": row["score"] - baseline[row["system"]]}
            )
        for items in by_model.values():
            if len(items) > 1:
                yield items


if __name__ == "__main__":
    from tools.v2.train import fit

    root = Path(sys.argv[1])
    source, test = [
        json.loads((root / (part + ".json")).read_text()) for part in ("train", "test")
    ]
    check_split(source, test)
    fit(root, matched(source, priors(source)), "somos-residual", Path(sys.argv[2]))

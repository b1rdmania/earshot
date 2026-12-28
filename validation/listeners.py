"""Check sensitivity to repeated worker votes and quantify inter-panel agreement."""

import collections
import csv

import numpy as np
from measure import load, rho, root

rows = load("speech")
ratings = collections.defaultdict(list)
for r in csv.DictReader((root / "ratings.csv").open()):
    if r["state"] == "Approved":
        ratings[r["score_dimension"], r["file_name"], int(r["worker_id"])].append(
            int(r["score"])
        )


def halves(d):
    # One average per listener and clip. Divide workers, not individual votes.
    m = np.full((len(rows), 33), np.nan)
    for i, (r, s) in enumerate(rows):
        for j in range(33):
            v = ratings.get((d, r["file"], j))
            if v:
                m[i, j] = np.mean(v)
    y = np.array([s[d]["expected_rating"] for _, s in rows])
    rng = np.random.default_rng(2026)
    values = []
    for _ in range(500):
        ids = rng.permutation(33)
        a, b = m[:, ids[:16]], m[:, ids[16:]]
        valid = np.isfinite(a).any(axis=1) & np.isfinite(b).any(axis=1)
        values.append(rho(np.nanmean(a[valid], axis=1), np.nanmean(b[valid], axis=1)))
    print(
        d,
        "model vs unique listener",
        rho(np.nanmean(m, axis=1), y),
        "split panel median and central 90%",
        np.quantile(values, [0.5, 0.05, 0.95]),
    )


for d in ("naturalness", "intelligibility"):
    halves(d)

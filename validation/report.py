"""Make the local benchmark report. Never upload recordings or individual listener data."""

import collections
import csv
import hashlib
import itertools
import json
import statistics

from measure import interval, load, np, rho, root

out = root / "report"
out.mkdir(exist_ok=True)
ratings = collections.defaultdict(list)
for r in csv.DictReader((root / "ratings.csv").open()):
    if r["state"] == "Approved":
        ratings[r["score_dimension"], r["file_name"]].append(int(r["score"]))
summary = dict(
    earshot="0.3.0",
    commit="4fdb0d9",
    scope="Local validation, no automatic acceptance threshold derived",
    tests={},
)
trials = []
for name, n in [("speech", 480), ("digits", 60), ("notes", 60), ("pilot", 20)]:
    rows = load(name)
    assert len(rows) == n
    for record, scores in rows:
        path = root / (record["key"] + ".wav")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for suite, s in scores.items():
            assert s["signal"]["sha256"] == digest
            assert (
                len(s["runs"])
                == dict(
                    naturalness=1,
                    intelligibility=1,
                    digits=6,
                    instruments=6,
                    music=4,
                    classify=4,
                )[suite]
            )
            label = record.get("label")
            if suite == "classify":
                label = "speech" if label == "no music" else "music"
            votes = ratings[suite, record["file"]] if name == "speech" else []
            trials.append(
                dict(
                    dataset=name,
                    clip=record["key"],
                    task=suite,
                    label=label,
                    human_mean=statistics.fmean(votes) if votes else None,
                    n_votes=len(votes),
                    model_mean=s["expected_rating"],
                    pick=s["pick"],
                    correct=s["pick"] == label if label else None,
                    p_label=s["probabilities"].get(label),
                    stable=s["stable"],
                    swing=s["swing"],
                    orders=len(s["runs"]),
                    sha256=digest,
                )
            )
    for suite in rows[0][1]:
        data = [t for t in trials if t["task"] == suite]
        if name == "speech":
            sentences = sorted(set(t["clip"].split("-", 2)[-1] for t in data))
            indexed = {t["clip"]: t for t in data}

            def matrix(field):
                return np.array(
                    [
                        [
                            indexed[f"ljs-{c}-{i}"][field]
                            for c in ["gt", "wg", "impl", "expl"]
                        ]
                        for i in sentences
                    ]
                )

            h, j = matrix("human_mean"), matrix("model_mean")
            picks = np.random.default_rng(2026).integers(0, 120, (2000, 120))
            a, b = zip(*itertools.combinations(range(4), 2))
            dh = h[:, a] - h[:, b]
            mask = np.abs(dh) > 1e-8
            wins = (dh * (j[:, a] - j[:, b]) > 0) & mask
            summary["tests"][suite] = dict(
                n=len(data),
                votes=sum(r["n_votes"] for r in data),
                rho=round(float(rho(h, j)), 4),
                rho_ci95=interval([rho(h[ix], j[ix]) for ix in picks]),
                human_mean=h.mean(),
                model_mean=j.mean(),
                mae=np.abs(h - j).mean(),
                agreements=int(wins.sum()),
                non_ties=int(mask.sum()),
                agreement_ci95=interval(
                    wins[picks].sum(axis=(1, 2)) / mask[picks].sum(axis=(1, 2))
                ),
                model_original_top=int((j[:, 0] > j[:, 1:].max(axis=1)).sum()),
                human_original_top=int((h[:, 0] > h[:, 1:].max(axis=1)).sum()),
            )
        else:

            def counts(group):
                return dict(
                    n=len(group),
                    correct=sum(t["correct"] for t in group),
                    stable=sum(t["stable"] for t in group),
                    stable_correct=sum(t["stable"] and t["correct"] for t in group),
                    picks=dict(collections.Counter(t["pick"] for t in group)),
                )

            summary["tests"][suite] = dict(
                **counts(data),
                by_label={
                    k: counts([t for t in data if t["label"] == k])
                    for k in sorted(set(r["label"] for r in data))
                },
            )
summary["model_evaluations"] = sum(t["orders"] for t in trials)
assert summary["model_evaluations"] == 1840
(out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
with (out / "scores.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=trials[0])
    writer.writeheader()
    writer.writerows(trials)

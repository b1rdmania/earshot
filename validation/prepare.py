"""Build specialist inputs without Jev, a GPU or a prior evaluation."""

import collections
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

base = Path("local/validation03")
out = base / "report"
out.mkdir(exist_ok=True)
votes = collections.defaultdict(list)
if "speech" in sys.argv:
    with (base / "ratings.csv").open() as f:
        for r in csv.DictReader(f):
            if r["score_dimension"] == "naturalness" and r["state"] == "Approved":
                votes[r["file_name"]].append(int(r["score"]))
rows = []
for dataset in sys.argv[1:]:
    task, count = {
        "speech": ("naturalness", 480),
        "notes": ("instruments", 60),
        "digits": ("digits", 60),
    }[dataset]
    items = json.loads((base / (dataset + ".json")).read_text())
    if len(set(i["key"] for i in items)) != count:
        raise ValueError(dataset)
    for item in items:
        key = item["key"]
        rows.append(
            dict(
                task=task,
                clip=key,
                label=item.get("label"),
                human_mean=statistics.mean(votes[item["file"]])
                if dataset == "speech"
                else None,
                sha256=hashlib.sha256((base / (key + ".wav")).read_bytes()).hexdigest(),
            )
        )
with (out / "inputs.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

"""Publish the private probability report, with replay and per-order inspection."""

import csv
import json
from statistics import fmean
from pathlib import Path


def groups(rows):
    yield "All", rows
    for key in ("voice", "pair"):
        for name in dict.fromkeys(
            "/".join(r[key]) if key == "pair" else r[key] for r in rows
        ):
            yield name, [r for r in rows if name in (r["voice"], "/".join(r["pair"]))]


def publish(rows, directory):
    directory.mkdir(exist_ok=True)
    lines = [
        "# Jev-Tiny probabilities",
        "",
        "Each clip has equal weight. The three probabilities average all six answer orders. Gap is target minus rival in percentage points. Stable means the same top answer in every order.",
        "",
        "|Group|Target %|Rival %|Unclear %|Gap|Entropy (0–1)|Mean swing (pp)|Stable|Target wins|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    with (directory / "probabilities.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "voice", "target", *rows[0]["metrics"]])
        for row in rows:
            writer.writerow(
                [row["id"], row["voice"], row["target"], *row["metrics"].values()]
            )
    for name, group in groups(rows):
        m = [r["metrics"] for r in group]
        means = [
            fmean(x[k] for x in m)
            for k in ("target_p", "other_p", "unclear_p", "margin", "entropy", "swing")
        ]
        values = [
            f"{v * 100:.1f}" if i != 4 else f"{v:.3f}" for i, v in enumerate(means)
        ]
        values.extend(
            [
                f"{sum(x['stable'] for x in m)}/{len(m)}",
                f"{sum(r['target'] == r['metrics']['pick'] for r in group)}/{len(m)}",
            ]
        )
        lines.append("|" + name + "|" + "|".join(values) + "|")
    (directory / "results.md").write_text("\n".join(lines) + "\n")
    payload = json.dumps(rows).replace("<", r"\u003c")
    template = (Path(__file__).resolve().parent / "probabilities.html").read_text()
    (directory / "Probabilities.html").write_text(template.replace("/*DATA*/", payload))

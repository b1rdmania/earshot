"""Matched-file benchmarks, fail-on-regression rules and portable summaries."""

import csv
import html
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from .core import listen, inspect_audio


def files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Expected directory: {folder}")
    clips = {
        p.relative_to(folder).as_posix(): p
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() == ".wav" and not p.is_symlink()
    }
    if not clips:
        raise ValueError("No WAV files found")
    return clips


def evaluate(path, suite, **kwargs):
    if suite == "signal":
        return dict(signal=inspect_audio(path), suite=suite)
    return asdict(listen(path, suite=suite, **kwargs))


def benchmark(folder, suite, **kwargs):
    return dict(
        suite=suite,
        clips={k: evaluate(p, suite, **kwargs) for k, p in files(folder).items()},
    )


def intelligibility(folder, pairs):
    """Score a flat directory of word.wav files for matched regression checks."""
    from .bench import QUESTION

    clips = {}
    for entry in pairs:
        pair = entry.split("/")
        if len(pair) != 2 or any(
            not word.isascii()
            or not word.isalpha()
            or not word.islower()
            or word in ("unclear", "tie")
            or word + ".wav" in clips
            for word in pair
        ):
            raise ValueError("Use distinct lowercase word pairs")
        for word in pair:
            name = word + ".wav"
            row = evaluate(
                Path(folder) / name,
                "custom",
                question=QUESTION,
                choices=pair + ["unclear"],
            )
            row["target"] = word
            clips[name] = row
    return dict(suite="intelligibility", clips=clips)


def score(row, target):
    if "target" in row:
        return row["probabilities"][row["target"]]
    if target is not None:
        if target not in row.get("probabilities", {}):
            raise ValueError("Target must be one of the candidate labels")
        return row["probabilities"][target]
    if row.get("expected_rating") is not None:
        return row["expected_rating"]
    raise ValueError("Comparison needs --target or an ordered rating suite")


def compare(base, candidate, target=None, tolerance=0):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    if (
        base["suite"] != candidate["suite"]
        or base["clips"].keys() != candidate["clips"].keys()
        or not base["clips"]
    ):
        raise ValueError("Suite and relative WAV filenames must match exactly")
    changes = {}
    for name, a in base["clips"].items():
        b = candidate["clips"][name]
        if any(
            a.get(k) != b.get(k) for k in ("backend", "question", "reference_sha256")
        ) or (
            [r["labels"] for r in a.get("runs", [])]
            != [r["labels"] for r in b.get("runs", [])]
        ):
            raise ValueError("Scoring settings differ")
        x, y = score(a, target), score(b, target)
        changes[name] = dict(
            baseline=x, candidate=y, delta=y - x, regression=y - x < -tolerance - 1e-12
        )
    return dict(
        suite=base["suite"],
        target="Intended word" if base["suite"] == "intelligibility" else target,
        tolerance=tolerance,
        mean_delta=fmean(c["delta"] for c in changes.values()),
        regressions=sum(c["regression"] for c in changes.values()),
        changes=changes,
        baseline=base,
        candidate=candidate,
    )


def export(data, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if "changes" in data:
        rows = [dict(clip=k, **v) for k, v in data["changes"].items()]
    else:
        rows = [
            dict(
                clip=k,
                **r["signal"],
                **{
                    key: r[key]
                    for key in ("pick", "expected_rating", "swing", "entropy")
                    if key in r
                },
                **{"P(" + w + ")": p for w, p in r.get("probabilities", {}).items()},
            )
            for k, r in data["clips"].items()
        ]
    if not rows:
        raise ValueError("No rows to export")
    (folder / "run.json").write_text(json.dumps(data, indent=2, allow_nan=False))

    def safe(x):
        return (
            "'" + x
            if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@"))
            else x
        )

    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(rows[0])
        for r in rows:
            writer.writerow([safe(r[k]) for k in rows[0]])

    def fmt(x):
        return html.escape(
            f"{x:.4f}" if isinstance(x, float) else str(x if x is not None else "—")
        )

    page = """<!doctype html><meta charset=utf-8><title>Earshot report</title>
    <style>body{background:#f7f6ef;color:#143b35;font:15px system-ui;margin:4%}table{border-collapse:collapse}
    td,th{padding:10px;text-align:left;border-bottom:1px solid #ccd6d2}tr.bad{background:#ffe0cd}</style>"""
    page += "<h1>Earshot / " + fmt(data["suite"]) + "</h1>"
    if "changes" in data:
        page += f"<p>{fmt(data['target'] or 'Rating')} · {fmt(data['regressions'])} regressions · Mean change {fmt(data['mean_delta'])} · Tolerance {fmt(data['tolerance'])}</p>"
    page += (
        "<table><tr>" + "".join("<th>" + fmt(k) + "</th>" for k in rows[0]) + "</tr>"
    )
    for r in rows:
        page += (
            ("<tr class=bad>" if r.get("regression") else "<tr>")
            + "".join("<td>" + fmt(r[k]) + "</td>" for k in rows[0])
            + "</tr>"
        )
    (folder / "report.html").write_text(page + "</table>")

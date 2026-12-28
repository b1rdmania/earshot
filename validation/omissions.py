"""Whisper QA on intact lines, truncated audio and grouped scripts."""

import csv
import json
import sys
from pathlib import Path

from earshot.agent import align, script_issues, tokens
from earshot.specialists import audio, words

base = Path("local/validation03")
root = base / "report"
root.mkdir(exist_ok=True)
cache = root / "words07.jsonl"
models = Path("local/models")
with (base / "ratings.csv").open() as f:
    scripts = {
        "ljs-" + r["file_name"][:-4].replace("/", "-"): r["text"]
        for r in csv.DictReader(f)
        if r["file_name"].startswith("gt/")
    }
keys = sorted(scripts)
assert len(keys) == 120
if "--transcribe" in sys.argv:
    with cache.open("x") as f:
        for key in keys:
            print(
                json.dumps([key, words(models, audio(base / (key + ".wav")), "en")]),
                file=f,
                flush=True,
            )
    sys.exit()
with cache.open() as f:
    decoded = dict(map(json.loads, f))
if "--crop" in sys.argv:
    with (root / "cropped07.jsonl").open("x") as f:
        for key in keys[::6]:
            y = audio(base / (key + ".wav"))
            end = round(decoded[key][-3][1] * 16000)
            if not 0 < end < len(y):
                raise ValueError(key)
            print(json.dumps([key, words(models, y[:end], "en")]), file=f, flush=True)
    sys.exit()

with (root / "cropped07.jsonl").open() as f:
    cropped = dict(map(json.loads, f))
if sorted(decoded) != keys or sorted(cropped) != keys[::6]:
    raise ValueError("Incomplete predictions")


def evaluate(group, cut):
    expected = " ".join(scripts[k] for k in group)
    phrase = " ".join(tokens(scripts[group[0]])[-3:])
    heard = list(cropped[group[0]] if cut else decoded[group[0]])
    for k in group[1:]:
        heard.extend(decoded[k])
    match = align(expected, heard, [phrase])
    flags = {i["check"] for i in script_issues(match, 0.10, 2) if i["blocking"]}
    return {
        "any_edit": bool(match["edits"]),
        "wer_only": "wer" in flags,
        "gap_only": "missing_words" in flags,
        "phrase_only": "required_phrase" in flags,
        "wer_or_gap": bool(flags & {"wer", "missing_words"}),
        "wer_or_phrase": bool(flags & {"wer", "required_phrase"}),
    }


report = {}
for length in [1, 6]:
    for cut in [False, True]:
        checks = [evaluate(keys[i : i + length], cut) for i in range(0, 120, 6)]
        report[f"{length}_lines_{'cut' if cut else 'original'}"] = {
            k: sum(c[k] for c in checks) for k in checks[0]
        }
print(json.dumps(report, indent=2))

"""Run from the Earshot checkout. Store scores only, separately from the labels."""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from earshot import listen
from earshot.core import engine
from earshot.native import reference

root = Path("local/validation03")
reference(engine())
for name in sys.argv[1:]:
    rows = json.loads((root / (name + ".json")).read_text())
    out = root / (name + ".jsonl")
    done = (
        {json.loads(line)["key"] for line in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    start = time.monotonic()
    with out.open("a", buffering=1) as f:
        for i, row in enumerate(rows, 1):
            key = row["key"]
            if key in done:
                continue
            path = root / (key + ".wav")
            if name == "speech":
                jobs = {
                    "naturalness": dict(suite="naturalness"),
                    "intelligibility": dict(
                        suite="quality",
                        question="How intelligible is the speech in audio_0?",
                        choices=[
                            "Completely unintelligible",
                            "Mostly unintelligible",
                            "Partly intelligible",
                            "Mostly intelligible",
                            "Completely intelligible",
                        ],
                    ),
                }
            elif name == "digits":
                from earshot.bench import QUESTION

                jobs = {
                    "digits": dict(
                        suite="custom",
                        question=QUESTION,
                        choices=row["pair"] + ["unclear"],
                    )
                }
            elif name == "notes":
                jobs = {"instruments": dict(suite="instruments")}
            else:
                jobs = {s: dict(suite=s) for s in row["suites"]}
            result = {k: asdict(listen(path, **opts)) for k, opts in jobs.items()}
            f.write(json.dumps(dict(key=key, scores=result)) + "\n")
            if i % 10 == 0:
                print(name, i, round(time.monotonic() - start, 2), flush=True)

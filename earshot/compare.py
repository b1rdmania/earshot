"""Compare a completed blind sheet with a later Jev run on identical audio."""

import json
import sys
from pathlib import Path


def compare(votes, report):
    models = {r["id"]: r for r in report["trials"]}
    if not votes or len(models) != len(votes) or len(report["trials"]) != len(votes):
        raise ValueError("Expected a complete session")
    agreement = changed = correct = 0
    for vote in votes:
        row = models.pop(vote["id"], None)
        if row is None:
            raise ValueError("Duplicate or unknown clip")
        if any(row[k] != vote[k] for k in ("sha256", "target", "pair", "voice")):
            raise ValueError("Study mismatch")
        if vote["heard"] not in row["pair"] + ["unclear"]:
            raise ValueError("Unknown answer")
        if len(row["jev"]) == 6:
            from earshot.metrics import metrics

            result = metrics(row)
            a = result["pick"]
            changed += not result["stable"]
        else:
            a, b = [run["pick"] for run in row["jev"]]
            changed += a != b
        agreement += a == vote["heard"]
        correct += a == row["target"]
    return dict(
        agreement=agreement,
        intended_word=correct,
        order_changes=changed,
        total=len(votes),
    )


if __name__ == "__main__":
    print(
        compare(
            json.loads(Path(sys.argv[1]).read_text()),
            json.loads((Path(sys.argv[2])).read_text()),
        )
    )

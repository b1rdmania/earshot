"""Keep all systems for one utterance together."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path


def read(root, prefix, expected):
    rows = [
        r
        for path in sorted(root.glob(prefix + "*.json"))
        for r in json.loads(path.read_text())
    ]
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} {prefix} records, got {len(rows)}")
    return rows


def test_rows(root):
    return read(root, "ccr-test-", 12600)


def balanced(rows):
    """Six utterances per language by deterministic hash."""
    groups = defaultdict(set)
    for r in rows:
        groups[r["lang"]].add(r["group"])
    return {
        g
        for items in groups.values()
        for g in sorted(items, key=lambda v: hashlib.sha256(v.encode()).digest())[:6]
    }


def training_groups(root):
    evaluation = test_rows(root)
    excluded = {i for r in evaluation for i in r["ids"]}
    texts = {r["text"] for r in evaluation if r["text"]}
    groups = defaultdict(list)
    for r in read(root, "y24-blind", 6900) + read(root, "blind_test", 23400):
        groups[r["group"]].append(r)
    for group in groups.values():
        if any(r["text"] in texts or r["ids"][0] in excluded for r in group):
            continue
        yield group


def check_split(source, test):
    if len(source) != 1600 or len(test) != 400:
        raise ValueError("Expected 1600 training and 400 test sentences")

    def keys(groups):
        return {(r["group"], r["ids"][0]) for g in groups for r in g}

    a, b = keys(source), keys(test)
    if len(a) != 16000 or len(b) != 4000:
        raise ValueError("Incomplete SOMOS groups")
    if {g for g, _ in a} & {g for g, _ in b} or {k for _, k in a} & {k for _, k in b}:
        raise ValueError("Overlap between SOMOS training and test sets")


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    rows = test_rows(root)
    keep = balanced(rows)
    subset = root / "baseline" / "clips"
    subset.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if r["group"] in keep:
            for i in r["ids"]:
                clip = subset / (i + ".flac")
                if not clip.exists():
                    clip.symlink_to((root / "audio" / (i + ".flac")).resolve())
    print(len(keep), len(list(subset.glob("*"))))

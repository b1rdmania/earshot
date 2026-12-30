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
    """Six utterances per language by deterministic hash. Exclude clips shorter than 1s for UTMOS."""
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

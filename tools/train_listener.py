"""Train from scratch on authorized, independently scored takes. No pretrained model input."""

import csv
import hashlib
import math
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from earshot.dcn import require_offline
from earshot.earshot2 import features


def prepare(manifest, cache):
    import numpy as np
    import soundfile as sf

    groups = defaultdict(list)
    seen = set()
    with manifest.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            path = manifest.parent / row["path"]
            group = row["group"].strip()
            score = float(row["rating"])
            if not group or not math.isfinite(score) or not 1 <= score <= 5:
                raise ValueError("Each take needs a group and a 1–5 listener mean")
            y, rate = sf.read(path, dtype="float32")
            if rate != 16000 or y.ndim != 1:
                raise ValueError("Use 16 kHz mono recordings")
            key = hashlib.sha256(y.tobytes()).hexdigest()
            if key in seen:
                raise ValueError("Duplicate recording")
            seen.add(key)
            np.save(cache / (key + ".npy"), features(y))
            groups[group].append({"ids": [key], "score": score})
    if not groups or any(len(g) < 2 for g in groups.values()):
        raise ValueError("Provide at least two rated takes in each group")
    if not any(len({r["score"] for r in g}) > 1 for g in groups.values()):
        raise ValueError("All groups are tied")
    return groups.values()


def train(manifest, output):
    require_offline()
    from tools.v2.train import fit

    if output.exists() or output.suffix != ".npz":
        raise ValueError("Choose a new .npz output file")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cache = root / "features"
        cache.mkdir()
        fit(root, prepare(manifest, cache), "listener", output)


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:]))

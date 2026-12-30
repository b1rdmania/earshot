"""Extract acoustic statistics. Each clip is cached by its audio hash."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from earshot.earshot2 import features
from earshot.specialists import audio


def extract(path):
    import numpy as np

    dst = path.parent.parent / "features" / (path.stem + ".npy")
    try:
        value = features(audio(path))
    except ValueError:
        return path.stem
    with dst.with_suffix(".tmp").open("wb") as f:
        np.save(f, value)
    dst.with_suffix(".tmp").replace(dst)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = root / "features"
    out.mkdir(exist_ok=True)
    todo = [
        p
        for p in sorted((root / "audio").glob("*"))
        if not (out / (p.stem + ".npy")).exists()
    ]
    print("Extracting", len(todo), flush=True)
    with ProcessPoolExecutor(3) as pool:
        for i, skipped in enumerate(pool.map(extract, todo, chunksize=20)):
            if skipped:
                print("Skipped", skipped)
            if i % 3000 == 0:
                print(i, flush=True)

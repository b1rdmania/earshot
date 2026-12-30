"""Run the frozen head or UTMOS on identical in-range clips, separately."""

import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

from earshot import specialists
from earshot.dcn import require_offline


def run(folder, engine, root, head=None):
    require_offline()
    paths = []
    for path in sorted((folder / "clips").iterdir()):
        if path.suffix not in (".flac", ".wav"):
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != path.stem:
            raise ValueError("Clip changed")
        if 1 <= sf.info(path).duration <= 30:
            paths.append(path)
    if engine == "utmos":
        rows = [
            {
                "path": str(p),
                "naturalness": specialists.mos(root, "utmos", specialists.audio(p)),
            }
            for p in paths
        ]
        print(json.dumps({"takes": rows}, allow_nan=False))
    elif engine == "earshot2":
        import numpy as np

        from earshot.earshot2 import features, load_weights, predict

        weights = load_weights(root)
        x = np.stack([features(specialists.audio(p)) for p in paths])
        scores = predict(weights, x)
        rows = [
            {"path": str(p), "naturalness": float(score)}
            for p, score in zip(paths, scores, strict=True)
        ]
        print(json.dumps({"takes": rows}, allow_nan=False))
    elif engine == "earshot1":
        from earshot.dcn import verify
        from earshot.earshot1 import run as predict

        verify(root)
        predict(root, head or folder.parent / "earshot1/earshot1.npz", paths)
    else:
        raise ValueError(engine)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        sys.argv[2],
        Path(sys.argv[3]).resolve(),
        *map(Path, sys.argv[4:]),
    )

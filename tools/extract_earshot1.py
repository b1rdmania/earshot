"""Cache frozen features for the public LJS-MOS-120 benchmark, offline."""

import csv
import hashlib
import sys
from pathlib import Path

from earshot.dcn import require_offline, verify
from earshot.earshot1 import embedding


def extract(root, base, out):
    require_offline()
    sys.path.insert(0, str(root / "code"))
    verify(root)
    import numpy as np
    import soundfile as sf
    from dialog_dcn.hf import HFModel

    listener = HFModel(str(root / "model"), device="mps")
    out.mkdir(parents=True, exist_ok=True)
    with (base / "report/inputs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == "naturalness"]
    for i, r in enumerate(rows):
        path = base / (r["clip"] + ".wav")
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("Clip changed")
        dest = out / (r["sha256"] + ".npy")
        if not dest.exists():
            y, sr = sf.read(path, dtype="float32")
            if sr != 16000 or y.ndim != 1:
                raise ValueError("Expected 16 kHz mono")
            x = embedding(listener, y)
            if i == 0:
                print(x.shape, flush=True)
            np.save(dest, x)
        if i % 40 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    extract(*(Path(p).resolve() for p in sys.argv[1:]))

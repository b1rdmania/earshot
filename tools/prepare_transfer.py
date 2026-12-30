"""Unpack two pinned listening tests into content-addressed clips."""

import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

SHA = "7282df73bb368d8cbaae9b8ff3813ec33199f9531d8f465ed57df425781a497f"


def taiwan(folder):
    source = folder / "tw.parquet"
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected benchmark revision")
    clips = folder / "clips"
    clips.mkdir(exist_ok=True)
    pairs = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            for side in ("a", "b"):
                wav = row.pop("audio_" + side)["bytes"]
                digest = hashlib.sha256(wav).hexdigest()
                if digest != row["sha256_" + side]:
                    raise ValueError("Audio hash mismatch")
                (clips / (digest + ".wav")).write_bytes(wav)
            pairs.append(row)
    (folder / "pairs.json").write_text(json.dumps(pairs))


def spanish(folder):
    source = folder / "es.parquet"
    with source.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "add99f848a73df2fd7fb6941b2aa0854f3f6361e0aff0c0b9bf053ef0e123cad"
        ):
            raise ValueError("Unexpected Spanish benchmark revision")
    clips = folder / "clips"
    clips.mkdir(exist_ok=True)
    labels = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            wav = row["file_path"]["bytes"]
            digest = hashlib.sha256(wav).hexdigest()
            (clips / (digest + ".wav")).write_bytes(wav)
            labels.append([digest, row["speaker_id"], row["rating"]])
    (folder / "labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    {"tw": taiwan, "es": spanish}[sys.argv[1]](Path(sys.argv[2]))

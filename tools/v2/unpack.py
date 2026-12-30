"""Verify URGENT shards and keep each audio file once. No predicted labels."""

import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

PREFIX = {"a323403f": "y24-", "5e798f48": "", "3cd196cf": "ccr-"}


def unpack(root, filename, digest):
    with filename.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Invalid checksum: {filename}")
    rows = []
    test = filename.name.startswith("ccr-")
    for batch in pq.ParquetFile(filename).iter_batches(batch_size=24):
        for r in batch.to_pylist():
            ids = []
            for suffix in ("_a", "_b") if test else ("",):
                data = r["audio" + suffix]["bytes"]
                key = hashlib.sha256(data).hexdigest()
                path = root / "audio" / (key + ".flac")
                if not path.exists():
                    path.write_bytes(data)
                ids.append(key)
            votes = r["listener_scores" if test else "raw_ratings"]
            score = r["cmos" if test else "mos"]
            if abs(mean(votes) - score) > 0.000501:
                raise ValueError("Rating mismatch")
            text = "".join(c for c in (r.get("text") or "").casefold() if c.isalnum())
            rows.append(
                {
                    "ids": ids,
                    "group": r.get("utterance_id", r["sample_id"]),
                    "lang": r.get("language", "und"),
                    "score": score,
                    "n": len(votes),
                    "text": hashlib.sha256(text.encode()).hexdigest() if text else None,
                    "systems": [
                        r["system_id" + s] for s in (("_a", "_b") if test else ("",))
                    ],
                }
            )
    dest = filename.with_suffix(".json")
    dest.with_suffix(".tmp").write_text(json.dumps(rows))
    dest.with_suffix(".tmp").replace(dest)
    print(dest, len(rows), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "audio").mkdir(exist_ok=True)
    for line in Path(__file__).with_name("shards.tsv").read_text().splitlines():
        path, digest, revision = line.split()
        filename = root / (PREFIX[revision[:8]] + Path(path).name)
        unpack(root, filename, digest)

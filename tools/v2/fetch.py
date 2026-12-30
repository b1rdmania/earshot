"""Explicit downloads for the offline Earshot-2 research pipeline."""

import hashlib
import sys
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from unpack import PREFIX


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for row in Path(__file__).with_name("shards.tsv").read_text().splitlines():
        key, digest, revision = row.split()
        prefix = PREFIX[revision[:8]]
        year = {"y24-": 2024, "": 2025, "ccr-": 2026}[prefix]
        url = f"https://huggingface.co/datasets/urgent-challenge/urgent{year}-sqa/resolve/{revision}/{key}"
        dst = root / (prefix + Path(key).name)
        tmp = dst.with_suffix(".partial")
        if not dst.exists():
            with urlopen(url, timeout=120) as src, tmp.open("wb") as out:
                copyfileobj(src, out)
        path = dst if dst.exists() else tmp
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {path}")
        if path != dst:
            tmp.replace(dst)
        print(dst, flush=True)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))

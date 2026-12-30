"""Build a sentence-disjoint, synthetic-only SOMOS split for research."""

import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

SHA = "bb43466d6d90cb1eea57bdbf4e7c776382e3f85c57256e61db091266df8ee994"


def prepare(root):
    archive = root / "somos.zip"
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Wrong SOMOS archive")
    out = root / "tts"
    audio = out / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    with ZipFile(archive) as z:
        with z.open("raw_scores_with_metadata/raw_scores.tsv") as f:
            models = {}
            for row in csv.DictReader(io.TextIOWrapper(f), delimiter="\t"):
                key = row["utteranceId"]
                if models.setdefault(key, row["modelId"]) != row["modelId"]:
                    raise ValueError("Conflicting model")
        with z.open("audios.zip") as data, ZipFile(data) as clips:
            for split in ("train", "valid", "test"):
                rows = (
                    z.read(f"training_files/split1/clean/{split}_mos_list.txt")
                    .decode()
                    .splitlines()
                )
                for row in csv.DictReader(rows):
                    name = row["utteranceId"]
                    key = Path(name).stem
                    sentence, system = key.rsplit("_", 1)
                    if system == "000":
                        continue
                    raw = clips.read("audios/" + name)
                    digest = hashlib.sha256(raw).hexdigest()
                    (audio / (digest + ".wav")).write_bytes(raw)
                    groups[sentence].append(
                        {
                            "ids": [digest],
                            "group": sentence,
                            "system": system,
                            "model": models[key],
                            "score": float(row["mean"]),
                        }
                    )
                print(split, len(groups), flush=True)
    keys = sorted(groups, key=lambda k: hashlib.sha256(k.encode()).digest())
    if len(keys) != 2000 or any(len(g) != 10 for g in groups.values()):
        raise ValueError("Incomplete speech groups")
    for split, keys_subset in (("test", keys[:400]), ("train", keys[400:])):
        (out / (split + ".json")).write_text(
            json.dumps([groups[k] for k in keys_subset])
        )


def subset(out):
    groups = json.loads((out / "test.json").read_text())
    clips = out / "baseline" / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for g in groups[:20]:
        for row in g:
            name = row["ids"][0] + ".wav"
            target = clips / name
            if not target.exists():
                target.symlink_to((out / "audio" / name).resolve())


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

    subset(Path(sys.argv[1]) / "tts")

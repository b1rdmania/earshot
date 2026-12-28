"""Fetch only labelled audio and metadata. Never import dataset code."""

import concurrent.futures
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path("local/validation03")
ROOT.mkdir(parents=True, exist_ok=True)
LJS = "cfe4515a877847a6814d75675f460676d7b9a906"
VSCO = "52ceb8232052f43e60090dbdccc6eff7d0252ac2"
BASE = (
    "https://huggingface.co/datasets/stefantaubert/ljs-mos-120/resolve/"
    + LJS
    + "/train/"
)


def get(url, out, expected=None):
    if not out.exists():
        tmp = out.with_suffix(".partial")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "60",
                "--proto",
                "=https",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(out)
    if expected:
        data = out.read_bytes()
        digest = (
            hashlib.sha256(data).hexdigest()
            if len(expected) == 64
            else hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        )
        if expected != digest:
            raise ValueError(out)
    return out


def speech():
    meta = json.loads(
        get(
            "https://huggingface.co/api/datasets/stefantaubert/ljs-mos-120/revision/"
            + LJS
            + "?blobs=true",
            ROOT / "ljsinfo",
        ).read_text()
    )
    assert meta["sha"] == LJS
    get(BASE + "metadata.csv", ROOT / "ratings.csv")
    return [
        dict(
            key="ljs-" + f["rfilename"][6:-4].replace("/", "-"),
            url=BASE + f["rfilename"][6:],
            hash=f["lfs"]["sha256"],
            file=f["rfilename"][6:],
        )
        for f in meta["siblings"]
        if f["rfilename"].endswith(".wav")
    ]


def fetch(row):
    if not row["key"].replace("-", "").isalnum():
        raise ValueError("Unexpected clip ID")
    dest = ROOT / (row["key"] + ".wav")
    if dest.exists():
        return
    src = get(row["url"], ROOT / (row["key"] + ".source"), row.get("hash"))
    tmp = dest.with_suffix(".tmp.wav")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(dest)


def download(name, rows):
    (ROOT / (name + ".json")).write_text(json.dumps(rows, indent=2))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(fetch, rows), 1):
            if i % 40 == 0:
                print(i, flush=True)


if __name__ == "__main__" and sys.argv[1] == "speech":
    download("speech", speech())


def notes():
    meta = json.loads(
        get(
            "https://api.github.com/repos/sgossner/VSCO-2-CE/git/trees/"
            + VSCO
            + "?recursive=1",
            ROOT / "vsco",
        ).read_text()
    )
    assert meta["sha"] == VSCO
    paths = sorted(
        (x["path"], x["sha"]) for x in meta["tree"] if x["path"].endswith(".wav")
    )
    groups = {
        "keys or synth": [
            "Keys/Upright Nr1/",
            "Keys/Upright Piano/",
            "Keys/Organ/Quiet/",
            "Keys/Organ/Loud/",
        ],
        "drums or percussion": [
            "Percussion/BDrumNewhit",
            "Percussion/Snare2-HitNS",
            "Percussion/Claves1_Hit",
            "Percussion/Conga-HitN",
            "Percussion/Cowbell1_Hit",
        ],
        "orchestral instruments": [
            "Strings/Solo Violin/Arco Vib/",
            "Strings/Cello Section/susvib/",
            "Brass/Trumpet/sus/",
            "Woodwinds/Flute/susNV/",
            "Woodwinds/Bassoon/sus/",
        ],
    }
    rng = random.Random(2026)
    rows = []
    for label, prefixes in groups.items():
        for pre in prefixes:
            for path, sha in rng.sample(
                [x for x in paths if x[0].startswith(pre)], 20 // len(prefixes)
            ):
                rows.append(
                    dict(
                        key=f"note-{len(rows):03}",
                        label=label,
                        source=pre,
                        hash=sha,
                        url="https://raw.githubusercontent.com/sgossner/VSCO-2-CE/"
                        + VSCO
                        + "/"
                        + quote(path),
                    )
                )
    return rows


if __name__ == "__main__" and sys.argv[1] == "notes":
    download("notes", notes())

FSDD = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"


def digits():
    import re

    words = "zero one two three four five six seven eight nine".split()
    meta = json.loads(
        get(
            "https://api.github.com/repos/Jakobovski/free-spoken-digit-dataset/git/trees/"
            + FSDD
            + "?recursive=1",
            ROOT / "fsdd",
        ).read_text()
    )
    assert meta["sha"] == FSDD
    rows = []
    for f in meta["tree"]:
        match = re.fullmatch(r"recordings/(\d)_([a-z]+)_0.wav", f["path"])
        if match:
            digit = int(match[1])
            rows.append(
                dict(
                    key=f"digit-{digit}-{match[2]}",
                    source=match[2],
                    label=words[digit],
                    pair=words[digit // 2 * 2 : digit // 2 * 2 + 2],
                    hash=f["sha"],
                    url="https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/"
                    + FSDD
                    + "/"
                    + f["path"],
                )
            )
    assert len(rows) == 60
    return rows


if __name__ == "__main__" and sys.argv[1] == "digits":
    download("digits", digits())

"""CC0 Open Goldberg performance vs matched duration human speech. Store the manifest."""

import json
import random
import re
import subprocess
import time
from urllib.parse import quote

from fetch import ROOT, get

cat = "https://commons.wikimedia.org/wiki/Category:The_Open_Goldberg_Variations_by_Kimiko_Ishizaka_(album)"
titles = sorted(
    set(
        re.findall(
            'data-mwtitle="(Kimiko_Ishizaka_[^"]+ogg)"',
            get(cat, ROOT / "category.html").read_text(),
        )
    )
)
assert len(titles) == 32
rows = []


def excerpt(src, key, start):
    dest = ROOT / (key + ".wav")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ss",
            str(start),
            "-t",
            "5",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(dest),
        ],
        check=True,
    )
    return key


for i, title in enumerate(titles[:10]):
    page = "https://commons.wikimedia.org/wiki/File:" + quote(title)
    html = get(page, ROOT / f"page{i}.html").read_text()
    if "creativecommons.org/publicdomain/zero/1.0" not in html:
        print("no cc0", title, flush=True)
        continue
    match = re.search(
        r'https://upload.wikimedia.org/wikipedia/commons/[a-f0-9]/[a-f0-9]{2}/[^"? ]+\.ogg',
        html,
    )
    if not match:
        print("no url", title, flush=True)
        continue
    url = match.group()
    if not (ROOT / f"public{i}.ogg").exists():
        time.sleep(6)
    src = get(url, ROOT / f"public{i}.ogg")
    key = excerpt(src, f"piano-{i:02}", 10)
    rows.append(
        dict(
            key=key,
            source=page,
            url=url,
            label="instrumental music",
            suites=["music", "classify"],
        )
    )
    print(key, flush=True)
originals = [
    r
    for r in json.loads((ROOT / "speech.json").read_text())
    if r["file"].startswith("gt/")
    and (ROOT / (r["key"] + ".wav")).stat().st_size >= 160080
]
for r in random.Random(2026).sample(originals, len(rows)):
    key = excerpt(ROOT / (r["key"] + ".wav"), "spoken-" + r["key"], 0)
    rows.append(
        dict(key=key, source=r["key"], label="no music", suites=["music", "classify"])
    )
(ROOT / "pilot.json").write_text(json.dumps(rows, indent=2))

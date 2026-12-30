"""Advisory language-specific transcript check. Never create preference labels."""

import json
import sys
from pathlib import Path

from earshot import specialists
from earshot.agent import tokens
from earshot.dcn import require_offline
from earshot.earshot3 import audit


def matches(script, heard, lang):
    # The only numeral used in these twelve prompts.
    number = {"de": "zwanzig", "en": "twenty", "es": "veinte"}[lang]

    def normalize(text):
        return [number if word == "20" else word for word in tokens(text)]

    return normalize(script) == normalize(heard)


def check(root):
    require_offline()
    rows = []
    for group in audit(root):
        c = group["control"]
        for t in group["takes"]:
            y = specialists.audio(root / t["file"])
            heard = " ".join(w for w, _, _ in specialists.words(root, y, c["language"]))
            rows.append(
                {
                    "file": t["file"],
                    "match": matches(c["script"], heard, c["language"]),
                    "heard": heard,
                }
            )
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    check(Path(sys.argv[1]))

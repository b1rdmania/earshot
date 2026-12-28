"""Turn a directory of speech samples into a portable blind test."""

import argparse
import base64
import json
import re
from .core import score_orders, inspect_audio
from pathlib import Path

from earshot.assets import REV
from earshot.metrics import metrics, orders
from earshot.report import publish

HERE = Path(__file__).resolve().parent
QUESTION = (
    "Which final word do you hear in audio_0? Choose unclear if neither word is clear."
)
DEFAULT = ["pack/back", "coat/goat", "fan/van", "sip/zip", "cheap/jeep"]


def word_pairs(pairs):
    words = {}
    for entry in pairs:
        pair = entry.split("/")
        if len(pair) != 2:
            raise ValueError(f"Expected word/word, got {entry}")
        for word in pair:
            if (
                not re.fullmatch("[a-z]+", word)
                or word in words
                or word in ("unclear", "tie")
            ):
                raise ValueError(f"Invalid or duplicate word: {word}")
            words[word] = pair
    if not words:
        raise ValueError("Supply at least one pair")
    return words


def trials(folder, pairs):
    words = word_pairs(pairs)
    voices = sorted(
        p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not voices:
        raise ValueError("Supply at least one voice subfolder and one pair")
    for voice in voices:
        if (
            not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9 _.-]*", voice.name)
            or voice.name == "All"
        ):
            raise ValueError(f"Invalid voice name: {voice.name}")
        for word, pair in words.items():
            wav = voice / (word + ".wav")
            signal = inspect_audio(wav)
            raw = wav.read_bytes()
            yield dict(
                id=wav.relative_to(folder).as_posix(),
                voice=voice.name,
                target=word,
                pair=pair,
                sha256=signal["sha256"],
                audio=base64.b64encode(raw).decode(),
            )


def predict(row, classify, folder):
    return score_orders(classify, folder / row["id"], QUESTION, orders(row["pair"]))


def build(folder, pairs, output, native=False):
    rows = list(trials(folder, pairs))
    if native:
        from earshot.native import Tiny, reference

        model = Tiny()
        reference(model)
        for row in rows:
            row["jev"] = predict(row, model, folder)
            row["metrics"] = metrics(row)
    output.mkdir(exist_ok=True, parents=True)
    if native:
        report = dict(
            engine="native-mlx-fp32",
            revision=REV,
            question=QUESTION,
            trials=[{k: v for k, v in r.items() if k != "audio"} for r in rows],
        )
        (output / "jev.json").write_text(json.dumps(report, indent=2))
        publish(rows, output)
    payload = json.dumps(rows).replace("<", r"\u003c")
    dest = output / ("Jev.html" if native else "Listen.html")
    dest.write_text((HERE / "sheet.html").read_text().replace("/*DATA*/", payload))
    print(dest, len(rows), "clips")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Directory containing one folder per voice"
    )
    parser.add_argument(
        "--pairs", nargs="+", default=DEFAULT, help="Word pairs, e.g. pack/back sip/zip"
    )
    parser.add_argument("--output", type=Path, default=Path("local/results"))
    parser.add_argument(
        "--native", action="store_true", help="Run Jev-Tiny locally with MLX"
    )
    args = parser.parse_args()
    build(args.folder, args.pairs, args.output, args.native)

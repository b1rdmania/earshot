"""Turn a directory of speech samples into a portable blind test."""

import argparse
import base64
import hashlib
import json
import math
import re
import wave
from pathlib import Path

from earshot.assets import REV
from earshot.metrics import metrics, orders
from earshot.report import publish

HERE = Path(__file__).resolve().parent
QUESTION = (
    "Which final word do you hear in audio_0? Choose unclear if neither word is clear."
)
DEFAULT = ["pack/back", "coat/goat", "fan/van", "sip/zip", "cheap/jeep"]


def trials(folder, pairs):
    """Read one directory per voice, with one WAV per target."""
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
    voices = sorted(
        p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not voices or not words:
        raise ValueError("Supply at least one voice subfolder and one pair")
    for voice in voices:
        if (
            not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9 _.-]*", voice.name)
            or voice.name == "All"
        ):
            raise ValueError(f"Invalid voice name: {voice.name}")
        for word, pair in words.items():
            wav = voice / (word + ".wav")
            with wave.open(str(wav)) as f:
                if (
                    f.getparams()[:3] != (1, 2, 16000)
                    or not 200 < f.getnframes() <= 960000
                ):
                    raise ValueError(
                        f"Expected 16 kHz mono PCM16, 201 samples to 60 s: {wav}"
                    )
                if len(f.readframes(f.getnframes())) != 2 * f.getnframes():
                    raise ValueError(f"Truncated audio: {wav}")
            raw = wav.read_bytes()
            yield dict(
                id=wav.relative_to(folder).as_posix(),
                voice=voice.name,
                target=word,
                pair=pair,
                sha256=hashlib.sha256(raw).hexdigest(),
                audio=base64.b64encode(raw).decode(),
            )


def predict(row, classify, folder):
    runs = []
    for labels in orders(row["pair"]):
        results = classify(
            str(folder / row["id"]), question=QUESTION, candidate_labels=labels
        )
        scores = {x["label"]: x["score"] for x in results}
        if (
            len(results) != 3
            or set(scores) != set(labels)
            or not all(0 <= p <= 1 for p in scores.values())
            or not math.isclose(sum(scores.values()), 1, abs_tol=1e-5)
        ):
            raise ValueError("Invalid Jev probabilities")
        runs.append(
            dict(labels=labels, scores=scores, pick=max(scores, key=scores.get))
        )
    return runs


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

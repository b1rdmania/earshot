"""Analysis for canonical mono, 16 kHz PCM16 WAV inputs."""

import array
import hashlib
import itertools
import math
import sys
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from .assets import REV
from .metrics import summarize, winner

SUITES = {
    "classify": (
        "What is most prominent in audio_0?",
        ["speech", "music", "environmental sound", "silence"],
    ),
    "music": (
        "Which best describes the music in audio_0?",
        ["instrumental music", "music with singing or rap", "no music", "unclear"],
    ),
    "instruments": (
        "Which instrument family is most prominent in audio_0? Choose no music if none is playing.",
        [
            "drums or percussion",
            "guitar or bass",
            "keys or synth",
            "orchestral instruments",
            "other or unclear",
            "no music",
        ],
    ),
    "events": (
        "Which event is most prominent in audio_0?",
        ["knock", "clapping", "footsteps", "other"],
    ),
    "defects": (
        "Which audible defect is most prominent in audio_0?",
        ["distortion", "background noise", "dropouts", "none"],
    ),
    "prosody": (
        "How does the pitch end in audio_0?",
        ["rising", "falling", "level", "unclear"],
    ),
    "emphasis": ("Which word receives the strongest emphasis in audio_0?", []),
    "pronunciation": (
        "Which pronunciation best matches the final word in audio_0?",
        [],
    ),
    "quality": (
        "Rate the overall perceived speech quality of audio_0 from very poor to excellent.",
        ["Very poor (1)", "Poor (2)", "Fair (3)", "Good (4)", "Excellent (5)"],
    ),
    "naturalness": (
        "How natural does the speech sound in audio_0?",
        ["Very unnatural", "Unnatural", "Neutral", "Natural", "Very natural"],
    ),
    "speaker": (
        "Do audio_0 and audio_1 sound like the same speaker?",
        ["same speaker", "different speakers", "unclear"],
    ),
    "activity": ("What is audible in audio_0?", ["speech", "no speech"]),
    "custom": ("", []),
}
ORDINAL = {"quality", "naturalness"}


def inspect_audio(path):
    """Return signal measurements without loading an inference backend."""
    path = Path(path)
    with wave.open(str(path)) as f:
        n = f.getnframes()
        if f.getparams()[:3] != (1, 2, 16000) or not 200 < n <= 960000:
            raise ValueError(
                f"{path.name}: expected mono PCM16 16 kHz WAV, 201 samples to 60 s"
            )
        data = array.array("h", f.readframes(n))
    if len(data) != n:
        raise ValueError("Truncated WAV")
    if sys.byteorder == "big":
        data.byteswap()
    peak = max(abs(min(data)), max(data))
    rms = math.sqrt(sum(x * x for x in data) / n)

    def db(value):
        return round(20 * math.log10(value / 32768), 3) if value else None

    return dict(
        seconds=n / 16000,
        peak_dbfs=db(peak),
        rms_dbfs=db(rms),
        rail_samples=sum(x in (-32768, 32767) for x in data),
        dc_offset=fmean(data) / 32768,
        silent=peak == 0,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


@dataclass
class Result:
    probabilities: dict
    pick: str | None
    entropy: float
    swing: float | None
    stable: bool | None
    expected_rating: float | None
    runs: list
    question: str
    suite: str
    backend: str
    signal: dict
    reference_sha256: str | None


@lru_cache(maxsize=1)
def engine():
    from .assets import ROOT

    if not (ROOT / "part-00001.safetensors").is_file():
        raise ValueError("Model files missing. Run earshot setup first.")
    try:
        from .native import Tiny
    except ImportError as exc:
        raise RuntimeError(
            "Native scoring requires the MLX dependencies and a Metal device."
        ) from exc
    return Tiny()


def _schedule(labels, mode):
    if mode == "fixed":
        return [labels]
    if mode == "all":
        if len(labels) > 4:
            raise ValueError("All orders is limited to four choices")
        return list(itertools.permutations(labels))
    if mode != "balanced":
        raise ValueError("Choose fixed, balanced or all")
    return (
        list(itertools.permutations(labels))
        if len(labels) <= 3
        else [labels[i:] + labels[:i] for i in range(len(labels))]
    )


def listen(
    path,
    question=None,
    choices=None,
    *,
    suite="custom",
    reference=None,
    order="balanced",
    backend=None,
):
    """Run a preset or a custom choice question. Supply a callable to swap backends."""
    if suite not in SUITES:
        raise ValueError("Unknown suite")
    default_q, default_labels = SUITES[suite]
    question = default_q if question is None else question
    if isinstance(choices, str):
        raise ValueError("Supply choices as a list")
    labels = list(default_labels if choices is None else choices)
    ordinal = suite in ORDINAL
    if not isinstance(question, str) or not question.strip() or len(question) > 1024:
        raise ValueError("Supply a question of 1–1024 characters")
    if not 2 <= len(labels) <= (10 if ordinal else 64) or any(
        not isinstance(w, str) or not w.strip() or len(w) > 128 for w in labels
    ):
        raise ValueError("Supply 2–64 nonempty choices (up to 10 ordered levels)")
    if len({w.strip().casefold() for w in labels}) != len(labels):
        raise ValueError("Choices must be distinct")
    if (suite == "speaker") != (reference is not None):
        raise ValueError("Supply a reference only for the speaker suite")
    signal = inspect_audio(path)
    ref_hash = inspect_audio(reference)["sha256"] if reference is not None else None
    schedule = _schedule(labels, "fixed" if ordinal else order)
    model = engine() if backend is None else backend
    runs = score_orders(model, path, question, schedule, reference, ordinal)
    probs, top, entropy, ranges, stable = summarize(labels, runs)
    return Result(
        probs,
        top,
        entropy,
        max(ranges.values()) if ranges else None,
        stable,
        sum(i * probs[w] for i, w in enumerate(labels, 1)) if ordinal else None,
        runs,
        question,
        suite,
        "jev-tiny@" + REV if backend is None else getattr(model, "name", "custom"),
        signal,
        ref_hash,
    )


def score_orders(model, path, question, schedule, reference=None, ordinal=False):
    runs = []
    for seq in schedule:
        result = model(
            str(path),
            question=question,
            candidate_labels=list(seq),
            reference_path=reference,
            ordinal=ordinal,
        )
        scores = {r["label"]: float(r["score"]) for r in result}
        if (
            len(result) != len(seq)
            or set(scores) != set(seq)
            or not all(0 <= p <= 1 for p in scores.values())
            or not math.isclose(sum(scores.values()), 1, abs_tol=1e-5)
        ):
            raise ValueError("Invalid backend probabilities")
        runs.append(dict(labels=list(seq), scores=scores, pick=winner(scores)))
    return runs

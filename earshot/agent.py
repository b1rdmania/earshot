"""Policy for one render. Only explicit gates affect the exit status."""

import math
import re

from . import specialists as models
from .mix import inspect_mix


def tokens(s):
    return re.findall(r"[^\W_]+", s.casefold().replace("’", "").replace("'", ""))


def align(expected, words):
    from rapidfuzz.distance import Levenshtein

    ref = tokens(expected)
    if not ref:
        raise ValueError("Provide a transcript with words")
    timed = [(t, float(a), float(b)) for w, a, b in words for t in tokens(w)]
    heard = [w for w, _, _ in timed]
    edits = []
    for op, i, j in Levenshtein.editops(ref, heard):
        start = timed[j][1] if j < len(timed) else (timed[-1][2] if timed else None)
        edits.append(
            dict(
                operation=op,
                expected=ref[i] if op != "insert" else None,
                heard=heard[j] if op != "delete" else None,
                time=start,
            )
        )
    return dict(
        reference_words=len(ref),
        wer=len(edits) / len(ref),
        edits=edits,
        transcript=" ".join(heard),
    )


def music(y):
    import librosa
    import numpy as np

    if len(y) < 32000 or not y.any():
        return dict(bpm=None, beats=0, key=None)
    tempo, beats = librosa.beat.beat_track(y=y, sr=16000, hop_length=256)
    chroma = librosa.feature.chroma_stft(y=y, sr=16000).mean(axis=1)
    # Krumhansl-Kessler major and minor key profiles in chromatic order.
    profiles = {
        "major": [
            6.35,
            2.23,
            3.48,
            2.33,
            4.38,
            4.09,
            2.52,
            5.19,
            2.39,
            3.66,
            2.29,
            2.88,
        ],
        "minor": [
            6.33,
            2.68,
            3.52,
            5.38,
            2.60,
            3.53,
            2.54,
            4.75,
            3.98,
            2.69,
            3.34,
            3.17,
        ],
    }
    key = None
    if chroma.std() > 1e-6:
        score, label = max(
            (np.corrcoef(chroma, np.roll(p, i))[0, 1], note + " " + mode)
            for mode, p in profiles.items()
            for i, note in enumerate("C C# D D# E F F# G G# A A# B".split())
        )
        if score > 0.5:
            key = label
    return dict(
        bpm=float(np.asarray(tempo).item()) if len(beats) >= 3 else None,
        beats=len(beats),
        key=key,
    )


def assess(a):
    transcript = a.script.read_text(encoding="utf-8") if a.script else a.transcript
    if transcript is not None and not tokens(transcript):
        raise ValueError("Provide a transcript with words")
    speech = transcript is not None or a.mos or a.speaker
    musical = a.instruments or a.max_bpm_delta is not None
    profile = (
        a.profile
        if a.profile != "auto"
        else ("speech" if speech else "music" if musical else "mix")
    )
    if (speech and profile != "speech") or (musical and profile != "music"):
        raise ValueError("Use separate runs for music and speech checks")
    if profile == "speech" and not speech:
        raise ValueError("Select --transcript, --mos or --speaker for speech")
    if a.max_wer is not None and transcript is None:
        raise ValueError("--max-wer requires --transcript")
    if (
        a.speaker or a.max_bpm_delta is not None or a.max_duration_delta is not None
    ) and not a.reference:
        raise ValueError("Comparison requires --reference")
    limits = dict(
        wer=a.max_wer, duration_delta=a.max_duration_delta, bpm_delta=a.max_bpm_delta
    )
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in limits.values()):
        raise ValueError("Limits must be finite and nonnegative")
    mix = inspect_mix(a.path, a.seconds, a.max_mono_loss)
    checks = {"mix": mix}
    issues = []
    hints = {
        "mono_loss": "Check stereo phase",
        "mono_null": "Check channel polarity",
        "full_scale": "Inspect peak levels",
        "silence": "Check for missing audio",
    }
    for w in mix["windows"]:
        for flag in w["flags"]:
            issues.append(
                dict(
                    check=flag,
                    time=w["start"],
                    end=w["end"],
                    blocking=flag in a.fail_on,
                    action=hints[flag],
                )
            )

    def delta(key, value, action):
        checks[key] = value
        limit = limits[key]
        if limit is not None and (value is None or abs(value) > limit):
            issues.append(dict(check=key, blocking=True, action=action))

    if a.reference:
        ref = inspect_mix(a.reference, a.seconds, a.max_mono_loss)
        delta(
            "duration_delta", mix["seconds"] - ref["seconds"], "Check render boundaries"
        )
    if profile != "mix":
        if mix["seconds"] > 600 or (a.reference and ref["seconds"] > 600):
            raise ValueError("Split specialist inputs into clips of at most 10 minutes")
        y = models.audio(a.path)
        root = a.models.resolve()
        if profile == "music":
            checks["music"] = music(y)
            if a.instruments:
                if len(y) > 960000:
                    raise ValueError("Use up to 60 s for instrument identification")
                checks["yamnet"] = models.instrument(root, y)
            if a.reference:
                other = music(models.audio(a.reference))
                checks["reference_music"] = other
                x, z = checks["music"]["bpm"], other["bpm"]
                delta(
                    "bpm_delta",
                    x - z if x and z else None,
                    "Check beat alignment or supply a longer excerpt",
                )
        else:
            if transcript is not None:
                match = align(transcript, models.words(root, y, a.language))
                checks["whisper"] = match
                if match["edits"]:
                    issues.append(
                        dict(
                            check="wer",
                            blocking=a.max_wer is not None and match["wer"] > a.max_wer,
                            time=match["edits"][0]["time"],
                            action="Compare recognized edits with script before regenerating",
                        )
                    )
            for name in a.mos:
                checks[name] = models.mos(root, name, y)
            if a.speaker:
                checks["speaker_cosine"] = float(
                    models.embed(root, y)
                    @ models.embed(root, models.audio(a.reference))
                )
    blocked = any(i["blocking"] for i in issues)
    gated = bool(a.fail_on) or any(v is not None for v in limits.values())
    return dict(
        schema=1,
        profile=profile,
        verdict="retry" if blocked else "pass" if gated else "measured",
        checks=checks,
        issues=issues,
        limits=limits,
        fail_on=a.fail_on,
    )

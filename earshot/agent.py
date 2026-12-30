"""Policy for one render. Only explicit gates affect the exit status."""

import math
import re

from . import specialists as models
from .mix import inspect_mix


def tokens(s):
    return re.findall(r"[^\W_]+", s.casefold().replace("’", "").replace("'", ""))


def occurrences(sequence, phrase):
    return sum(
        sequence[i : i + len(phrase)] == phrase
        for i in range(len(sequence) - len(phrase) + 1)
    )


def align(expected, words, required=()):
    from rapidfuzz.distance import Levenshtein

    ref = tokens(expected)
    if not ref:
        raise ValueError("Provide a transcript with words")
    timed = [(t, float(a), float(b)) for w, a, b in words for t in tokens(w)]
    heard = [w for w, _, _ in timed]
    phrases = []
    for phrase in required:
        parts = tokens(phrase)
        count = occurrences(ref, parts) if parts else 0
        if not count:
            raise ValueError(f"Required phrase absent from script: {phrase!r}")
        phrases.append(
            dict(phrase=phrase, expected=count, heard=occurrences(heard, parts))
        )
    edits = []
    omissions = []
    previous = None
    for op, i, j in Levenshtein.editops(ref, heard):
        start = timed[j][1] if j < len(timed) else (timed[-1][2] if timed else None)
        if op == "delete":
            if previous != (i - 1, j):
                omissions.append(dict(start_word=i, end_word=i, time=start))
            omissions[-1]["end_word"] = i + 1
            previous = (i, j)
        else:
            previous = None
        edits.append(
            dict(
                operation=op,
                expected=ref[i] if op != "insert" else None,
                heard=heard[j] if op != "delete" else None,
                time=start,
            )
        )
    for span in omissions:
        a, b = span["start_word"], span["end_word"]
        span.update(count=b - a, text=" ".join(ref[a:b]))
    return dict(
        omissions=omissions,
        longest_omission=max((span["count"] for span in omissions), default=0),
        required_phrases=phrases,
        reference_words=len(ref),
        wer=len(edits) / len(ref),
        edits=edits,
        transcript=" ".join(heard),
    )


def script_issues(match, max_wer, max_missing):
    if match["edits"]:
        yield dict(
            check="wer",
            blocking=max_wer is not None and match["wer"] > max_wer,
            time=match["edits"][0]["time"],
            action="Compare recognized edits with script before regenerating",
        )
    if max_missing is not None:
        for gap in match["omissions"]:
            if gap["count"] > max_missing:
                yield dict(
                    check="missing_words",
                    blocking=True,
                    **gap,
                    action="Check omitted words at the script boundary",
                )
    for phrase in match["required_phrases"]:
        if phrase["heard"] < phrase["expected"]:
            yield dict(
                check="required_phrase",
                blocking=True,
                **phrase,
                action="Check missing or altered phrase against script",
            )


def assess(a):
    transcript = a.script.read_text(encoding="utf-8") if a.script else a.transcript
    if transcript is not None and not tokens(transcript):
        raise ValueError("Provide a transcript with words")
    if a.dcn and transcript is None:
        raise ValueError("--dcn requires --script or --transcript")
    speech = transcript is not None or a.mos or a.speaker
    profile = ("speech" if speech else "mix") if a.profile == "auto" else a.profile
    if speech and profile != "speech":
        raise ValueError("Use the speech profile for speech checks")
    if profile == "speech" and not speech:
        raise ValueError("Select --transcript, --mos or --speaker for speech")
    if (
        a.max_wer is not None or a.max_missing_words is not None or a.require_phrase
    ) and transcript is None:
        raise ValueError("Script gates require --transcript or --script")
    if (a.speaker or a.max_duration_delta is not None) and not a.reference:
        raise ValueError("Comparison requires --reference")
    limits = dict(
        missing_words=a.max_missing_words,
        wer=a.max_wer,
        duration_delta=a.max_duration_delta,
    )
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in limits.values()):
        raise ValueError("Limits must be finite and nonnegative")
    mix = inspect_mix(a.path, a.seconds, a.max_mono_loss)
    checks = {"mix": mix}
    if a.glitches:
        from .glitches import inspect_glitches

        checks["glitches"] = inspect_glitches(a.path)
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

    if a.reference:
        ref = inspect_mix(a.reference, a.seconds, a.max_mono_loss)
        delta = mix["seconds"] - ref["seconds"]
        checks["duration_delta"] = delta
        if a.max_duration_delta is not None and abs(delta) > a.max_duration_delta:
            issues.append(
                dict(
                    check="duration_delta",
                    blocking=True,
                    action="Check render boundaries",
                )
            )
    if profile == "speech":
        if mix["seconds"] > 600 or (a.reference and ref["seconds"] > 600):
            raise ValueError("Split specialist inputs into clips of at most 10 minutes")
        y = models.audio(a.path)
        root = a.models.resolve()
        if transcript is not None:
            if a.dcn:
                from .dcn import review

                checks["dcn"] = review(a.dcn, y, transcript, a.require_phrase)
            match = align(
                transcript, models.words(root, y, a.language), a.require_phrase
            )
            checks["whisper"] = match
            issues.extend(script_issues(match, a.max_wer, a.max_missing_words))
        for name in a.mos:
            checks[name] = models.mos(root, name, y)
        if a.speaker:
            checks["speaker_cosine"] = float(
                models.embed(root, y) @ models.embed(root, models.audio(a.reference))
            )
    blocked = any(i["blocking"] for i in issues)
    gated = bool(a.fail_on or a.require_phrase) or any(
        v is not None for v in limits.values()
    )
    return dict(
        schema=1,
        profile=profile,
        verdict="retry" if blocked else "pass" if gated else "measured",
        checks=checks,
        issues=issues,
        limits=limits,
        fail_on=a.fail_on,
    )

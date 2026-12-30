"""Advisory sample-level evidence for short mono PCM16 speech clips."""

import sys
import wave
from array import array


def inspect_glitches(path):
    with wave.open(str(path), "rb") as f:
        rate, n = f.getframerate(), f.getnframes()
        if (
            f.getnchannels() != 1
            or f.getsampwidth() != 2
            or not 8000 <= rate <= 48000
            or not 0 < n <= 60 * rate
        ):
            raise ValueError(
                "Use a mono PCM16 speech clip up to 60 seconds at 8–48 kHz"
            )
        samples = array("h", f.readframes(n))
    if len(samples) != n:
        raise ValueError("Truncated audio")
    if sys.byteorder != "little":
        samples.byteswap()
    hits = []

    def add(kind, start, end):
        hits.append(dict(kind=kind, start=start / rate, end=end / rate))

    gap = None
    for i, v in enumerate(samples):
        if v == 0:
            if gap is None:
                gap = i
            continue
        if gap is not None:
            # Internal digital silence with an abrupt edge. Ignore padding.
            if (
                gap > 0
                and i - gap >= rate * 0.04
                and max(abs(samples[gap - 1]), abs(v)) >= 512
            ):
                add("digital_gap", gap, i)
            gap = None
        # Isolated spike above 75% of full scale, with similar neighbours.
        if abs(v) < 24576 or i == 0 or i == n - 1:
            continue
        left, right = samples[i - 1], samples[i + 1]
        if abs(left - right) < 6554 and min(abs(v - left), abs(v - right)) > 21299:
            flank = samples[max(0, i - 8) : i] + samples[i + 1 : i + 9]
            if max(map(abs, flank)) < abs(v) * 0.65:
                add("impulse", i, i + 1)

    # Find matching 20 ms anchors. Verify a whole adjacent duplicate before
    # reporting the second copy. Avoid matching steady DC and silence.
    raw = samples.tobytes()
    step = rate // 50
    skip = 0
    for i in range(0, n - step, step):
        if i < skip:
            continue
        anchor = samples[i : i + step]
        if max(anchor) - min(anchor) < 1024:
            continue
        j = raw.find(
            raw[2 * i : 2 * (i + step)], 2 * (i + 4 * step), 2 * (i + 41 * step)
        )
        if j < 0 or j % 2:
            continue
        size = j // 2 - i
        start = i
        while start and samples[start - 1] == samples[start + size - 1]:
            start -= 1
        if (
            start + 2 * size <= n
            and samples[start : start + size]
            == samples[start + size : start + 2 * size]
        ):
            add("exact_repeat", start + size, start + 2 * size)
            skip = start + 2 * size
    return sorted(hits, key=lambda h: h["start"])

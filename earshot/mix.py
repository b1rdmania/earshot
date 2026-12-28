"""Bounded-memory PCM checks on original channels, before any mono conversion."""

import array
import math
import sys
import wave


def samples(raw, width):
    if width == 3:
        return [
            int.from_bytes(raw[i : i + 3], "little", signed=True)
            for i in range(0, len(raw), 3)
        ]
    values = array.array("h" if width == 2 else "i", raw)
    if sys.byteorder == "big":
        values.byteswap()
    return values


def inspect_mix(path, window=5, max_mono_loss=12):
    """Return timestamped evidence. Findings are review flags, not mastering targets."""
    if not 0.1 <= window <= 60 or not math.isfinite(max_mono_loss) or max_mono_loss < 0:
        raise ValueError("Use a 0.1–60 s window and nonnegative mono loss threshold")
    windows = []
    with wave.open(str(path), "rb") as f:
        channels, width, rate, total = f.getparams()[:4]
        if (
            channels not in (1, 2)
            or width not in (2, 3, 4)
            or not 0 < rate <= 384000
            or not total
        ):
            raise ValueError(
                "Expected a nonempty mono or stereo 16/24/32-bit integer PCM WAV"
            )
        full = 1 << (width * 8 - 1)
        step = max(1, round(rate * window))
        for start in range(0, total, step):
            count = min(step, total - start)
            # Bound temporary memory even for 24-bit, high-rate masters.
            peak = rails = energy = mono = 0
            for offset in range(0, count, 65536):
                n = min(count - offset, 65536)
                raw = f.readframes(n)
                if len(raw) != n * channels * width:
                    raise ValueError("Truncated audio")
                data = samples(raw, width)
                peak = max(peak, abs(min(data)), max(data))
                rails += data.count(-full) + data.count(full - 1)
                energy += sum(x * x for x in data)
                if channels == 2:
                    mono += sum(
                        (left + right) ** 2
                        for left, right in zip(data[::2], data[1::2])
                    )
            flags = []
            if not peak:
                flags.append("silence")
            if rails:
                flags.append("full_scale")
            loss = None
            if channels == 2 and peak:
                # Loss in dB relative to the mean channel power.
                if mono:
                    loss = 10 * math.log10(2 * energy / mono)
                    if loss > max_mono_loss:
                        flags.append("mono_loss")
                else:
                    flags.append("mono_null")
            windows.append(
                dict(
                    start=start / rate,
                    end=(start + count) / rate,
                    peak_dbfs=20 * math.log10(peak / full) if peak else None,
                    rms_dbfs=10
                    * math.log10(energy / (full * full * (channels * count)))
                    if energy
                    else None,
                    rail_samples=rails,
                    mono_loss_db=loss,
                    flags=flags,
                )
            )
    return dict(
        sample_rate=rate,
        channels=channels,
        bits=width * 8,
        seconds=total / rate,
        max_mono_loss_db=max_mono_loss,
        flagged_windows=sum(bool(w["flags"]) for w in windows),
        windows=windows,
    )

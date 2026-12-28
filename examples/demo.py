"""Exercise Earshot on a calibration signal. No downloads or model required."""

import struct
import tempfile
import wave
from pathlib import Path
from earshot import inspect_mix

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "calibration.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", "NONE"))
        # Identical channels for 1 s, then invert the right channel for 1 s.
        for polarity in (1, -1):
            pattern = struct.pack(
                "<hhhh", 8192, 8192 * polarity, -8192, -8192 * polarity
            )
            f.writeframes(pattern * 24000)
    for row in inspect_mix(path, window=1)["windows"]:
        print(
            f"{row['start']:.1f}–{row['end']:.1f} s  {row['peak_dbfs']:.2f} dBFS  {', '.join(row['flags']) or 'ok'}"
        )

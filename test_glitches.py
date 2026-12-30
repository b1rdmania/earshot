import json
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from earshot.glitches import inspect_glitches


class GlitchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "clip.wav"
        rng = random.Random(118)
        self.audio = [rng.randint(1024, 6000) for _ in range(16000)]

    def write(self, data, channels=1):
        with wave.open(str(self.path), "wb") as f:
            f.setparams((channels, 2, 16000, 0, "NONE", "NONE"))
            f.writeframes(struct.pack(f"<{len(data)}h", *data))

    def test_clean_and_padding(self):
        self.write([0] * 2000 + self.audio + [0] * 2000)
        self.assertEqual(inspect_glitches(self.path), [])
        self.write([0] * 16000)
        self.assertEqual(inspect_glitches(self.path), [])

    def test_events_at_non_window_boundaries(self):
        x = self.audio
        x[173] = -30000
        x[901:2501] = [0] * 1600
        x[7311:7311] = x[4911:7311]
        self.write(x)
        self.assertEqual(
            inspect_glitches(self.path),
            [
                dict(kind="impulse", start=173 / 16000, end=174 / 16000),
                dict(kind="digital_gap", start=901 / 16000, end=2501 / 16000),
                dict(kind="exact_repeat", start=7311 / 16000, end=9711 / 16000),
            ],
        )

    def test_nearby_loud_samples_and_short_pause(self):
        self.audio[500:502] = [30500, 30500]
        self.audio[800:912] = [0] * 112
        self.write(self.audio)
        self.assertEqual(inspect_glitches(self.path), [])

    def test_stereo_and_truncated(self):
        self.write(self.audio, 2)
        with self.assertRaises(ValueError):
            inspect_glitches(self.path)
        self.write(self.audio)
        self.path.write_bytes(self.path.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            inspect_glitches(self.path)

    def test_advisory_and_opt_in_without_dependencies(self):
        self.audio[3200] = 30000
        self.write(self.audio)
        cmd = [sys.executable, "-S", "-m", "earshot", "evaluate", str(self.path)]
        self.assertNotIn("glitches", json.loads(subprocess.check_output(cmd))["checks"])
        result = json.loads(subprocess.check_output(cmd + ["--glitches"]))
        self.assertEqual(result["verdict"], "measured")
        self.assertEqual(result["checks"]["glitches"][0]["start"], 0.2)

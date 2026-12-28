import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from earshot import inspect_mix


class MixTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "test.wav"

    def write(self, values, width=2, channels=2):
        with wave.open(str(self.path), "wb") as f:
            f.setparams((channels, width, 48000, 0, "NONE", "NONE"))
            f.writeframes(
                b"".join(i.to_bytes(width, "little", signed=True) for i in values)
            )

    def test_pcm_depths(self):
        for width in (2, 3, 4):
            level = 1 << (width * 8 - 2)
            self.write([level, level, -level, -level], width)
            row = inspect_mix(self.path)["windows"][0]
            self.assertAlmostEqual(row["peak_dbfs"], -6.0206, places=4)
            self.assertEqual(row["mono_loss_db"], 0)
            self.assertEqual(row["flags"], [])

    def test_partial_and_silence(self):
        self.write([0, 0] * 4800 + [120, -120])
        rows = inspect_mix(self.path, window=0.1)["windows"]
        self.assertEqual(rows[0]["flags"], ["silence"])
        self.assertEqual(rows[1]["start"], 0.1)
        self.assertEqual(rows[1]["flags"], ["mono_null"])
        json.dumps(rows, allow_nan=False)

    def test_large_window(self):
        self.write([4000, 4000] * 70000, 3)
        row = inspect_mix(self.path)["windows"][0]
        self.assertAlmostEqual(row["rms_dbfs"], row["peak_dbfs"])
        self.assertEqual(row["mono_loss_db"], 0)

    def test_mono(self):
        self.write([-32768, 32767, 0], channels=1)
        r = inspect_mix(self.path)["windows"][0]
        self.assertEqual(r["rail_samples"], 2)
        self.assertIsNone(r["mono_loss_db"])

    def test_agent_exit(self):
        self.write([1000, -999])
        args = [sys.executable, "-m", "earshot", "mix", str(self.path)]
        for extra, expected in [([], 0), (["--fail-on", "mono_loss"], 1)]:
            r = subprocess.run(args + extra, capture_output=True, text=True)
            self.assertEqual(r.returncode, expected, r.stderr)
            self.assertEqual(json.loads(r.stdout)["flagged_windows"], 1)
        self.path.write_bytes(self.path.read_bytes()[:-1])
        self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)

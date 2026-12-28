import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from earshot.agent import align, music
from earshot.cli import parser, run
from earshot.specialists import weights


class AgentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "render.wav"
        self.ref = self.root / "ref.wav"
        for path, n in [(self.path, 16000), (self.ref, 8000)]:
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(bytes(n * 2))

    def check_run(self, code, verdict, *args):
        parsed = parser().parse_args(["evaluate", str(self.path), *map(str, args)])
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(run(parsed), code)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["verdict"], verdict)
        return data

    def test_policy(self):
        self.check_run(0, "measured")
        self.check_run(0, "pass", "--fail-on", "mono_null")
        r = self.check_run(1, "retry", "--fail-on", "silence")
        self.assertEqual(r["issues"][0]["time"], 0)
        self.check_run(
            1, "retry", "--reference", self.ref, "--max-duration-delta", 0.49
        )
        self.check_run(0, "pass", "--reference", self.ref, "--max-duration-delta", 0.5)

    def test_invalid(self):
        for args in [
            ("--max-wer", 0),
            ("--speaker",),
            ("--max-bpm-delta", 1),
            ("--profile", "speech"),
            ("--profile", "music", "--transcript", "hello"),
            ("--max-duration-delta", "nan", "--reference", self.ref),
        ]:
            self.check_run(2, "error", *args)
        self.check_run(2, "error", "--models", self.root, "--mos", "utmos")

    def test_no_implicit_fetch(self):
        with patch("earshot.specialists.urlopen") as fetch:
            with self.assertRaises(ValueError):
                weights(self.root, "dns")
            (self.root / "dns.onnx").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                weights(self.root, "dns")
            fetch.assert_not_called()

    @patch("earshot.agent.models.audio", return_value=[])
    @patch("earshot.agent.music", return_value={"bpm": None})
    def test_unknown_tempo_blocks_requested_gate(self, *_):
        self.check_run(1, "retry", "--reference", self.ref, "--max-bpm-delta", 3)

    @unittest.skipUnless(find_spec("rapidfuzz"), "speech extra")
    @patch("earshot.agent.models.audio", return_value=[])
    @patch(
        "earshot.agent.models.words", return_value=[("It's", 0, 0.2), ("two", 0.3, 0.6)]
    )
    def test_transcript(self, *_):
        data = self.check_run(
            1, "retry", "--transcript", "IT’S three.", "--max-wer", 0.49
        )
        self.assertEqual(data["issues"][-1]["time"], 0.3)
        self.assertEqual(data["checks"]["whisper"]["wer"], 0.5)
        self.assertEqual(align("words missing", [])["wer"], 1)
        script = self.root / "line.txt"
        script.write_text("it's two")
        self.check_run(0, "pass", "--script", script, "--max-wer", 0)
        self.check_run(0, "pass", "--transcript", "it's two", "--max-wer", 0)

    @unittest.skipUnless(find_spec("librosa"), "music extra")
    def test_beat(self):
        import numpy as np

        y = np.zeros(160000, dtype="float32")
        y[::8000] = 1
        self.assertAlmostEqual(music(y)["bpm"], 120, delta=3)
        self.assertIsNone(music(y * 0)["key"])

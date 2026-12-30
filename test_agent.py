import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from earshot.agent import align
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

    def test_retired_options_are_rejected(self):
        for args in [
            ["evaluate", "voice.wav", "--profile", "music"],
            ["evaluate", "voice.wav", "--instruments"],
            ["evaluate", "voice.wav", "--max-bpm-delta", "3"],
            ["listen", "voice.wav", "--suite", "instruments"],
            ["listen", "voice.wav", "--suite", "music"],
            ["setup-models", "yamnet"],
        ]:
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                parser().parse_args(args)
            self.assertEqual(error.exception.code, 2)

    def test_invalid(self):
        for args in [
            ("--max-wer", 0),
            ("--dcn", self.root),
            ("--speaker",),
            ("--profile", "speech"),
            ("--profile", "mix", "--transcript", "hello"),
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

    @unittest.skipUnless(find_spec("rapidfuzz"), "speech extra")
    def test_deletion_spans(self):
        match = align("one two three four five six", [("three", 1, 2), ("five", 3, 4)])
        self.assertEqual(match["longest_omission"], 2)
        self.assertEqual(
            [(s["text"], s["time"]) for s in match["omissions"]],
            [("one two", 1), ("four", 3), ("six", 4)],
        )
        self.assertIsNone(align("missing", [])["omissions"][0]["time"])
        self.assertEqual(
            align("a b", [("a", 0, 1), ("z", 1, 2)])["longest_omission"], 0
        )

    @unittest.skipUnless(find_spec("rapidfuzz"), "speech extra")
    @patch("earshot.agent.models.audio", return_value=[])
    @patch(
        "earshot.agent.models.words", return_value=[("go", 0, 0.2), ("now", 0.5, 0.7)]
    )
    def test_script_gates(self, *_):
        script = ["--transcript", "Go all the way now", "--max-wer", "0.8"]
        self.check_run(0, "pass", *script)
        r = self.check_run(1, "retry", *script, "--max-missing-words", 2)
        self.assertEqual(r["issues"][-1]["text"], "all the way")
        self.check_run(0, "pass", *script, "--max-missing-words", 3)
        r = self.check_run(
            1, "retry", "--transcript", "Go now. Go now.", "--require-phrase", "GO now"
        )
        self.assertEqual(r["issues"][-1]["expected"], 2)
        self.check_run(
            1, "retry", "--transcript", "go later", "--require-phrase", "later"
        )
        self.check_run(
            0,
            "pass",
            "--transcript",
            "go now",
            "--require-phrase",
            "Go",
            "--require-phrase",
            "NOW!",
        )
        self.check_run(2, "error", *script, "--require-phrase", "absent")
        self.check_run(2, "error", "--require-phrase", "go")
        self.check_run(2, "error", *script, "--max-missing-words", -1)

    @unittest.skipUnless(find_spec("rapidfuzz"), "speech extra")
    @patch("earshot.agent.models.audio", return_value=[])
    @patch("earshot.agent.models.words", return_value=[("hello", 0, 0.2)])
    @patch("earshot.dcn.review")
    def test_advisory_dcn(self, review, *_):
        self.check_run(0, "pass", "--transcript", "hello", "--max-wer", 0)
        review.assert_not_called()
        for answer, script, code, verdict in [
            ("no", "hello", 0, "pass"),
            ("yes", "bye", 1, "retry"),
        ]:
            review.return_value = {"script": {"answer": answer}}
            result = self.check_run(
                code,
                verdict,
                "--transcript",
                script,
                "--require-phrase",
                script,
                "--dcn",
                self.root,
            )
            review.assert_called_with(self.root, [], script, [script])
            self.assertEqual(result["checks"]["dcn"], review.return_value)

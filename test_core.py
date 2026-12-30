import base64
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

import earshot
from earshot.batch import benchmark, compare, export
from earshot.cli import stream
from earshot.studio import analyze


def fake(path, *, question, candidate_labels, reference_path, ordinal):
    return [
        dict(label=label, score=float(i == 0))
        for i, label in enumerate(candidate_labels)
    ]


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.clip = self.folder / "clip.wav"
        with wave.open(str(self.clip), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            f.writeframes(bytes(32000))

    def test_additional_questions(self):
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from earshot.cli import parser, run

        args = parser().parse_args(
            [
                "listen",
                str(self.clip),
                "--suite",
                "activity",
                "--question",
                "Primary?",
                "--also",
                "prosody",
                "quality",
                "--order",
                "fixed",
            ]
        )
        output = io.StringIO()
        with patch("earshot.core.engine", return_value=fake), redirect_stdout(output):
            run(args)
        result = json.loads(output.getvalue())
        self.assertEqual(list(result), ["activity", "prosody", "quality"])
        self.assertEqual(result["activity"]["question"], "Primary?")
        self.assertEqual(result["prosody"]["question"], earshot.SUITES["prosody"][0])
        self.assertEqual(len(result["prosody"]["runs"]), 1)
        args.also = ["activity"]
        with self.assertRaises(ValueError):
            run(args)

    def test_signal(self):
        stats = earshot.inspect_audio(self.clip)
        self.assertTrue(stats["silent"])
        self.assertIsNone(stats["peak_dbfs"])
        self.assertEqual(stats["seconds"], 1)
        self.assertEqual(stats["rail_samples"], 0)
        self.clip.write_bytes(self.clip.read_bytes()[:-2])
        with self.assertRaises(ValueError):
            earshot.inspect_audio(self.clip)

    def test_studio(self):
        body = dict(
            suite="signal", clip=base64.b64encode(self.clip.read_bytes()).decode()
        )
        self.assertTrue(analyze(body)["signal"]["silent"])
        with self.assertRaises(ValueError):
            analyze(dict(body, clip="***"))

    def test_windows(self):
        data = io.BytesIO(bytes(72000))
        chunks = list(stream(data, 1, "signal"))
        self.assertEqual([c["start"] for c in chunks], [0, 1])

    def test_balanced(self):
        for n in range(2, 7):
            choices = list("abcdef"[:n])
            r = earshot.listen(
                self.clip, "What is audible in audio_0?", choices, backend=fake
            )
            self.assertIsNone(r.pick)
            self.assertAlmostEqual(r.entropy, 1)
            self.assertEqual(r.swing, 1)
            self.assertEqual(len(r.runs), 6 if n == 3 else n)
        with self.assertRaises(ValueError):
            earshot.listen(self.clip, "?", choices, backend=fake, order="all")

    def test_ordinal(self):
        r = earshot.listen(self.clip, suite="quality", backend=fake)
        self.assertEqual(r.expected_rating, 1)
        self.assertEqual(len(r.runs), 1)

    def test_speaker(self):
        with self.assertRaises(ValueError):
            earshot.listen(self.clip, suite="speaker", backend=fake)
        r = earshot.listen(
            self.clip, suite="speaker", reference=self.clip, backend=fake
        )
        self.assertEqual(r.reference_sha256, r.signal["sha256"])

    def test_compare(self):
        data = benchmark(self.folder, "quality", backend=fake)
        before = json.loads(json.dumps(data))
        before["clips"]["clip.wav"]["expected_rating"] = 1.5
        diff = compare(before, data, tolerance=0.49)
        self.assertEqual(diff["regressions"], 1)
        self.assertEqual(compare(before, data, tolerance=0.5)["regressions"], 0)
        self.assertEqual(diff["mean_delta"], -0.5)
        export(diff, self.folder)
        self.assertTrue((self.folder / "report.html").exists())
        before["clips"]["clip.wav"]["question"] = "Different question"
        with self.assertRaises(ValueError):
            compare(before, data)
        before["clips"].clear()
        with self.assertRaises(ValueError):
            compare(before, data)

    def test_malformed_scores(self):
        with self.assertRaises(ValueError):
            earshot.listen(self.clip, suite="classify", backend=lambda *a, **k: [])
        with self.assertRaises(ValueError):
            earshot.listen(self.clip, "?", ["A", "a"], backend=fake)

    def test_report_escapes_names(self):
        self.clip.rename(self.folder / "=test&.wav")
        export(benchmark(self.folder, "signal"), self.folder)
        self.assertIn("=test&amp;", (self.folder / "report.html").read_text())
        self.assertIn("'=test&", (self.folder / "summary.csv").read_text())

    def test_single_order_is_untested(self):
        r = earshot.listen(self.clip, suite="activity", order="fixed", backend=fake)
        self.assertIsNone(r.stable)
        self.assertIsNone(r.swing)

    def test_tied_orders(self):
        def tied(path, **opts):
            return [dict(label=k, score=0.5) for k in opts["candidate_labels"]]

        r = earshot.listen(self.clip, suite="activity", backend=tied)
        self.assertIsNone(r.pick)
        self.assertFalse(r.stable)
        self.assertTrue(all(x["pick"] is None for x in r.runs))

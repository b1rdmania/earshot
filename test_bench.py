import tempfile
import unittest
import wave
from pathlib import Path

from earshot.bench import build, predict, trials
from earshot.compare import compare
from earshot.metrics import metrics
from earshot.report import publish


def first(path, question, candidate_labels, **kwargs):
    return [dict(label=w, score=p) for w, p in zip(candidate_labels, [0.7, 0.2, 0.1])]


class BenchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "input"
        self.out = Path(tmp.name) / "reports"
        self.pairs = ["pack/back"]
        for voice in ("Control", "Trial"):
            (self.folder / voice).mkdir(parents=True)
            for word in ("pack", "back"):
                with wave.open(str(self.folder / voice / (word + ".wav")), "wb") as f:
                    f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                    f.writeframes(bytes(3200))
        self.rows = list(trials(self.folder, self.pairs))

    def test_sheet(self):
        build(self.folder, self.pairs, self.out)
        page = (self.out / "Listen.html").read_text()
        self.assertNotIn("/*DATA*/", page)
        self.assertEqual(page.count('"sha256"'), 4)

    def test_order_bias(self):
        for row in self.rows:
            row["jev"] = predict(row, first, self.folder)
            row["metrics"] = metrics(row)
            m = row["metrics"]
            self.assertAlmostEqual(m["target_p"], 1 / 3)
            self.assertAlmostEqual(m["entropy"], 1)
            self.assertAlmostEqual(m["swing"], 0.6)
            self.assertEqual(m["pick"], "tie")
            self.assertFalse(m["stable"])
        publish(self.rows, self.out)
        self.assertTrue((self.out / "Probabilities.html").is_file())
        votes = [dict(r, heard=r["target"]) for r in self.rows]
        report = dict(trials=self.rows)
        self.assertEqual(
            compare(votes, report),
            dict(agreement=0, intended_word=0, order_changes=4, total=4),
        )
        votes[0]["sha256"] = "different"
        with self.assertRaises(ValueError):
            compare(votes, report)

    def test_label_alignment(self):
        def fixed(path, question, candidate_labels, **kwargs):
            return [
                dict(label=w, score=0.8 if w == "pack" else 0.1)
                for w in candidate_labels
            ]

        row = self.rows[0]
        row["jev"] = predict(row, fixed, self.folder)
        m = metrics(row)
        self.assertAlmostEqual(m["margin"], 0.7)
        self.assertTrue(m["stable"])
        self.assertEqual(m["swing"], 0)
        row["jev"].pop()
        with self.assertRaises(ValueError):
            metrics(row)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            predict(self.rows[0], lambda *a, **k: [], self.folder)
        for pair in ("../back", "pack/pack", "pack/unclear", "pack"):
            with self.assertRaises(ValueError):
                list(trials(self.folder, [pair]))

    def test_repeat_word_is_rejected_before_inference(self):
        from earshot.batch import intelligibility

        with self.assertRaises(ValueError):
            intelligibility(self.folder, ["pack/pack"])

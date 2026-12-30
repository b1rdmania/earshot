import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from earshot import earshot2 as model
from tools.v2 import data


class SplitTests(unittest.TestCase):
    def test_synthetic_split_has_no_shared_lines_or_audio(self):
        groups = [
            [{"group": i, "ids": [10 * i + j]} for j in range(10)] for i in range(2000)
        ]
        train, test = groups[:1600], groups[1600:]
        data.check_split(train, test)
        for change in ({"group": 0}, {"ids": [1]}):
            with (
                patch.dict(test[0][0], change),
                self.assertRaisesRegex(ValueError, "Overlap"),
            ):
                data.check_split(train, test)

    def test_overlap_drops_entire_utterance(self):
        def row(group, key, text):
            return {"group": group, "ids": [key], "text": text}

        held = [row("test", "test_audio", "test_script")]
        candidates = [
            row("a", "x", "test_script"),
            row("a", "y", "other"),
            row("b", "test_audio", "different"),
            row("c", "z", None),
        ]
        with (
            patch.object(data, "test_rows", return_value=held),
            patch.object(data, "read", side_effect=[candidates, []]),
        ):
            self.assertEqual(list(data.training_groups(None)), [[candidates[-1]]])

    def test_matched_subset_is_independent_of_order_and_votes(self):
        rows = [
            {"group": lang + str(i), "lang": lang}
            for lang in ["x", "y"]
            for i in range(20)
        ]
        self.assertEqual(data.balanced(rows), data.balanced(reversed(rows)))
        self.assertEqual(len(data.balanced(rows)), 12)


@unittest.skipUnless(find_spec("numpy"), "NumPy required")
class RankTests(unittest.TestCase):
    def test_features(self):
        import numpy as np

        noise = np.random.default_rng(12).normal(size=32000).astype("f")
        x = model.features(noise)
        self.assertEqual(x.shape, (624,))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x, model.features(noise * 0.5))
        for invalid in (noise[:20], noise * 0, np.full(16000, np.nan), noise[:, None]):
            with self.assertRaises(ValueError):
                model.features(invalid)

    def test_relative_order_and_abstention(self):
        import numpy as np

        def scores(_, x):
            return x[:, 0]

        with (
            patch(
                "earshot.specialists.audio",
                side_effect=lambda path: np.array([float(path)]),
            ),
            patch.object(model, "features", side_effect=lambda x: x),
            patch.object(model, "predict", side_effect=scores),
        ):
            for paths in [["1", "2"], ["2", "1"]]:
                result = model.compare(paths, {"task": "urgent"})
                self.assertEqual(result["preference"], "2")
                self.assertTrue(result["advisory"])
                self.assertEqual(result["gap"], 1)
            self.assertIsNone(
                model.compare(["1", "1.1"], {"task": "somos"})["preference"]
            )
            self.assertIsNone(
                model.compare(["1", "1"], {"task": "somos"})["preference"]
            )
            with self.assertRaises(ValueError):
                model.compare(["1"], None)

    def test_nonpositive_scale(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.npz"
            np.savez(
                path,
                task="urgent",
                center=np.zeros(624, "f"),
                scale=np.zeros(624, "f"),
                a=np.zeros((624, 96), "f"),
                a_bias=np.zeros(96, "f"),
                b=np.zeros((96, 32), "f"),
                b_bias=np.zeros(32, "f"),
                c=np.zeros((32, 1), "f"),
            )
            with self.assertRaisesRegex(ValueError, "scale"):
                model.load_weights(path)

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from earshot import dcn


class ListenerTests(unittest.TestCase):
    def test_prompts(self):
        self.assertEqual(
            dcn.questions("Go\n home", ["home", "go home"]),
            [
                'Does the speech match this transcript exactly: "Go home."?',
                'Was the word "home" said?',
                'Was the phrase "go home" said?',
            ],
        )
        for phrase in ["", "<|audio|>", "x" * 201]:
            with self.assertRaises(ValueError):
                dcn.questions("hello", [phrase])

    def test_order(self):
        self.assertEqual(dcn.ORDERS, (("Yes.", "No."), ("No.", "Yes.")))
        for pair, expected in [
            ([0.6, 0.8], "yes"),
            ([0.2, 0.1], "no"),
            ([0.99, 0.4], "unclear"),
            ([0.5, 0.7], "unclear"),
        ]:
            result = dcn.summarize(pair)
            self.assertEqual(result["answer"], expected)
            self.assertEqual(result["yes_by_order"], pair)
        for scores in [[0.7], [float("nan"), 0.3], [1.1, 0.4]]:
            with self.assertRaises(ValueError):
                dcn.summarize(scores)

    def test_verify(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(dcn, "FILES", ["config"]),
            patch.object(dcn, "BUNDLE", hashlib.sha256(b"ok").hexdigest()),
            patch.object(dcn, "SHA", hashlib.sha256(b"model").hexdigest()),
        ):
            root = Path(folder)
            (root / "model").mkdir()
            weights = root / "model/model.safetensors"
            weights.write_bytes(b"model")
            config = root / "config"
            config.write_bytes(b"ok")
            dcn.verify(root)
            weights.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                dcn.verify(root)
            config.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "configuration"):
                dcn.verify(root)

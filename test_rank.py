import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from earshot.cli import parser, run
from earshot.rank import BUNDLED, bundled, rank, summary


class RankingTests(unittest.TestCase):
    def test_installed_assets(self):
        for name in BUNDLED:
            self.assertTrue(bundled(name).is_file())

    def test_rejects_tampering(self):
        with (
            patch.object(Path, "read_bytes", return_value=b"changed"),
            self.assertRaisesRegex(ValueError, "Checksum"),
        ):
            bundled("naturalness")

    def test_missing_take(self):
        with self.assertRaisesRegex(ValueError, "two recordings"):
            rank(["one.wav"])

    @unittest.skipUnless(
        all(find_spec(x) for x in ("numpy", "soundfile", "soxr")),
        "ranking dependencies",
    )
    def test_installed_rank_and_ballot_defaults(self):
        import hashlib

        import numpy as np

        from earshot.earshot2 import load_weights
        from earshot.earshot3 import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "one.wav", root / "two.wav"]
            takes = []
            for i, path in enumerate(paths):
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                    y = np.random.default_rng(i).normal(0, 1000, 16000).astype("<i2")
                    out.writeframes(y.tobytes())
                takes.append(
                    {
                        "file": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "seed": i,
                    }
                )
            result = rank([paths[0], paths[0]])
            self.assertIsNone(result["preference"])
            self.assertIn("Too close", summary(result))
            with redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(
                    run(parser().parse_args(["rank", "--json", *map(str, paths)])), 0
                )
            self.assertEqual(
                json.loads(buf.getvalue())["ranking"], rank(paths[::-1])["ranking"]
            )
            self.assertEqual(load_weights(bundled("naturalness"))["task"], "somos")
            with self.assertRaises(ValueError):
                rank(paths, weights=bundled("seed-study"))
            control = {
                "script": "demo",
                "voice": 0,
                "language": "en",
                "checkpoint": "b" * 64,
                "config": "c" * 64,
                "settings": {
                    "threads": 1,
                    "runtime": "test",
                    "provider": "cpu",
                    "phones": [1],
                    "rate": 16000,
                    "format": "PCM_16",
                    "scales": [1],
                },
            }
            (root / "groups.json").write_text(
                json.dumps([{"control": control, "takes": takes}])
            )
            with (
                patch("sys.argv", ["earshot3", "score", tmp]),
                redirect_stdout(io.StringIO()) as buf,
            ):
                main()
            report = json.loads(buf.getvalue())
            self.assertEqual(
                [m["task"] for m in report["models"]], ["somos-residual", "somos"]
            )
            self.assertTrue(all(m["agreement"] is None for m in report["models"]))

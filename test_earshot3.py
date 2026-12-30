import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path

from earshot.earshot3 import audit, collect, prepare, schedule


class SeedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        controls = {
            "language": "en",
            "script": "Test line",
            "voice": 0,
            "checkpoint": "a" * 64,
            "config": "b" * 64,
            "settings": {
                "threads": 1,
                "phones": [1],
                "runtime": "example",
                "provider": "cpu",
                "scales": [1],
                "format": "PCM_16",
                "rate": 16000,
            },
        }
        takes = []
        for i in range(3):
            p = self.root / f"{i}.wav"
            with wave.open(str(p), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(bytes([0, i + 1]) * 9000)
            takes.append(
                {
                    "file": p.name,
                    "seed": i,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
            )
        self.group = {"control": controls, "takes": takes}
        self.manifest = self.root / "groups.json"
        self.manifest.write_text(json.dumps([self.group]))

    def test_controls(self):
        for change in [
            {"voice": 2},
            {"seed": 0},
            {"file": "../voice.wav"},
            {"sha256": "c" * 64},
        ]:
            group = json.loads(self.manifest.read_text())[0]
            group["takes"][1].update(change)
            self.manifest.write_text(json.dumps([group]))
            with self.assertRaises(ValueError):
                audit(self.root)
            self.manifest.write_text(json.dumps([self.group]))

    def test_packs(self):
        packs = schedule(audit(self.root))
        self.assertEqual(prepare(self.root, packs), {"packs": 3, "comparisons": 3})
        pairs = set()
        for name, batch in packs.items():
            text = (self.root / "packs" / (name + ".html")).read_text()
            self.assertNotIn("0.wav", text)
            self.assertNotIn("PACK_DATA", text)
            pairs.add(frozenset(t["seed"] for t in batch[0]))
        self.assertEqual(len(pairs), 3)

    def test_blind_ballots(self):
        packs = schedule(audit(self.root))
        name = next(iter(packs))
        a, b = (t["sha256"] for t in packs[name][0])

        def vote(i, choice, left, right):
            file = self.root / f"vote{i}.json"
            file.write_text(
                json.dumps(
                    {
                        "session": str(i) * 32,
                        "pack": name,
                        "votes": [{"a": left, "b": right, "choice": choice}],
                    }
                )
            )
            return file

        first = vote(1, "a", a, b)
        files = [first, vote(2, "b", b, a), vote(3, "tie", a, b)]
        self.assertEqual(collect(packs, files)[frozenset((a, b))], [a, a, None])
        for invalid in [first, vote(4, "bad", a, b), vote(5, "a", a, a)]:
            with self.assertRaises(ValueError):
                collect(packs, [first, invalid])

    def test_queue_avoids_already_rated_pairs(self):
        from earshot.earshot3 import prioritize

        packs = schedule(audit(self.root))
        models = [
            {"relative_scores": {"0.wav": 1, "1.wav": 2, "2.wav": 3}},
            {"relative_scores": {"0.wav": 2, "1.wav": 1, "2.wav": 3}},
        ]
        top = prioritize(packs, models, {})[0]
        self.assertEqual(top["disagreements"], 1)
        key = frozenset(t["sha256"] for t in packs[top["pack"]][0])
        self.assertNotEqual(
            prioritize(packs, models, {key: [None]})[0]["pack"], top["pack"]
        )

    def test_script_numbers(self):
        from tools.v3.check_scripts import matches

        self.assertTrue(matches("en veinte minutos", "en 20 minutos", "es"))
        self.assertFalse(matches("the train leaves", "the train leads", "en"))

    def test_same_model_proxy(self):
        from tools.v3.train import matched

        rows = [
            {"model": "a", "system": "1", "score": 4},
            {"model": "b", "system": "2", "score": 2},
            {"model": "a", "system": "3", "score": 3},
        ]
        groups = list(matched([rows], {"1": 3.5, "2": 1, "3": 3.25}))
        self.assertEqual([[r["score"] for r in g] for g in groups], [[0.5, -0.25]])

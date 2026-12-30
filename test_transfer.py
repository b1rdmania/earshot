import unittest

from tools.score_transfer import correlations, votes


class TransferTests(unittest.TestCase):
    def test_mixed_votes_preserve_counts_and_omit_ties(self):
        row = {
            "sentence_id": "x",
            "sha256_a": "a",
            "sha256_b": "b",
            "votes_a": 1,
            "votes_b": 2,
            "votes_tie": 4,
            "tiny_four_order_pick": "A",
            "full_four_order_pick": "B",
        }
        results = votes(
            [row, dict(row, sha256_a="missing")], [{"a": 1, "b": 2}, {"a": 2, "b": 1}]
        )
        self.assertEqual(
            results["x"], [[0, 1, 1, 0, 0], [1, 0, 0, 1, 1], [1, 0, 0, 1, 1]]
        )

    def test_between_voice_differences_can_hide_inverted_rankings(self):
        overall, within, by_voice = correlations(
            {"low": [(1, 2), (2, 1)], "high": [(4, 5), (5, 4)]}
        )
        self.assertGreater(overall, 0.7)
        self.assertAlmostEqual(within, -1.0)
        self.assertEqual(by_voice, {"low": -1.0, "high": -1.0})

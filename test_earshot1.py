import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from earshot import earshot1
from earshot.dcn import require_offline


class OfflineTests(unittest.TestCase):
    def test_abort_without_network_denial(self):
        with patch("socket.socket") as sock:
            sock.return_value.__enter__.return_value.connect_ex.return_value = 0
            with self.assertRaises(RuntimeError):
                require_offline()


@unittest.skipUnless(find_spec("numpy"), "needs NumPy")
class HeadTests(unittest.TestCase):
    def test_fit_matches_primal_ridge(self):
        import numpy as np

        from tools.train_earshot1 import fit

        x = np.array([[0.0, 1, 4], [1, 2, 4], [2, 1, 4], [4, 3, 4]])
        y = np.array([1.0, 2, 3, 4])
        z = (x - x.mean(0)) / x.std(0).clip(min=1e-5)
        expected = (
            z @ np.linalg.solve(z.T @ z + 0.2 * 3 * np.eye(3), z.T @ (y - y.mean()))
            + y.mean()
        )
        head = fit(x, y)
        np.testing.assert_allclose([earshot1.score(head, a) for a in x], expected)

    def test_format(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npz"
            for bad in (np.ones(12), np.full(2048, np.nan)):
                np.savez(path, weight=bad, bias=2.0, format="earshot1-ljs-v1")
                with self.assertRaises(ValueError):
                    earshot1.load_head(path)
            np.savez(path, weight=np.zeros(2048), bias=3.5, format="earshot1-ljs-v1")
            self.assertEqual(
                earshot1.score(earshot1.load_head(path), np.ones(2048)), 3.5
            )

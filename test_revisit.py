import tempfile
from pathlib import Path
import unittest

import numpy as np

from choices import examples, evaluate
from reduce import WIDTH, select
from score import compare, speed


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "input"

    def test_masks(self):
        rng = np.random.default_rng(3)
        scores = rng.random(WIDTH)
        for k in (1, 2, 4, 6, 8):
            idx = select(scores, k, "channels")
            self.assertEqual(len(idx), WIDTH - 256*k)
            self.assertTrue(np.all(np.diff(idx) > 0))
            np.testing.assert_array_equal(idx, np.sort(np.argsort(scores)[k*256:]))
            blocks = select(scores, k, "blocks").reshape(-1, 256)
            self.assertTrue((blocks[:, 0] % 256 == 0).all())
            self.assertTrue((np.diff(blocks, axis=1) == 1).all())
        for invalid in (-1, 0, 32):
            with self.assertRaises(ValueError):
                select(scores, invalid, "blocks")

    def test_choice_balance(self):
        keys = np.array([i for _, i in examples()])
        np.testing.assert_array_equal(np.bincount(keys), [16]*4)
        np.savetxt(self.path, np.eye(4)[keys])
        self.assertEqual(evaluate(self.path)["both"], 32)

    def test_logits(self):
        self.path.write_bytes(np.array([2, 3, 0, 1, 0], "<i4").tobytes() +
                              np.zeros((2, 2), "<f4").tobytes())
        r = compare(self.path, self.path)
        self.assertAlmostEqual(r["perplexity"], 2)
        self.assertEqual(r["kl"], 0)
        self.assertEqual(r["tokens"], 2)
        other = self.path.with_suffix(".other")
        other.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            compare(self.path, other)

    def test_pool(self):
        self.path.write_text("4 96 1\n6 96 3\n")
        self.assertEqual(speed([self.path])["pooled"], 48)


if __name__ == "__main__":
    unittest.main()

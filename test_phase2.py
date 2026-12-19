import tempfile
from pathlib import Path
import unittest

import numpy as np

from phase2 import allocate, keep_mask, moments, screen_masks
from reduce import LAYERS, WIDTH


class InterventionTests(unittest.TestCase):
    def test_perturb_one_layer_only(self):
        keep = np.tile(np.arange(512, WIDTH), (LAYERS, 1))
        masks = screen_masks(keep)
        np.testing.assert_array_equal(masks[0], 1)
        np.testing.assert_array_equal(WIDTH - masks[1:].sum(axis=2), np.eye(LAYERS) * 512)
        self.assertTrue((masks[:, :, 512:] == 1).all())

    def test_adaptive_budget_and_protected_layer(self):
        scores = np.tile(np.arange(1, WIDTH + 1), (LAYERS, 1))
        kl = np.ones(LAYERS)
        kl[0] = 100
        for blocks in (2, 6):
            plan = allocate(scores, kl, blocks)
            self.assertEqual(plan[0], 0)
            self.assertEqual(plan.sum(), LAYERS * blocks)
            self.assertLessEqual(plan.max(), blocks * 2)
            mask = keep_mask(scores, plan)
            np.testing.assert_array_equal(mask.sum(axis=1), WIDTH - 256 * plan)
            self.assertTrue((mask[:, -1] == 1).all())

    def test_moments_and_truncation(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "trace"
            with trace.open("wb") as stream:
                for i in range(LAYERS):
                    np.array([i, 2], dtype="<i4").tofile(stream)
                    np.full((2, WIDTH), i + 1, dtype="<f4").tofile(stream)
            mean, energy, n = moments(trace)
            self.assertEqual(n, 2)
            np.testing.assert_array_equal(energy, 2 * mean**2)
            np.testing.assert_array_equal(mean[:, 0], np.arange(1, LAYERS + 1))
            with trace.open("ab") as stream:
                np.array([0, 1], dtype="<i4").tofile(stream)
            with self.assertRaises(ValueError):
                moments(trace)


if __name__ == "__main__":
    unittest.main()

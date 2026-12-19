import unittest
import numpy as np

from abstention import cases
from chat_eval import grade
from depth import optimize, screen
from reduce import WIDTH, LAYERS


class Phase3Tests(unittest.TestCase):
    def setUp(self):
        self.scores = np.tile(np.arange(1, WIDTH+1, dtype=float), (LAYERS, 1))

    def test_depths(self):
        for k in (2, 6, 10):
            masks = screen(self.scores, k)
            self.assertTrue(masks[0].all())
            np.testing.assert_array_equal(WIDTH-masks[1:].sum(axis=2), np.eye(LAYERS)*256*k)

    def test_exact_budget(self):
        observed = np.tile([0.2, 0.3, 0.8], (LAYERS, 1))
        observed[0] *= 1000
        plan = optimize(self.scores, observed)
        self.assertEqual(sum(plan), 200)
        self.assertTrue(((plan >= 0) & (plan <= 10)).all())
        self.assertEqual(plan[0], 0)
        with self.assertRaises(ValueError):
            optimize(self.scores, observed, 6)
        observed[0, 0] = np.nan
        with self.assertRaises(ValueError):
            optimize(self.scores, observed)

    def test_answer_format(self):
        self.assertTrue(grade(" Autumn. ", "fall,autumn"))
        self.assertFalse(grade("Not autumn", "fall,autumn"))
        self.assertFalse(grade("spring or autumn", "fall,autumn"))
        self.assertFalse(grade("112", "12"))

    def test_context_pairs(self):
        rows = list(cases())
        self.assertEqual(len(rows), 24)
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertNotEqual(first[1], second[1])
            self.assertEqual(first[0].split("Question:")[-1], second[0].split("Question:")[-1])
            self.assertEqual([row[2] for row in (first, second) if not row[1]], ["unknown"])


if __name__ == "__main__":
    unittest.main()

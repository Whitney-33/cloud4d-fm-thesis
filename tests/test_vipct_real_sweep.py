"""Check the original units and operation order of the shared four-column cache."""
import unittest

import numpy as np

from stage2_3dgs_fm_v2.scripts.vipct_real_sweep import FLOORS, average_columns
from stage2_3dgs_fm_v2.scripts.vipct_thresholds import MAIN_CUTOFF, stem


class FourColumnTests(unittest.TestCase):
    def test_threshold_before_mean_and_strict_boundary(self):
        raw = np.array([[[.16, .15], [.14, .15], [0., .15], [-.1, .15]]], dtype=np.float32)
        original = raw.copy()
        # One surviving neighbour gives 0.04 g/m³, even though the cutoff is 0.15.
        np.testing.assert_allclose(average_columns(raw, .15), [[.00004, 0.]], rtol=1e-6)
        np.testing.assert_allclose(average_columns(raw, 0.), [[.000075, .00015]], rtol=1e-6)
        np.testing.assert_array_equal(raw, original)

    def test_six_distinct_outputs_and_monotonicity(self):
        self.assertEqual(FLOORS, (0., .05, .075, .10, .15, .20))
        self.assertEqual(len(set(map(stem, FLOORS))), 6)
        self.assertEqual(stem(MAIN_CUTOFF), 'vipct_0.15')
        raw = np.random.default_rng(4).uniform(-.1, .4, size=(3, 4, 160)).astype(np.float32)
        outputs = np.stack([average_columns(raw, t) for t in FLOORS])
        self.assertEqual(outputs.shape, (6, 3, 160))
        self.assertTrue(np.all(outputs >= 0))
        self.assertTrue(np.all(np.diff(outputs, axis=0) <= 0))


if __name__ == '__main__':
    unittest.main()

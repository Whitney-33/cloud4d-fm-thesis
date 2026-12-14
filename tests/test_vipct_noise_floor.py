"""Regression checks for validation-only cutoff selection and tie handling."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vipct_baseline import choose_noise_floor


class NoiseFloorTests(unittest.TestCase):
    def test_reject_background_but_keep_weak_cloud(self):
        chosen, candidates = choose_noise_floor([.001, .015, .09, .18], [0., 0., .1, .2])
        self.assertEqual(chosen['cutoff_g_m3'], .02)
        self.assertEqual((chosen['tp'], chosen['fp'], chosen['fn']), (2, 0, 0))
        # Several cutoffs have equal F1; prefer the least aggressive option.
        self.assertGreaterEqual(sum(c['voxel_f1'] == 1 for c in candidates), 2)

    def test_preserve_zero_cutoff_when_already_correct(self):
        chosen, _ = choose_noise_floor([-.01, 0., .0003, .08], [0., 0., .0003, .1])
        self.assertEqual(chosen['cutoff_g_m3'], 0.)
        self.assertEqual(chosen['fn'], 0)

    def test_fail_instead_of_fitting_single_class_or_bad_data(self):
        for pred, truth in [([.01, .03], [0., 0.]), ([.01, .03], [.1, .2]),
                            ([float('nan'), .1], [0., .2]), ([.1], [0., .2])]:
            with self.assertRaises(ValueError):
                choose_noise_floor(pred, truth)


if __name__ == '__main__':
    unittest.main()

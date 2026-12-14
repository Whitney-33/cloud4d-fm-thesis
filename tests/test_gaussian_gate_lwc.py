import math
import unittest

import numpy as np
import torch

from stage2_3dgs.analysis.gaussian_gate_lwc import cloudy_gates, column_lwc
from stage2_3dgs.ops.splat import Splat
from evaluate_real import score


class NativeGateTests(unittest.TestCase):
    def test_radar_origin_overlap_support_and_cutoff(self):
        # 25-m cell coordinates. The third kernel cannot reach the radar.
        center = torch.tensor([[100., 100., 40.], [100., 100., 40.], [104., 100., 40.]])
        width = torch.tensor([[1., 2., 2.], [1., 2., 2.], [1., 1., 1.]])
        kernels = (center, width, torch.tensor([.00012, .00012, .8]))
        at_center = column_lwc(kernels, [1000.], .0002)
        np.testing.assert_allclose(at_center, [.24], rtol=2e-7)
        values = column_lwc(kernels, [1025., 1150., 1150.01, 0., 4000.], 0.)
        np.testing.assert_allclose(values, [.24 * math.exp(-.125), .24 * math.exp(-4.5),
                                            0., 0., 0.], rtol=2e-7)
        self.assertEqual(column_lwc(kernels, [1000.], float(kernels[2][:2].sum())), [0.])

    def test_off_grid_and_strict_observed_cloud_mask(self):
        kernels = (torch.tensor([[100., 100., 40.]]), torch.ones(1, 3), torch.tensor([.001]))
        native = column_lwc(kernels, [1000.], 0.)[0]
        averaged = np.mean([column_lwc(kernels, [987.5, 1012.5], 0., x_m=x, y_m=y)
                            for x in [-12.5, 12.5] for y in [-12.5, 12.5]])
        self.assertAlmostEqual(native, 1., places=6)
        self.assertAlmostEqual(averaged, math.exp(-.375), places=6)
        points = [dict(height_m_agl=900. + 30*i, lwc_g_m3=v, in_eval_height_0_4000m=True,
                       occ_liquid_bin=occ, retrieval_status=qc)
                  for i, (v, occ, qc) in enumerate([(0., 0, 0), (.2, 1, 1), (.4, 1, 4),
                                                     (None, 1, 1), (.3, 1, 2)])]
        sample = dict(sample_id="20230101_120000", labels={}, vertical_profile=points)
        gates = cloudy_gates(score(sample, np.zeros(160), 0.))
        self.assertEqual(gates["gate_indices"], [1, 4])
        self.assertEqual(gates["observed_g_m3"], [.2, .3])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA Triton splat")
    def test_native_grid_centers_match_production_splat(self):
        centers = torch.tensor([[100.1, 98.9, 39.2], [100.7, 100.3, 40.8], [0., 0., .2]],
                               device="cuda")
        sigma = torch.tensor([[1., 2.6, 1.4], [2.2, 1.3, 2.1], [2.4, 1., 2.59]], device="cuda")
        kernels = (centers, sigma, torch.tensor([.0005, .0015, .00011], device="cuda"))
        raw = Splat.apply(*kernels)
        for cutoff in (0., .00012):
            vol = torch.where(raw > cutoff, raw, 0.)
            for i, j in [(99, 99), (100, 99), (99, 100), (100, 100), (0, 0), (199, 199)]:
                gates = (np.arange(160) + .5) * 25.
                sampled = column_lwc(kernels, gates, cutoff, x_m=(i + .5)*25. - 2500.,
                                     y_m=(j + .5)*25. - 2500.)
                np.testing.assert_allclose(sampled, vol[i, j].cpu().numpy()*1000.,
                                           atol=5e-7, rtol=2e-6)

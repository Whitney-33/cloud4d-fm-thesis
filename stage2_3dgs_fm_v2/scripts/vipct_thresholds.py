"""Shared VIP-CT density floors in g/m³, applied to voxels before interpolation."""
import numpy as np

THRESHOLDS = (.05, .075, .10, .15, .20)
MAIN_CUTOFF = .15  # expanded LES uniform-query grid, frozen before the real-set sweep


def stem(t):
    if t == 0:
        return 'vipct_raw'
    return f'vipct_{t:.3f}' if t == .075 else f'vipct_{t:.2f}'


def threshold(v, cutoff):
    """Input/output in kg/m³. Apply the cutoff in g/m³ before any projection."""
    return np.where(v > cutoff / 1000., v, 0.)

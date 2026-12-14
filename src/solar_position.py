"""Approximate solar direction at Chilbolton following NOAA."""
from calendar import isleap

import numpy as np


def sun_direction(utc, bearing):
    """NOAA fractional-year approximation at Chilbolton in model x/y/z."""
    latitude = np.deg2rad(51.144)
    hour = utc.hour + utc.minute / 60 + utc.second / 3600
    gamma = 2 * np.pi / (365 + isleap(utc.year)) * (utc.timetuple().tm_yday - 1 + (hour - 12) / 24)
    declination = (.006918 - .399912 * np.cos(gamma) + .070257 * np.sin(gamma)
                   - .006758 * np.cos(2 * gamma) + .000907 * np.sin(2 * gamma)
                   - .002697 * np.cos(3 * gamma) + .00148 * np.sin(3 * gamma))
    correction = 229.18 * (.000075 + .001868 * np.cos(gamma) - .032077 * np.sin(gamma)
                           - .014615 * np.cos(2 * gamma) - .040849 * np.sin(2 * gamma))
    angle = np.deg2rad((hour * 60 + correction + 4 * (-1.439)) / 4 - 180)
    east = -np.cos(declination) * np.sin(angle)
    north = np.cos(latitude) * np.sin(declination) - np.sin(latitude) * np.cos(declination) * np.cos(angle)
    up = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(declination) * np.cos(angle)
    azimuth = np.deg2rad(bearing)
    return np.array([east * np.sin(azimuth) + north * np.cos(azimuth),
                     -east * np.cos(azimuth) + north * np.sin(azimuth), up])

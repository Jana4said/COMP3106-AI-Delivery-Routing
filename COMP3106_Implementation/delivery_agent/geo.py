"""Distances on the Ottawa map. Mostly so the heuristic stays honest."""

import math

import numpy as np

from delivery_agent.config import SPEED_MPS

EARTH_RADIUS_M = 6_371_000.0
LAT0 = 45.415
LON0 = -75.700


def haversine_m(lon1, lat1, lon2, lat2):
    """Straight-line distance in meters."""
    lon1, lat1, lon2, lat2 = map(
        np.radians, [lon1, lat1, lon2, lat2]
    )

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )

    return 2.0 * EARTH_RADIUS_M * np.arcsin(
        np.sqrt(np.clip(a, 0.0, 1.0))
    )


def to_xy(lon, lat):
    """Lat/lon to local meters. Good enough for this little box of Ottawa."""
    lat0 = math.radians(LAT0)

    x = (
        np.radians(np.asarray(lon, dtype=float) - LON0)
        * EARTH_RADIUS_M
        * math.cos(lat0)
    )

    y = (
        np.radians(np.asarray(lat, dtype=float) - LAT0)
        * EARTH_RADIUS_M
    )

    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def travel_seconds(length_m):
    """Seconds at 40 km/h. We're not modelling live traffic."""
    return float(length_m) / SPEED_MPS
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TripSample:
    departure_time_min: int
    distance_km: float


def _clamp(x: float, low: float, high: float) -> float:
    return low if x < low else high if x > high else x


def sample_departure_time_min(
    rng: np.random.Generator,
    *,
    mean_hour: float = 8.0,
    std_hour: float = 1.0,
    day_minutes: int = 24 * 60,
) -> int:
    """Sample a single trip departure time (minutes from day start).

    Week1 requirement: Monte Carlo sampling of departure time.
    Uses a (clamped) normal distribution in hour-of-day space.
    """
    if day_minutes <= 0:
        raise ValueError("day_minutes must be positive")
    if std_hour <= 0:
        raise ValueError("std_hour must be positive")

    hour = float(rng.normal(loc=mean_hour, scale=std_hour))
    hour = _clamp(hour, 0.0, 24.0)
    minute = int(round(hour * 60.0)) % day_minutes
    return minute


def sample_trip_distance_km(
    rng: np.random.Generator,
    *,
    mean_km: float = 12.0,
    std_km: float = 6.0,
    min_km: float = 0.5,
    max_km: float = 120.0,
) -> float:
    """Sample a single trip distance (km), positive and heavy-tailed.

    Monte Carlo sampling of driving distance.
    Uses a Gamma distribution parameterized by mean/std and clamps to [min_km, max_km].
    """
    if mean_km <= 0:
        raise ValueError("mean_km must be positive")
    if std_km <= 0:
        raise ValueError("std_km must be positive")
    if min_km <= 0:
        raise ValueError("min_km must be positive")
    if max_km < min_km:
        raise ValueError("max_km must be >= min_km")

    shape = (mean_km / std_km) ** 2
    scale = (std_km**2) / mean_km
    distance = float(rng.gamma(shape=shape, scale=scale))
    return float(_clamp(distance, min_km, max_km))


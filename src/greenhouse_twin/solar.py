"""Solar geometry and the irradiance reaching a tilted, south-facing greenhouse cover."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

SOLAR_CONSTANT = 1361.0
GROUND_ALBEDO = 0.25

FloatArray = NDArray[np.float64]


def solar_angles(
    index: pd.DatetimeIndex, latitude: float, longitude: float, utc_offset_hours: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Cosine of solar zenith, declination and hour angle (Spencer declination, equation of time)."""
    day_angle = 2.0 * np.pi * (index.day_of_year.to_numpy() - 1) / 365.0
    declination = (
        0.006918
        - 0.399912 * np.cos(day_angle)
        + 0.070257 * np.sin(day_angle)
        - 0.006758 * np.cos(2 * day_angle)
        + 0.000907 * np.sin(2 * day_angle)
        - 0.002697 * np.cos(3 * day_angle)
        + 0.00148 * np.sin(3 * day_angle)
    )
    equation_of_time_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(day_angle)
        - 0.032077 * np.sin(day_angle)
        - 0.014615 * np.cos(2 * day_angle)
        - 0.040849 * np.sin(2 * day_angle)
    )
    clock_hours = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    solar_time = clock_hours + (4.0 * longitude + equation_of_time_min) / 60.0 - utc_offset_hours
    hour_angle = np.radians(15.0 * (solar_time - 12.0))
    lat = np.radians(latitude)
    cos_zenith = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(hour_angle)
    return (
        np.asarray(cos_zenith, dtype=np.float64),
        np.asarray(declination, dtype=np.float64),
        np.asarray(hour_angle, dtype=np.float64),
    )


def tilted_irradiance(
    index: pd.DatetimeIndex,
    global_horizontal: FloatArray,
    latitude: float,
    longitude: float,
    utc_offset_hours: float,
    tilt_deg: float,
) -> FloatArray:
    """Irradiance on a south-facing plane, using the Erbs diffuse split and the isotropic sky model.

    `index` marks the centre of each averaging interval so that geometry matches the mean irradiance.
    """
    cos_zenith, declination, hour_angle = solar_angles(index, latitude, longitude, utc_offset_hours)
    day_angle = 2.0 * np.pi * (index.day_of_year.to_numpy() - 1) / 365.0
    extraterrestrial = SOLAR_CONSTANT * (1.000110 + 0.034221 * np.cos(day_angle) + 0.001280 * np.sin(day_angle))
    sun_up = cos_zenith > 0.035
    clearness = np.where(sun_up, global_horizontal / np.maximum(extraterrestrial * cos_zenith, 1e-6), 0.0)
    clearness = np.clip(clearness, 0.0, 1.0)
    diffuse_fraction = np.where(
        clearness <= 0.22,
        1.0 - 0.09 * clearness,
        np.where(
            clearness <= 0.80,
            0.9511 - 0.1604 * clearness + 4.388 * clearness**2 - 16.638 * clearness**3 + 12.336 * clearness**4,
            0.165,
        ),
    )
    diffuse = global_horizontal * diffuse_fraction
    beam_horizontal = global_horizontal - diffuse
    lat = np.radians(latitude)
    tilt = np.radians(tilt_deg)
    cos_incidence = np.sin(lat - tilt) * np.sin(declination) + np.cos(lat - tilt) * np.cos(declination) * np.cos(hour_angle)
    beam_ratio = np.where(sun_up, np.maximum(cos_incidence, 0.0) / np.maximum(cos_zenith, 0.035), 0.0)
    beam_ratio = np.minimum(beam_ratio, 6.0)
    tilted = (
        beam_horizontal * beam_ratio
        + diffuse * (1.0 + np.cos(tilt)) / 2.0
        + global_horizontal * GROUND_ALBEDO * (1.0 - np.cos(tilt)) / 2.0
    )
    return np.asarray(np.where(global_horizontal > 0.0, tilted, 0.0), dtype=np.float64)

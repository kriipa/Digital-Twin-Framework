"""Turns hourly ERA5 weather into the 10-minute boundary conditions the greenhouse model needs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from greenhouse_twin.physics import WATER_VAPOUR_GAS_CONSTANT, ForcingStep, GreenhouseParams, saturation_vapour_pressure
from greenhouse_twin.solar import tilted_irradiance
from greenhouse_twin.weather import Site

FloatArray = NDArray[np.float64]
STEP_MINUTES = 10
STEP_SECONDS = 60.0 * STEP_MINUTES


@dataclass(frozen=True)
class Forcing:
    index: pd.DatetimeIndex
    t_out: FloatArray
    rh_out: FloatArray
    chi_out: FloatArray
    solar_cover: FloatArray
    solar_horizontal: FloatArray
    wind: FloatArray
    cloud: FloatArray
    pressure_pa: FloatArray
    t_far_ground: float

    def at(self, i: int) -> ForcingStep:
        return ForcingStep(
            t_out=float(self.t_out[i]),
            chi_out=float(self.chi_out[i]),
            solar_cover=float(self.solar_cover[i]),
            solar_horizontal=float(self.solar_horizontal[i]),
            wind=float(self.wind[i]),
            cloud=float(self.cloud[i]),
            pressure_pa=float(self.pressure_pa[i]),
            t_far_ground=self.t_far_ground,
        )

    def __len__(self) -> int:
        return len(self.index)


def build_forcing(weather: pd.DataFrame, site: Site, params: GreenhouseParams, start: str, end: str) -> Forcing:
    """Interpolate hourly weather to 10-minute steps between `start` (inclusive) and `end` (exclusive).

    Open-Meteo radiation is the mean over the preceding hour, so it is anchored at the half hour
    before interpolation; state variables are instantaneous on the hour.
    """
    grid = pd.date_range(start, end, freq=f"{STEP_MINUTES}min", inclusive="left")
    radiation = weather["solar"].copy()
    radiation.index = pd.DatetimeIndex(radiation.index) - pd.Timedelta(minutes=30)
    solar_cover_hourly = tilted_irradiance(
        pd.DatetimeIndex(radiation.index),
        radiation.to_numpy(dtype=np.float64),
        site.latitude,
        site.longitude,
        site.utc_offset_hours,
        params.cover_tilt_deg,
    )
    radiation_frame = pd.DataFrame({"solar": radiation.to_numpy(), "solar_cover": solar_cover_hourly}, index=radiation.index)

    def to_grid(frame: pd.DataFrame) -> pd.DataFrame:
        union = frame.index.union(grid)
        return frame.reindex(union).interpolate(method="time", limit_direction="both").reindex(grid)

    states = to_grid(weather[["t_out", "dewpoint_out", "rh_out", "wind", "cloud", "pressure_hpa"]])
    fluxes = to_grid(radiation_frame).clip(lower=0.0)
    dewpoint = states["dewpoint_out"].to_numpy(dtype=np.float64)
    t_out = states["t_out"].to_numpy(dtype=np.float64)
    chi_out = saturation_vapour_pressure(dewpoint) / (WATER_VAPOUR_GAS_CONSTANT * (t_out + 273.15))
    return Forcing(
        index=grid,
        t_out=t_out,
        rh_out=states["rh_out"].to_numpy(dtype=np.float64),
        chi_out=np.asarray(chi_out, dtype=np.float64),
        solar_cover=fluxes["solar_cover"].to_numpy(dtype=np.float64),
        solar_horizontal=fluxes["solar"].to_numpy(dtype=np.float64),
        wind=states["wind"].to_numpy(dtype=np.float64),
        cloud=states["cloud"].to_numpy(dtype=np.float64) / 100.0,
        pressure_pa=states["pressure_hpa"].to_numpy(dtype=np.float64) * 100.0,
        t_far_ground=float(weather["t_out"].mean()) + params.far_ground_offset,
    )

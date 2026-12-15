"""Scores a simulation run against the crop's climate bands."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from greenhouse_twin.crop import CropProfile
from greenhouse_twin.forcing import STEP_SECONDS
from greenhouse_twin.simulate import STEPS_PER_HOUR, SimulationLog

DAYLIGHT_THRESHOLD_W = 20.0


@dataclass(frozen=True)
class Scores:
    """`in_band_share` is the H1 metric: share of daylight hours with temperature, RH and CO2 all in band."""

    in_band_share: float
    t_in_band_share: float
    rh_in_band_share: float
    co2_in_band_share: float
    night_ok_share: float
    frost_hours: float
    heat_stress_hours: float
    disease_rh_hours: float
    degree_hours_outside: float
    net_assimilation_mol: float
    alerts_per_day: float
    followed_per_day: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def score(log: SimulationLog, crop: CropProfile, start: str, end: str) -> Scores:
    frame = log.frame.loc[start:end]
    day = frame["solar"].to_numpy() > DAYLIGHT_THRESHOLD_W
    t = frame["t_air"].to_numpy()
    rh = frame["rh"].to_numpy()
    co2 = frame["co2"].to_numpy()
    t_ok = (t >= crop.day_t_min) & (t <= crop.day_t_max)
    rh_ok = (rh >= crop.rh_min) & (rh <= crop.rh_max)
    co2_ok = co2 >= crop.co2_min
    below = np.where(day, np.maximum(crop.day_t_min - t, 0.0), np.maximum(crop.night_t_min - t, 0.0))
    above = np.where(day, np.maximum(t - crop.day_t_max, 0.0), 0.0)
    days = len(frame) / (24 * STEPS_PER_HOUR)
    window = (pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1))
    in_window = [e for e in log.advice if window[0] <= e.time < window[1]]
    return Scores(
        in_band_share=float(np.mean((t_ok & rh_ok & co2_ok)[day])),
        t_in_band_share=float(np.mean(t_ok[day])),
        rh_in_band_share=float(np.mean(rh_ok[day])),
        co2_in_band_share=float(np.mean(co2_ok[day])),
        night_ok_share=float(np.mean((t >= crop.night_t_min)[~day])),
        frost_hours=float(np.sum(t < crop.frost_t)) / STEPS_PER_HOUR,
        heat_stress_hours=float(np.sum(t > crop.heat_stress_t)) / STEPS_PER_HOUR,
        disease_rh_hours=float(np.sum(rh > crop.disease_rh)) / STEPS_PER_HOUR,
        degree_hours_outside=float(np.sum(below + above)) / STEPS_PER_HOUR,
        net_assimilation_mol=float(np.sum(frame["net"].to_numpy()) * STEP_SECONDS * 1e-6),
        alerts_per_day=sum(e.delivered for e in in_window) / days,
        followed_per_day=sum(e.followed for e in in_window) / days,
    )

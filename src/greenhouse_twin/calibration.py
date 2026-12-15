"""Fits the uncertain HARS parameters to what Fuller & Zahnd (2012) report about that greenhouse.

Reported behaviour, each turned into a loss term:
- mid-January air about 7.5 C above outside air (Fuller et al., 2009 measurements, 2006-07);
- soil at 600 mm never below 10.3 C over the winter;
- winter nights inside below 5 C ("too low (<5 C) in winter");
- summer days above 30 C ("often too high (>30 C) in summer", blamed on too few vents), read as
  at least a quarter of June-August days peaking above 30 C.
The fit is a maximum a posteriori estimate: each parameter has a physically plausible prior,
so a handful of reported numbers cannot drag the model into implausible territory. Recent ERA5
winters stand in for the 2006-07 weather, so this is a plausibility calibration, not a validation.
"""

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from greenhouse_twin.designs import HARS
from greenhouse_twin.farmer import FarmerSpec
from greenhouse_twin.forcing import Forcing, build_forcing
from greenhouse_twin.paths import RESULTS_DIR
from greenhouse_twin.physics import GreenhouseParams
from greenhouse_twin.sensors import SensorSpec, no_faults
from greenhouse_twin.simulate import simulate
from greenhouse_twin.weather import SIMIKOT, load_weather

log = logging.getLogger(__name__)

CALIBRATION_FILE = RESULTS_DIR / "calibration.json"
AIR_EXCESS_TARGET = 7.5
DEEP_SOIL_MIN_TARGET = 10.3
WINTER_NIGHT_LIMIT = 5.0
SUMMER_DAY_LIMIT = 30.0
WINTERS: tuple[tuple[str, str], ...] = (("2020-10-01", "2021-04-01"), ("2021-10-01", "2022-04-01"), ("2022-10-01", "2023-04-01"))
SUMMERS: tuple[tuple[str, str], ...] = (("2021-05-01", "2021-09-01"), ("2022-05-01", "2022-09-01"))
HARS_OPERATOR = FarmerSpec(uses_blanket=False)
ROOF_AREA = 10.0 * 5.0 / np.cos(np.radians(15.0))
SUMMER_QUANTILE = 0.75


@dataclass(frozen=True)
class Prior:
    mean: float
    sd: float
    log_scale: bool


PRIORS: dict[str, Prior] = {
    "cover_transmittance": Prior(0.65, 0.08, log_scale=False),
    "cover_area": Prior(35.0, 0.3, log_scale=True),
    "leakage_ach": Prior(2.5, 0.5, log_scale=True),
    "wall_u": Prior(1.5, 0.4, log_scale=True),
    "far_ground_offset": Prior(3.0, 2.0, log_scale=False),
    "deep_to_far_conductance": Prior(50.0, 0.6, log_scale=True),
    "vent_area": Prior(0.8, 0.5, log_scale=True),
}


@dataclass(frozen=True)
class Behaviour:
    air_excess: float
    deep_soil_min: float
    jan_night_min: float
    summer_hot_day_max: float


@dataclass(frozen=True)
class CalibrationResult:
    params: dict[str, float]
    behaviour: Behaviour
    loss: float


@dataclass(frozen=True)
class WindowResult:
    air_excess: float | None
    deep_soil_min: float | None
    jan_night_min: float | None
    summer_hot_day_max: float | None


def _window(params: GreenhouseParams, forcing: Forcing, summer: bool) -> WindowResult:
    frame = simulate(params, forcing, HARS_OPERATOR, None, SensorSpec(), no_faults(len(forcing)), seed=0).frame
    year = forcing.index[-1].year
    if summer:
        peaks = frame.loc[f"{year}-06-01":f"{year}-08-31"]["t_air"].resample("D").max()
        return WindowResult(None, None, None, float(peaks.quantile(SUMMER_QUANTILE)))
    jan = frame.loc[f"{year}-01-10":f"{year}-01-20"]
    return WindowResult(
        air_excess=float((jan["t_air"] - jan["t_out"]).mean()),
        deep_soil_min=float(frame.loc[f"{year - 1}-11-01":]["t_deep"].min()),
        jan_night_min=float(frame.loc[f"{year}-01-01":f"{year}-01-31"]["t_air"].resample("D").min().mean()),
        summer_hot_day_max=None,
    )


def _window_task(task: tuple[GreenhouseParams, Forcing, bool]) -> WindowResult:
    return _window(*task)


def hars_behaviour(pool: ProcessPoolExecutor, params: GreenhouseParams, winters: list[Forcing], summers: list[Forcing]) -> Behaviour:
    tasks = [(params, f, False) for f in winters] + [(params, f, True) for f in summers]
    results = list(pool.map(_window_task, tasks))
    winter, summer = results[: len(winters)], results[len(winters) :]
    return Behaviour(
        air_excess=float(np.mean([r.air_excess for r in winter])),
        deep_soil_min=float(np.min([r.deep_soil_min for r in winter])),
        jan_night_min=float(np.mean([r.jan_night_min for r in winter])),
        summer_hot_day_max=float(np.mean([r.summer_hot_day_max for r in summer])),
    )


def _to_params(base: GreenhouseParams, z: NDArray[np.float64]) -> GreenhouseParams:
    values = {}
    for (name, prior), zi in zip(PRIORS.items(), z, strict=True):
        values[name] = float(prior.mean * np.exp(prior.sd * zi)) if prior.log_scale else float(prior.mean + prior.sd * zi)
    values["cover_transmittance"] = float(np.clip(values["cover_transmittance"], 0.3, 0.85))
    values["cover_area"] = float(min(values["cover_area"], ROOF_AREA))
    return replace(base, **values)


def _behaviour_loss(b: Behaviour) -> float:
    return (
        ((b.air_excess - AIR_EXCESS_TARGET) / 0.5) ** 2
        + ((b.deep_soil_min - DEEP_SOIL_MIN_TARGET) / 0.7) ** 2
        + (max(0.0, b.jan_night_min - WINTER_NIGHT_LIMIT) / 1.0) ** 2
        + (max(0.0, SUMMER_DAY_LIMIT - b.summer_hot_day_max) / 1.0) ** 2
    )


def calibrate(base: GreenhouseParams) -> CalibrationResult:
    weather = load_weather(SIMIKOT)
    winters = [build_forcing(weather, SIMIKOT, base, start, end) for start, end in WINTERS]
    summers = [build_forcing(weather, SIMIKOT, base, start, end) for start, end in SUMMERS]

    with ProcessPoolExecutor(max_workers=len(winters) + len(summers)) as pool:

        def objective(z: NDArray[np.float64]) -> float:
            return _behaviour_loss(hars_behaviour(pool, _to_params(base, z), winters, summers)) + float(np.sum(z**2))

        result = minimize(objective, np.zeros(len(PRIORS)), method="Powell", options={"xtol": 0.02, "ftol": 1e-3, "maxfev": 400})
        fitted = _to_params(base, result.x)
        behaviour = hars_behaviour(pool, fitted, winters, summers)
    return CalibrationResult(
        params={name: float(getattr(fitted, name)) for name in PRIORS},
        behaviour=behaviour,
        loss=float(result.fun),
    )


def load_calibrated_hars() -> GreenhouseParams:
    stored = json.loads(CALIBRATION_FILE.read_text())
    return replace(HARS, **stored["params"])


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    result = calibrate(HARS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATION_FILE.write_text(json.dumps(asdict(result), indent=2))
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()

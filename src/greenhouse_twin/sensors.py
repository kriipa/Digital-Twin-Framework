"""Low-cost sensor kit: indoor SHT31-class temperature/RH, MH-Z19-class CO2, outdoor T/RH and a light sensor.

Noise levels follow the manufacturers' typical accuracy figures. Faults (power cuts, a biased
indoor temperature sensor, e.g. one left in direct sun) are what make the RQ2 scenarios possible.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class SensorSpec:
    t_noise: float = 0.2
    rh_noise: float = 2.0
    co2_noise_abs: float = 30.0
    co2_noise_rel: float = 0.03
    light_noise_rel: float = 0.10
    t_resolution: float = 0.1
    rh_resolution: float = 0.5
    co2_resolution: float = 5.0


@dataclass(frozen=True)
class SensorFaults:
    """Outage mask (True = no reading) and a constant indoor temperature bias from `bias_start_step` on."""

    outage: BoolArray
    t_bias: float
    bias_start_step: int


@dataclass(frozen=True)
class Reading:
    valid: bool
    t_in: float
    rh_in: float
    co2_in: float
    t_out: float
    rh_out: float
    light: float


def _quantise(value: float, resolution: float) -> float:
    return float(np.round(value / resolution) * resolution)


def read_sensors(
    spec: SensorSpec,
    faults: SensorFaults,
    rng: np.random.Generator,
    step_index: int,
    t_in: float,
    rh_in: float,
    co2_in: float,
    t_out: float,
    rh_out: float,
    light: float,
) -> Reading:
    if bool(faults.outage[step_index]):
        return Reading(False, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    bias = faults.t_bias if step_index >= faults.bias_start_step else 0.0
    noise = rng.normal(size=6)
    return Reading(
        valid=True,
        t_in=_quantise(t_in + bias + spec.t_noise * noise[0], spec.t_resolution),
        rh_in=_quantise(float(np.clip(rh_in + spec.rh_noise * noise[1], 0.0, 100.0)), spec.rh_resolution),
        co2_in=_quantise(co2_in + (spec.co2_noise_abs + spec.co2_noise_rel * co2_in) * noise[2], spec.co2_resolution),
        t_out=_quantise(t_out + spec.t_noise * noise[3], spec.t_resolution),
        rh_out=_quantise(float(np.clip(rh_out + spec.rh_noise * noise[4], 0.0, 100.0)), spec.rh_resolution),
        light=max(0.0, light * (1.0 + spec.light_noise_rel * noise[5])),
    )


def no_faults(n_steps: int) -> SensorFaults:
    return SensorFaults(outage=np.zeros(n_steps, dtype=np.bool_), t_bias=0.0, bias_start_step=n_steps)


def random_outages(
    n_steps: int, rng: np.random.Generator, events_per_30_days: float, min_hours: float, max_hours: float, steps_per_hour: int
) -> BoolArray:
    """Power cuts as a Poisson process with uniformly distributed durations."""
    mask = np.zeros(n_steps, dtype=np.bool_)
    expected = events_per_30_days * n_steps / (30 * 24 * steps_per_hour)
    for _ in range(int(rng.poisson(expected))):
        start = int(rng.integers(0, n_steps))
        length = int(rng.uniform(min_hours, max_hours) * steps_per_hour)
        mask[start : start + length] = True
    return mask

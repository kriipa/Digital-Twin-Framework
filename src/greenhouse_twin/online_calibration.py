"""Nightly re-estimation of the twin's most uncertain parameters from its own recent sensor history.

The twin replays the last 72 hours with a grid of candidate values for solar transmittance,
cover heat loss and canopy conductance (all candidates at once, as arrays), and keeps the
combination whose modelled air temperature and humidity best match what the sensor recorded.
The grid is centred on the current estimate, so repeated nights refine it step by step.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from greenhouse_twin.advice import Setting
from greenhouse_twin.physics import Action, ForcingStep, GreenhouseParams, State, step
from greenhouse_twin.sensors import Reading

STEP_S = 600.0
FACTORS: tuple[float, ...] = (0.85, 1.0, 1.15)
BOUNDS: dict[str, tuple[float, float]] = {
    "cover_transmittance": (0.30, 0.85),
    "cover_u": (2.0, 9.0),
    "canopy_conductance": (2e-4, 6e-3),
}
RH_ERROR_WEIGHT = 1.0 / 16.0


@dataclass(frozen=True)
class ReplayWindow:
    start_state: State
    forcing: Sequence[ForcingStep]
    settings: Sequence[Setting]
    readings: Sequence[Reading]


Calibrator = Callable[[GreenhouseParams, ReplayWindow], GreenhouseParams]


def _grid(params: GreenhouseParams) -> dict[str, np.ndarray]:
    combos = np.array(list(product(FACTORS, repeat=len(BOUNDS))))
    grid = {}
    for column, (name, (low, high)) in enumerate(BOUNDS.items()):
        grid[name] = np.clip(float(getattr(params, name)) * combos[:, column], low, high)
    return grid


def recalibrate(params: GreenhouseParams, window: ReplayWindow) -> GreenhouseParams:
    grid = _grid(params)
    candidates = replace(
        params,
        cover_transmittance=grid["cover_transmittance"],
        cover_u=grid["cover_u"],
        canopy_conductance=grid["canopy_conductance"],
    )
    n = len(next(iter(grid.values())))
    state = State(
        t_mass=np.full(n, float(window.start_state.t_mass)),
        t_deep=np.full(n, float(window.start_state.t_deep)),
        co2=np.full(n, float(window.start_state.co2)),
    )
    error = np.zeros(n)
    for forcing, setting, reading in zip(window.forcing, window.settings, window.readings, strict=True):
        state, climate = step(candidates, state, forcing, Action(setting.vent, setting.blanket), STEP_S)
        if reading.valid:
            error += (climate.t_air - reading.t_in) ** 2 + RH_ERROR_WEIGHT * (climate.rh - reading.rh_in) ** 2
    best = int(np.argmin(error))
    return replace(params, **{name: float(values[best]) for name, values in grid.items()})

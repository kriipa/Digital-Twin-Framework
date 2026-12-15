"""A smallholder farmer: their own daily routine, and how they respond to alerts."""

from dataclasses import dataclass

import pandas as pd

from greenhouse_twin.advice import Setting


@dataclass(frozen=True)
class FarmerSpec:
    """Behaviour of the person operating the greenhouse.

    Visit times and rules describe an experienced farmer without instruments: they judge
    temperature by feel (perception noise) and act at fixed times around other daily work.
    """

    wake_hour: float = 6.0
    sleep_hour: float = 20.0
    visit_hours: tuple[float, ...] = (8.0, 12.0, 15.0, 17.5)
    perception_noise: float = 2.0
    uses_blanket: bool = True
    compliance: float = 0.85
    min_delay_steps: int = 1
    max_delay_steps: int = 3


def is_awake(spec: FarmerSpec, time: pd.Timestamp) -> bool:
    hour = time.hour + time.minute / 60.0
    return spec.wake_hour <= hour < spec.sleep_hour


def is_visit(spec: FarmerSpec, time: pd.Timestamp) -> bool:
    hour = time.hour + time.minute / 60.0
    return any(abs(hour - visit) < 1e-6 for visit in spec.visit_hours)


def routine_setting(spec: FarmerSpec, time: pd.Timestamp, felt_inside: float, felt_outside: float, current: Setting) -> Setting:
    """What an experienced farmer does on a visit, judging temperature by feel."""
    hour = time.hour + time.minute / 60.0
    evening = hour >= max(spec.visit_hours)
    if evening:
        vent = 0.0 if felt_outside < 12.0 else (0.5 if felt_inside > 22.0 else 0.0)
        blanket = 1.0 if spec.uses_blanket and felt_outside < 10.0 else 0.0
        return Setting(vent=vent, blanket=blanket)
    if felt_inside >= 27.0:
        vent = 1.0
    elif felt_inside >= 22.0:
        vent = 0.5
    elif felt_inside < 16.0:
        vent = 0.0
    else:
        vent = current.vent
    return Setting(vent=vent, blanket=0.0)

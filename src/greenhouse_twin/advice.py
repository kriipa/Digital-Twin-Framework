"""The contract between a decision-support system and the farmer who carries out its advice."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import pandas as pd

from greenhouse_twin.sensors import Reading


class Status(Enum):
    OK = "ok"
    OFFLINE = "offline"
    CHECK_SENSOR = "check_sensor"


@dataclass(frozen=True)
class Setting:
    vent: float
    blanket: float


@dataclass(frozen=True)
class Advice:
    status: Status
    setting: Setting | None
    message: str


@dataclass(frozen=True)
class DecisionContext:
    step: int
    time: pd.Timestamp
    readings: Sequence[Reading]
    current: Setting
    steps_until_farmer_unavailable: int
    steps_until_farmer_available: int
    farmer_night_steps: int


Advisor = Callable[[DecisionContext], Advice]

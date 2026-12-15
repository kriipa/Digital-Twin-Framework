"""Plain-language explanations for each recommendation, built from the twin's own forecasts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from greenhouse_twin.advice import Setting
from greenhouse_twin.crop import CropProfile

FloatArray = NDArray[np.float64]

VENT_WORDS: dict[float, str] = {0.0: "closed", 0.5: "half open", 1.0: "fully open"}


@dataclass(frozen=True)
class Trajectory:
    times: pd.DatetimeIndex
    t_air: FloatArray
    rh: FloatArray
    co2: FloatArray


def _clock(time: pd.Timestamp) -> str:
    return time.strftime("%H:%M")


def _vent_instruction(current: float, chosen: float) -> str:
    if chosen == 0.0:
        return "Close the vent"
    if chosen > current:
        return "Open the vent fully" if chosen == 1.0 else "Open the vent halfway"
    return "Close the vent to half"


def explain(crop: CropProfile, current: Setting, chosen: Setting, keep: Trajectory, change: Trajectory) -> str:
    """One or two short sentences: the instruction, what happens without it, what happens with it."""
    parts: list[str] = []
    if chosen.blanket != current.blanket:
        if chosen.blanket == 1.0:
            low_keep = float(np.min(keep.t_air))
            low_change = float(np.min(change.t_air))
            parts.append(
                f"Put the night blanket over the greenhouse now. Without it the inside will fall to about "
                f"{low_keep:.0f}°C tonight; with it, about {low_change:.0f}°C."
            )
        else:
            high = float(np.max(change.t_air))
            parts.append(
                f"Roll up the night blanket. The sun is now strong enough to warm the greenhouse to about {high:.0f}°C."
            )
    if chosen.vent != current.vent:
        instruction = _vent_instruction(current.vent, chosen.vent)
        peak = int(np.argmax(keep.t_air))
        trough = int(np.argmin(keep.t_air))
        if chosen.vent > current.vent and keep.t_air[peak] > crop.day_t_max:
            parts.append(
                f"{instruction}. If it stays {VENT_WORDS[current.vent]}, the greenhouse will reach "
                f"{keep.t_air[peak]:.0f}°C by {_clock(keep.times[peak])}, above the {crop.day_t_max:.0f}°C limit for "
                f"{crop.name}."
            )
        elif chosen.vent > current.vent and float(np.max(keep.rh)) > crop.rh_max:
            parts.append(
                f"{instruction} to let out damp air. Humidity is heading for {np.max(keep.rh):.0f}%, "
                f"which raises the risk of leaf disease."
            )
        elif chosen.vent > current.vent and float(np.min(keep.co2)) < crop.co2_min:
            parts.append(
                f"{instruction} for fresh air. The plants are using up the CO2 inside "
                f"(about {np.min(keep.co2):.0f} ppm), which slows growth."
            )
        elif chosen.vent < current.vent and keep.t_air[trough] < crop.day_t_min:
            parts.append(
                f"{instruction} to keep the heat in. Otherwise it will cool to {keep.t_air[trough]:.0f}°C by "
                f"{_clock(keep.times[trough])}."
            )
        else:
            parts.append(f"{instruction}. This keeps the temperature between {np.min(change.t_air):.0f} and {np.max(change.t_air):.0f}°C.")
    return " ".join(parts)


def offline_message(since: pd.Timestamp) -> str:
    return (
        f"The sensor has sent no readings since {_clock(since)}. Advice is paused: please check the greenhouse "
        f"yourself and follow your usual routine until the sensor is back."
    )


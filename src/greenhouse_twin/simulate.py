"""Closed-loop run: plant greenhouse, sensors, an optional advisor and the farmer who acts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from greenhouse_twin.advice import Advice, Advisor, DecisionContext, Setting, Status
from greenhouse_twin.farmer import FarmerSpec, is_awake, is_visit, routine_setting
from greenhouse_twin.forcing import STEP_MINUTES, STEP_SECONDS, Forcing
from greenhouse_twin.physics import Action, GreenhouseParams, State, step
from greenhouse_twin.sensors import Reading, SensorFaults, SensorSpec, read_sensors

STEPS_PER_HOUR = 60 // STEP_MINUTES
STEPS_PER_DAY = 24 * STEPS_PER_HOUR
DECISION_EVERY_STEPS = 3


@dataclass(frozen=True)
class AdviceEvent:
    time: pd.Timestamp
    status: Status
    setting: Setting | None
    message: str
    delivered: bool
    followed: bool


@dataclass(frozen=True)
class SimulationLog:
    frame: pd.DataFrame
    advice: list[AdviceEvent]


def _steps_until_hour(time: pd.Timestamp, hour: float) -> int:
    now = time.hour + time.minute / 60.0
    hours = (hour - now) % 24.0
    return round(hours * STEPS_PER_HOUR)


def initial_state(forcing: Forcing) -> State:
    return State(t_mass=forcing.t_far_ground, t_deep=forcing.t_far_ground, co2=420.0)


def simulate(
    plant: GreenhouseParams,
    forcing: Forcing,
    farmer: FarmerSpec,
    advisor: Advisor | None,
    sensor_spec: SensorSpec,
    faults: SensorFaults,
    seed: int,
) -> SimulationLog:
    """Run the plant for every step of `forcing`.

    Without an advisor the farmer follows their routine. With one, they follow its alerts while
    awake, and fall back to the routine only when the advisor reports itself offline.
    """
    rng_sensor = np.random.default_rng(seed)
    rng_farmer = np.random.default_rng(seed + 10_000)
    n = len(forcing)
    state = initial_state(forcing)
    setting = Setting(vent=0.0, blanket=0.0)
    pending: dict[int, Setting] = {}
    readings: list[Reading] = []
    events: list[AdviceEvent] = []
    status = Status.OK
    columns = {name: np.empty(n) for name in (
            "t_air", "rh", "co2", "gross", "net", "vent", "blanket", "t_mass", "t_deep",
            "s_t_in", "s_rh_in", "s_co2", "s_t_out", "s_rh_out", "s_light",
        )}
    valid = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        if i in pending:
            setting = pending.pop(i)
        time = forcing.index[i]
        f = forcing.at(i)
        new_state, climate = step(plant, state, f, Action(setting.vent, setting.blanket), STEP_SECONDS)
        t_air = float(climate.t_air)
        columns["t_air"][i] = t_air
        columns["rh"][i] = float(climate.rh)
        columns["co2"][i] = float(climate.co2)
        columns["gross"][i] = float(climate.gross_photosynthesis)
        columns["net"][i] = float(climate.net_assimilation)
        columns["vent"][i] = setting.vent
        columns["blanket"][i] = setting.blanket
        columns["t_mass"][i] = float(state.t_mass)
        columns["t_deep"][i] = float(state.t_deep)

        reading = read_sensors(
            sensor_spec, faults, rng_sensor, i,
            t_air, float(climate.rh), float(climate.co2),
            f.t_out, float(forcing.rh_out[i]), f.solar_horizontal,
        )
        readings.append(reading)
        columns["s_t_in"][i] = reading.t_in
        columns["s_rh_in"][i] = reading.rh_in
        columns["s_co2"][i] = reading.co2_in
        columns["s_t_out"][i] = reading.t_out
        columns["s_rh_out"][i] = reading.rh_out
        columns["s_light"][i] = reading.light
        valid[i] = reading.valid
        awake = is_awake(farmer, time)

        if advisor is not None and i % DECISION_EVERY_STEPS == 0:
            context = DecisionContext(
                step=i,
                time=time,
                readings=readings,
                current=setting,
                steps_until_farmer_unavailable=_steps_until_hour(time, farmer.sleep_hour) if awake else 0,
                steps_until_farmer_available=0 if awake else _steps_until_hour(time, farmer.wake_hour),
                farmer_night_steps=round((24.0 - farmer.sleep_hour + farmer.wake_hour) * STEPS_PER_HOUR),
            )
            advice: Advice = advisor(context)
            status = advice.status
            changes = advice.setting is not None and advice.setting != setting
            delivered = changes and awake
            followed = delivered and bool(rng_farmer.random() < farmer.compliance)
            if followed and advice.setting is not None:
                delay = int(rng_farmer.integers(farmer.min_delay_steps, farmer.max_delay_steps + 1))
                pending[i + delay] = advice.setting
            if delivered or advice.status is not Status.OK:
                events.append(AdviceEvent(time, advice.status, advice.setting, advice.message, delivered, followed))

        if is_visit(farmer, time) and (advisor is None or status is Status.OFFLINE):
            felt_inside = t_air + farmer.perception_noise * float(rng_farmer.normal())
            felt_outside = f.t_out + farmer.perception_noise * float(rng_farmer.normal())
            setting = routine_setting(farmer, time, felt_inside, felt_outside, setting)

        state = new_state

    frame = pd.DataFrame(columns, index=forcing.index)
    frame["t_out"] = forcing.t_out
    frame["solar"] = forcing.solar_horizontal
    frame["sensor_valid"] = valid
    return SimulationLog(frame=frame, advice=events)

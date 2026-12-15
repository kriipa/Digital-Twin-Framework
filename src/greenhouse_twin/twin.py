"""The digital twin advisor: a physics model kept in sync with the sensors, used to plan ahead.

Every 30 minutes the twin
1. advances its own model over the last half hour using the outdoor readings,
2. corrects its thermal-mass estimate so that modelled air temperature matches the sensor,
3. simulates sequences of the six settings a farmer can choose (vent closed / half / full,
   blanket on / off) over the next 24 hours with an offline outdoor forecast: one setting for
   the next half hour, one for the rest of the farmer's day, one for the night while they sleep,
4. recommends the first setting of the cheapest sequence (time outside the crop's bands, minus
   predicted photosynthesis so that blocking the sun has a price), with an
   explanation comparing it to the best plan that waits. Every change in a plan costs the same,
   so there is no gain in putting an alert off until later.
Optionally it re-estimates its own parameters every night (online_calibration) and corrects
its forecasts with a learned residual model (residual).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from greenhouse_twin.advice import Advice, Advisor, DecisionContext, Setting, Status
from greenhouse_twin.crop import CropProfile
from greenhouse_twin.explain import Trajectory, explain, offline_message
from greenhouse_twin.online_calibration import Calibrator, ReplayWindow
from greenhouse_twin.physics import (
    WATER_VAPOUR_GAS_CONSTANT,
    Action,
    ForcingStep,
    GreenhouseParams,
    State,
    saturation_vapour_pressure,
    step,
)
from greenhouse_twin.sensors import Reading
from greenhouse_twin.solar import tilted_irradiance
from greenhouse_twin.weather import Site

FloatArray = NDArray[np.float64]

STEP_S = 600.0
PLAN_STEP_S = 1800.0
STEPS_PER_PLAN_STEP = int(PLAN_STEP_S // STEP_S)
STEPS_PER_DAY = 144
CALIBRATION_WINDOW_STEPS = 3 * STEPS_PER_DAY
DAYLIGHT_W = 20.0
CANDIDATES: tuple[Setting, ...] = tuple(Setting(v, b) for b in (0.0, 1.0) for v in (0.0, 0.5, 1.0))
PLAN_OFFSETS = np.concatenate([np.arange(1, 5) * 3, 12 + np.arange(1, 23) * 6]).astype(np.int64)
PLAN_STARTS = np.concatenate([[0], PLAN_OFFSETS[:-1]]).astype(np.int64)
PLAN_DURATIONS_S = (PLAN_OFFSETS - PLAN_STARTS) * STEP_S
EXPLANATION_STEPS = 8
MORNING_SEGMENT = 3
CORRECTION_WEIGHTS = np.array([1.0, 1.0, 0.5])
MORNING_SETTING = Setting(vent=0.0, blanket=0.0)


@dataclass(frozen=True)
class TwinConfig:
    band_margin: float = 1.0
    switch_cost: float = 2.0
    night_weight: float = 1.0
    frost_weight: float = 20.0
    rh_weight: float = 0.5
    co2_weight: float = 0.3
    growth_weight: float = 0.3
    mass_gain: float = 0.5
    assumed_wind: float = 1.0
    assumed_cloud: float = 0.5
    offline_after_steps: int = 36
    reports_offline: bool = True


@dataclass(frozen=True)
class PlanFeatures:
    """What the residual corrector sees at decision time.

    `vent` and `blanket` hold each candidate's first setting; `t_pred` and `rh_pred` have
    shape (2, n_candidates): the physics forecast 30 and 60 minutes ahead.
    """

    time: pd.Timestamp
    reading: Reading
    vent: FloatArray
    blanket: FloatArray
    t_pred: FloatArray
    rh_pred: FloatArray


Corrector = Callable[[PlanFeatures], tuple[FloatArray, FloatArray]]


@dataclass(frozen=True)
class PredictionRecord:
    """The physics forecast for keeping the current setting, logged to train a residual corrector."""

    step: int
    features: PlanFeatures


@dataclass
class TwinMemory:
    params: GreenhouseParams
    state: State
    last_step: int
    last_valid_step: int
    last_valid_time: pd.Timestamp | None
    states: list[State]
    forcing: list[ForcingStep]
    settings: list[Setting]


def site_pressure(elevation_m: float) -> float:
    return float(101325.0 * (1.0 - 2.25577e-5 * elevation_m) ** 5.25588)


def _chi(t: float, rh: float) -> float:
    pressure = float(saturation_vapour_pressure(t))
    return float(pressure * rh / 100.0 / (WATER_VAPOUR_GAS_CONSTANT * (t + 273.15)))


def _last_valid(readings: Sequence[Reading], i: int) -> int | None:
    for j in range(i, max(-1, i - STEPS_PER_DAY), -1):
        if readings[j].valid:
            return j
    return None


def outdoor_forecast(readings: Sequence[Reading], i: int, offsets: NDArray[np.int64]) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Offline outdoor forecast for steps `i + offsets`.

    The level comes from the last valid reading and the shape from what happened over the same
    hours yesterday; light simply repeats yesterday. No internet connection is needed.
    """
    anchor = _last_valid(readings, i)
    n = len(offsets)
    if anchor is None:
        return np.full(n, 5.0), np.full(n, 60.0), np.zeros(n)
    now = readings[anchor]
    t_out = np.full(n, now.t_out)
    rh_out = np.full(n, now.rh_out)
    light = np.full(n, now.light)
    base = anchor - STEPS_PER_DAY
    if base < 0 or not readings[base].valid:
        return t_out, rh_out, light
    for k, offset in enumerate(offsets):
        target = i + int(offset) - STEPS_PER_DAY
        if 0 <= target < len(readings) and readings[target].valid:
            t_out[k] = now.t_out + readings[target].t_out - readings[base].t_out
            rh_out[k] = float(np.clip(now.rh_out + readings[target].rh_out - readings[base].rh_out, 5.0, 100.0))
            light[k] = readings[target].light
    return t_out, rh_out, light


def stage_cost(cfg: TwinConfig, crop: CropProfile, t: FloatArray, rh: FloatArray, co2: FloatArray, daylight: bool) -> FloatArray:
    if daylight:
        t_low = np.maximum(crop.day_t_min + cfg.band_margin - t, 0.0)
        t_high = np.maximum(t - (crop.day_t_max - cfg.band_margin), 0.0)
        temperature = t_low**2 + t_high**2
        humidity = (np.maximum(rh - crop.rh_max, 0.0) / 5.0) ** 2 + (np.maximum(crop.rh_min - rh, 0.0) / 5.0) ** 2
        carbon = (np.maximum(crop.co2_min - co2, 0.0) / 50.0) ** 2
    else:
        temperature = cfg.night_weight * np.maximum(crop.night_t_min + cfg.band_margin - t, 0.0) ** 2
        humidity = (np.maximum(rh - crop.disease_rh, 0.0) / 5.0) ** 2
        carbon = np.zeros_like(t)
    frost = cfg.frost_weight * np.maximum(crop.frost_t + 1.0 - t, 0.0) ** 2
    return np.asarray(temperature + cfg.rh_weight * humidity + cfg.co2_weight * carbon + frost, dtype=np.float64)


def cold_cost(cfg: TwinConfig, crop: CropProfile, t: FloatArray, daylight: bool) -> FloatArray:
    """Cost of being too cold only: used after the farmer wakes, when heat can still be vented but lost heat cannot be recovered."""
    floor = crop.day_t_min if daylight else crop.night_t_min
    below = np.maximum(floor + cfg.band_margin - t, 0.0)
    frost = cfg.frost_weight * np.maximum(crop.frost_t + 1.0 - t, 0.0) ** 2
    return np.asarray(below**2 + frost, dtype=np.float64)


def plan_segments(steps_until_sleep: int, night_steps: int) -> NDArray[np.int64]:
    """Which decision each plan step belongs to: 0 = act now, 1 = later today, 2 = overnight, 3 = next morning.

    A farmer who goes to sleep within the next half hour cannot change anything until morning,
    so the first decision then covers the night as well. After waking the farmer can act again;
    the plan assumes MORNING_SETTING then and scores those steps with cold_cost only.
    """
    starts = PLAN_STARTS
    wake = steps_until_sleep + night_steps
    if steps_until_sleep <= STEPS_PER_PLAN_STEP:
        segments = np.where(starts < wake, 0, MORNING_SEGMENT)
    else:
        segments = np.where(
            starts < STEPS_PER_PLAN_STEP, 0, np.where(starts < steps_until_sleep, 1, np.where(starts < wake, 2, MORNING_SEGMENT))
        )
    return segments.astype(np.int64)


def make_twin_advisor(
    nominal: GreenhouseParams,
    crop: CropProfile,
    site: Site,
    t_far_ground: float,
    cfg: TwinConfig,
    calibrator: Calibrator | None,
    corrector: Corrector | None,
    recorder: list[PredictionRecord] | None = None,
) -> Advisor:
    """Build an advisor closure. `t_far_ground` comes from long-run climate the installer would know.

    When `recorder` is given, every plan appends the physics forecast for the current setting to it.
    """
    pressure = site_pressure(site.elevation_m)
    memory = TwinMemory(
        params=nominal,
        state=State(t_mass=t_far_ground, t_deep=t_far_ground, co2=420.0),
        last_step=-1,
        last_valid_step=-1,
        last_valid_time=None,
        states=[],
        forcing=[],
        settings=[],
    )

    def forcing_steps(times: pd.DatetimeIndex, t_out: FloatArray, rh_out: FloatArray, light: FloatArray) -> list[ForcingStep]:
        cover = tilted_irradiance(times, light, site.latitude, site.longitude, site.utc_offset_hours, nominal.cover_tilt_deg)
        return [
            ForcingStep(
                t_out=float(t_out[k]),
                chi_out=_chi(float(t_out[k]), float(rh_out[k])),
                solar_cover=float(cover[k]),
                solar_horizontal=float(light[k]),
                wind=cfg.assumed_wind,
                cloud=cfg.assumed_cloud,
                pressure_pa=pressure,
                t_far_ground=t_far_ground,
            )
            for k in range(len(times))
        ]

    def sync(ctx: DecisionContext) -> None:
        """Advance the twin to the current step and pull its thermal mass towards the latest reading."""
        readings = ctx.readings
        steps = range(memory.last_step + 1, ctx.step + 1)
        times = pd.DatetimeIndex([ctx.time - pd.Timedelta(seconds=STEP_S * (ctx.step - j)) for j in steps])
        t_out, rh_out, light = np.empty(len(steps)), np.empty(len(steps)), np.empty(len(steps))
        for k, j in enumerate(steps):
            r = readings[j]
            if r.valid:
                t_out[k], rh_out[k], light[k] = r.t_out, r.rh_out, r.light
            else:
                ft, fr, fl = outdoor_forecast(readings, j, np.array([0], dtype=np.int64))
                t_out[k], rh_out[k], light[k] = ft[0], fr[0], fl[0]
        action = Action(ctx.current.vent, ctx.current.blanket)
        state = memory.state
        for k, (j, f) in enumerate(zip(steps, forcing_steps(times, t_out, rh_out, light), strict=True)):
            memory.states.append(state)
            memory.forcing.append(f)
            memory.settings.append(ctx.current)
            next_state, climate = step(memory.params, state, f, action, STEP_S)
            r = readings[j]
            if r.valid:
                _, probe = step(memory.params, replace(state, t_mass=float(state.t_mass) + 1.0), f, action, STEP_S)
                sensitivity = max(float(probe.t_air) - float(climate.t_air), 0.05)
                correction = float(np.clip(cfg.mass_gain * (r.t_in - float(climate.t_air)) / sensitivity, -3.0, 3.0))
                next_state = replace(next_state, t_mass=float(next_state.t_mass) + correction, co2=r.co2_in)
                memory.last_valid_step = j
                memory.last_valid_time = times[k]
            state = next_state
        memory.state = state
        memory.last_step = ctx.step

    def maybe_recalibrate(ctx: DecisionContext) -> None:
        if calibrator is None or ctx.time.hour != 0 or ctx.time.minute >= 30:
            return
        if len(memory.states) < CALIBRATION_WINDOW_STEPS:
            return
        start = len(memory.states) - CALIBRATION_WINDOW_STEPS
        window = ReplayWindow(
            start_state=memory.states[start],
            forcing=memory.forcing[start:],
            settings=memory.settings[start:],
            readings=ctx.readings[start : ctx.step + 1],
        )
        memory.params = calibrator(memory.params, window)

    def plan(ctx: DecisionContext) -> tuple[Setting, Trajectory, Trajectory]:
        """Receding-horizon search over setting sequences: next 30 min, rest of the farmer's day, night."""
        segment = plan_segments(ctx.steps_until_farmer_unavailable, ctx.farmer_night_steps)
        n_plan = len(PLAN_OFFSETS)
        present = sorted(set(segment.tolist()) - {MORNING_SEGMENT})
        sequences = list(product(CANDIDATES, repeat=len(present)))
        choice = np.array(list(product(range(len(CANDIDATES)), repeat=len(present))), dtype=np.int64)
        candidate_vent = np.array([c.vent for c in CANDIDATES])
        candidate_blanket = np.array([c.blanket for c in CANDIDATES])
        vent = np.full((n_plan, len(sequences)), MORNING_SETTING.vent)
        blanket = np.full((n_plan, len(sequences)), MORNING_SETTING.blanket)
        for column, seg in enumerate(present):
            rows = segment == seg
            vent[rows] = candidate_vent[choice[:, column]][None, :]
            blanket[rows] = candidate_blanket[choice[:, column]][None, :]
        t_out, rh_out, light = outdoor_forecast(ctx.readings, ctx.step, PLAN_STARTS)
        times = pd.DatetimeIndex([ctx.time + pd.Timedelta(seconds=STEP_S * int(o)) for o in PLAN_STARTS])
        n_seq = len(sequences)
        state = State(
            t_mass=np.full(n_seq, float(memory.state.t_mass)),
            t_deep=np.full(n_seq, float(memory.state.t_deep)),
            co2=np.full(n_seq, float(memory.state.co2)),
        )
        t_path, rh_path, co2_path, growth = (np.empty((n_plan, n_seq)) for _ in range(4))
        for k, f in enumerate(forcing_steps(times, t_out, rh_out, light)):
            action = Action(vent=vent[k], blanket=blanket[k])
            state, climate = step(memory.params, state, f, action, float(PLAN_DURATIONS_S[k]))
            t_path[k], rh_path[k], co2_path[k] = climate.t_air, climate.rh, climate.co2
            growth[k] = climate.gross_photosynthesis
        features = PlanFeatures(
            time=ctx.time,
            reading=ctx.readings[memory.last_valid_step],
            vent=vent[0],
            blanket=blanket[0],
            t_pred=t_path[1:3].copy(),
            rh_pred=rh_path[1:3].copy(),
        )
        if recorder is not None:
            keep = next(j for j, seq in enumerate(sequences) if all(s == ctx.current for s in seq))
            recorder.append(
                PredictionRecord(
                    step=ctx.step,
                    features=replace(
                        features,
                        vent=features.vent[[keep]],
                        blanket=features.blanket[[keep]],
                        t_pred=features.t_pred[:, [keep]],
                        rh_pred=features.rh_pred[:, [keep]],
                    ),
                )
            )
        if corrector is not None:
            t_correction, rh_correction = corrector(features)
            t_path[1:4] += CORRECTION_WEIGHTS[:, None] * t_correction[[0, 1, 1]]
            rh_path[1:4] += CORRECTION_WEIGHTS[:, None] * rh_correction[[0, 1, 1]]
            rh_path = np.clip(rh_path, 0.0, 100.0)
        cost = np.zeros(n_seq)
        for k in range(n_plan):
            weight = float(PLAN_DURATIONS_S[k] / PLAN_STEP_S)
            daylight = bool(light[k] > DAYLIGHT_W)
            if segment[k] == MORNING_SEGMENT:
                cost += weight * cold_cost(cfg, crop, t_path[k], daylight)
            else:
                cost += weight * stage_cost(cfg, crop, t_path[k], rh_path[k], co2_path[k], daylight)
                cost -= weight * cfg.growth_weight * growth[k]
        first = [seq[0] for seq in sequences]
        cost += cfg.switch_cost * np.array(
            [sum(x != y for x, y in zip((ctx.current, *seq), seq, strict=False)) for seq in sequences], dtype=np.float64
        )
        best = int(np.argmin(cost))
        waiting = [j for j, s in enumerate(first) if s == ctx.current]
        wait_best = waiting[int(np.argmin(cost[waiting]))] if waiting else best

        def trajectory(index: int) -> Trajectory:
            shown = slice(0, EXPLANATION_STEPS)
            return Trajectory(times[shown], t_path[shown, index], rh_path[shown, index], co2_path[shown, index])

        return first[best], trajectory(wait_best), trajectory(best)

    def advise(ctx: DecisionContext) -> Advice:
        sync(ctx)
        maybe_recalibrate(ctx)
        if memory.last_valid_step < 0:
            return Advice(Status.OK, None, "")
        if ctx.step - memory.last_valid_step > cfg.offline_after_steps:
            if cfg.reports_offline and memory.last_valid_time is not None:
                return Advice(Status.OFFLINE, None, offline_message(memory.last_valid_time))
            return Advice(Status.OK, None, "")
        if ctx.steps_until_farmer_unavailable == 0:
            return Advice(Status.OK, None, "")
        chosen, keep, change = plan(ctx)
        if chosen == ctx.current:
            return Advice(Status.OK, None, "")
        return Advice(Status.OK, chosen, explain(crop, ctx.current, chosen, keep, change))

    return advise

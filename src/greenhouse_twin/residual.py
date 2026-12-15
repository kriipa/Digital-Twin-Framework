"""Hybrid twin: LightGBM models that learn what the physics forecast gets wrong in this greenhouse.

Training data come from a commissioning period: the physics-only twin runs the greenhouse and
logs its 30- and 60-minute forecasts (PredictionRecord); afterwards each forecast is paired with
the sensor reading that actually followed. Only forecasts for a setting that then stayed
unchanged for the next hour are usable, because only those were tested by reality.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from greenhouse_twin.gbm import LIGHTGBM_PARAMS
from greenhouse_twin.simulate import SimulationLog
from greenhouse_twin.twin import Corrector, PlanFeatures, PredictionRecord

FloatArray = NDArray[np.float64]
HORIZON_STEPS: tuple[int, int] = (3, 6)
MAX_CORRECTION_T = 4.0
MAX_CORRECTION_RH = 15.0


@dataclass(frozen=True)
class ResidualModels:
    """Boosters for temperature and RH corrections at +30 and +60 minutes."""

    t_30: lgb.Booster
    t_60: lgb.Booster
    rh_30: lgb.Booster
    rh_60: lgb.Booster


def feature_matrix(f: PlanFeatures) -> FloatArray:
    n = len(f.vent)
    hour = f.time.hour + f.time.minute / 60.0
    day = 2.0 * np.pi * f.time.day_of_year / 365.0
    columns = [
        np.full(n, np.sin(2.0 * np.pi * hour / 24.0)),
        np.full(n, np.cos(2.0 * np.pi * hour / 24.0)),
        np.full(n, np.sin(day)),
        np.full(n, np.cos(day)),
        np.full(n, f.reading.t_in),
        np.full(n, f.reading.rh_in),
        np.full(n, f.reading.t_out),
        np.full(n, f.reading.light),
        f.vent,
        f.blanket,
        f.t_pred[0],
        f.t_pred[1],
        f.rh_pred[0],
        f.rh_pred[1],
        f.t_pred[0] - f.reading.t_in,
        f.rh_pred[0] - f.reading.rh_in,
    ]
    return np.column_stack(columns)


@dataclass(frozen=True)
class TrainingSet:
    features: FloatArray
    targets: FloatArray


def training_set(records: Sequence[PredictionRecord], log: SimulationLog) -> TrainingSet:
    frame = log.frame
    s_t = frame["s_t_in"].to_numpy()
    s_rh = frame["s_rh_in"].to_numpy()
    vent = frame["vent"].to_numpy()
    blanket = frame["blanket"].to_numpy()
    rows, targets = [], []
    longest = max(HORIZON_STEPS)
    for record in records:
        i = record.step
        if i + longest >= len(frame):
            continue
        window = slice(i + 1, i + longest + 1)
        same = np.all(vent[window] == record.features.vent[0]) and np.all(blanket[window] == record.features.blanket[0])
        future = [i + h for h in HORIZON_STEPS]
        if not same or np.isnan(s_t[future]).any() or np.isnan(s_rh[future]).any():
            continue
        rows.append(feature_matrix(record.features)[0])
        targets.append(
            [
                s_t[future[0]] - record.features.t_pred[0, 0],
                s_t[future[1]] - record.features.t_pred[1, 0],
                s_rh[future[0]] - record.features.rh_pred[0, 0],
                s_rh[future[1]] - record.features.rh_pred[1, 0],
            ]
        )
    return TrainingSet(features=np.array(rows), targets=np.array(targets))


def fit_residual_models(data: TrainingSet, seed: int) -> ResidualModels:
    """Time-ordered 80/20 split: the last fifth of the commissioning period early-stops each booster."""
    split = int(0.8 * len(data.features))
    boosters = []
    for j in range(data.targets.shape[1]):
        train = lgb.Dataset(data.features[:split], data.targets[:split, j])
        valid = lgb.Dataset(data.features[split:], data.targets[split:, j], reference=train)
        boosters.append(
            lgb.train(
                {**LIGHTGBM_PARAMS, "seed": seed, "learning_rate": 0.05, "min_data_in_leaf": 30},
                train,
                num_boost_round=2000,
                valid_sets=[valid],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        )
    return ResidualModels(*boosters)


def residual_skill(models: ResidualModels, data: TrainingSet) -> pd.DataFrame:
    """RMSE of the physics forecast with and without correction, on the held-out last fifth."""
    split = int(0.8 * len(data.features))
    held_out = data.features[split:]
    rows = []
    for j, (name, booster) in enumerate(zip(("t_30", "t_60", "rh_30", "rh_60"), (models.t_30, models.t_60, models.rh_30, models.rh_60), strict=True)):
        raw = data.targets[split:, j]
        corrected = raw - booster.predict(held_out, num_iteration=booster.best_iteration)
        rows.append({"output": name, "physics_rmse": float(np.sqrt(np.mean(raw**2))), "hybrid_rmse": float(np.sqrt(np.mean(corrected**2)))})
    return pd.DataFrame(rows)


def make_corrector(models: ResidualModels) -> Corrector:
    def predict(booster: lgb.Booster, x: FloatArray, limit: float) -> FloatArray:
        return np.clip(np.asarray(booster.predict(x, num_iteration=booster.best_iteration), dtype=np.float64), -limit, limit)

    def correct(features: PlanFeatures) -> tuple[FloatArray, FloatArray]:
        x = feature_matrix(features)
        t = np.vstack([predict(models.t_30, x, MAX_CORRECTION_T), predict(models.t_60, x, MAX_CORRECTION_T)])
        rh = np.vstack([predict(models.rh_30, x, MAX_CORRECTION_RH), predict(models.rh_60, x, MAX_CORRECTION_RH)])
        return t, rh

    return correct

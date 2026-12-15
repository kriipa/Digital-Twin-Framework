"""Shared pieces of the short-horizon forecast benchmark: targets, features, splits and scores.

LightGBM lives in gbm.py and the LSTM in lstm.py. Torch and LightGBM bundle separate OpenMP
runtimes on macOS that abort when loaded into one process, so each family runs in its own.

All models predict the change from the current reading, so persistence is the zero forecast and
every model's skill is measured against it. Data are 10-minute series with a time-ordered
train / calibration / test split.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

SERIES: tuple[str, ...] = ("t_in", "rh_in", "t_out", "rh_out", "wind", "light", "vent")
TARGETS: tuple[str, ...] = ("t_in", "rh_in")
HORIZONS_STEPS: tuple[int, ...] = (3, 6)
LAGS_STEPS: tuple[int, ...] = (1, 2, 3, 6, 12, 18)
WINDOW_STEPS = 36


@dataclass(frozen=True)
class SeriesDataset:
    """A regular 10-minute series with columns SERIES, a validity mask and split labels."""

    name: str
    frame: pd.DataFrame
    valid: BoolArray
    split: NDArray[np.str_]


@dataclass(frozen=True)
class ForecastScore:
    dataset: str
    model: str
    seed: int
    target: str
    horizon_min: int
    rmse: float
    mae: float
    r2: float
    skill_vs_persistence: float
    n_test: int


def output_names() -> list[str]:
    return [f"{t}_{h}" for t in TARGETS for h in HORIZONS_STEPS]


def hour_features(index: pd.DatetimeIndex) -> tuple[FloatArray, FloatArray]:
    hours = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    angle = 2.0 * np.pi * hours / 24.0
    return np.sin(angle), np.cos(angle)


def targets_matrix(data: SeriesDataset) -> tuple[FloatArray, BoolArray]:
    """Change in each target at each horizon, and the samples whose whole window and targets are valid."""
    n = len(data.frame)
    deltas = np.full((n, len(TARGETS) * len(HORIZONS_STEPS)), np.nan)
    ok = data.valid & data.frame[list(SERIES)].notna().all(axis=1).to_numpy()
    usable = ok.copy()
    column = 0
    for target in TARGETS:
        values = data.frame[target].to_numpy(dtype=np.float64)
        for h in HORIZONS_STEPS:
            future = np.full(n, np.nan)
            future[:-h] = values[h:]
            deltas[:, column] = future - values
            future_ok = np.zeros(n, dtype=np.bool_)
            future_ok[:-h] = ok[h:]
            usable &= future_ok
            column += 1
    past_ok = pd.Series(ok).rolling(WINDOW_STEPS, min_periods=WINDOW_STEPS).min().fillna(0).to_numpy().astype(np.bool_)
    usable &= past_ok
    usable &= ~np.isnan(deltas).any(axis=1)
    return deltas, usable


def tabular_features(data: SeriesDataset) -> FloatArray:
    frame = data.frame
    columns: list[FloatArray] = []
    for name in SERIES:
        columns.append(frame[name].to_numpy(dtype=np.float64))
    for name in ("t_in", "rh_in", "light", "t_out"):
        values = frame[name].to_numpy(dtype=np.float64)
        for lag in LAGS_STEPS:
            lagged = np.full(len(values), np.nan)
            lagged[lag:] = values[:-lag]
            columns.append(values - lagged)
    vent = frame["vent"].to_numpy(dtype=np.float64)
    vent_lag = np.full(len(vent), np.nan)
    vent_lag[3:] = vent[:-3]
    columns.append(vent - vent_lag)
    columns.append(frame["t_in"].to_numpy(dtype=np.float64) - frame["t_out"].to_numpy(dtype=np.float64))
    sin, cos = hour_features(pd.DatetimeIndex(frame.index))
    columns.extend([sin, cos])
    return np.column_stack(columns)


def _scores(
    dataset: str, model: str, seed: int, predicted: FloatArray, actual_delta: FloatArray, current: FloatArray
) -> list[ForecastScore]:
    scores = []
    for j, name in enumerate(output_names()):
        target, horizon = name.rsplit("_", 1)
        actual = current[:, TARGETS.index(target)] + actual_delta[:, j]
        forecast = current[:, TARGETS.index(target)] + predicted[:, j]
        error = forecast - actual
        rmse = float(np.sqrt(np.mean(error**2)))
        persistence_rmse = float(np.sqrt(np.mean(actual_delta[:, j] ** 2)))
        scores.append(
            ForecastScore(
                dataset=dataset,
                model=model,
                seed=seed,
                target=target,
                horizon_min=int(horizon) * 10,
                rmse=rmse,
                mae=float(np.mean(np.abs(error))),
                r2=float(1.0 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2)),
                skill_vs_persistence=1.0 - rmse / persistence_rmse,
                n_test=len(actual),
            )
        )
    return scores


@dataclass(frozen=True)
class PreparedData:
    deltas: FloatArray
    train: BoolArray
    calib: BoolArray
    test_rows: NDArray[np.int64]
    current: FloatArray


def prepare(data: SeriesDataset) -> PreparedData:
    deltas, usable = targets_matrix(data)
    test_rows = np.flatnonzero(usable & (data.split == "test"))
    return PreparedData(
        deltas=deltas,
        train=usable & (data.split == "train"),
        calib=usable & (data.split == "calib"),
        test_rows=test_rows,
        current=data.frame[list(TARGETS)].to_numpy(dtype=np.float64)[test_rows],
    )


def score_predictions(data: SeriesDataset, prepared: PreparedData, model: str, seed: int, predicted: FloatArray) -> list[ForecastScore]:
    return _scores(data.name, model, seed, predicted, prepared.deltas[prepared.test_rows], prepared.current)


def persistence_scores(data: SeriesDataset, prepared: PreparedData) -> list[ForecastScore]:
    actual = prepared.deltas[prepared.test_rows]
    return score_predictions(data, prepared, "persistence", 0, np.zeros_like(actual))

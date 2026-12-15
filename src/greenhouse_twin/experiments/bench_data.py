"""Datasets for the forecast benchmark: two measured greenhouses and the simulated Humla greenhouse."""

import numpy as np
import pandas as pd

from greenhouse_twin.forecasting import SeriesDataset
from greenhouse_twin.paths import RESULTS_DIR
from greenhouse_twin.real_data import REAL_DATASETS, load_real

BENCHMARK_SEEDS: tuple[int, ...] = (0, 1, 2)
HUMLA_SENSOR_LOG = RESULTS_DIR / "humla_sim_sensor_log.parquet"
HUMLA_SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2019-01-01", "2021-12-31"),
    "calib": ("2022-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2024-12-31"),
}


def load_humla_sim() -> SeriesDataset:
    frame = pd.read_parquet(HUMLA_SENSOR_LOG)
    split = np.full(len(frame), "none", dtype=object)
    for name, (start, end) in HUMLA_SPLITS.items():
        split[(frame.index >= start) & (frame.index < pd.Timestamp(end) + pd.Timedelta(days=1))] = name
    return SeriesDataset(
        name="humla_sim",
        frame=frame[["t_in", "rh_in", "t_out", "rh_out", "wind", "light", "vent"]],
        valid=frame["valid"].to_numpy().astype(np.bool_),
        split=split.astype(np.str_),
    )


def benchmark_datasets() -> list[SeriesDataset]:
    return [load_real(name) for name in REAL_DATASETS] + [load_humla_sim()]

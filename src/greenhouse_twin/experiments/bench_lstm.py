"""LSTM forecast scores on every benchmark dataset (separate process from LightGBM, see forecasting.py)."""

from dataclasses import asdict

import pandas as pd
import torch

from greenhouse_twin.experiments.bench_data import BENCHMARK_SEEDS, benchmark_datasets
from greenhouse_twin.forecasting import prepare, score_predictions
from greenhouse_twin.lstm import fit_lstm, predict_lstm
from greenhouse_twin.paths import RESULTS_DIR


def main() -> None:
    torch.set_num_threads(8)
    rows = []
    for data in benchmark_datasets():
        prepared = prepare(data)
        for seed in BENCHMARK_SEEDS:
            model = fit_lstm(data, prepared.deltas, prepared.train, prepared.calib, seed)
            rows += score_predictions(data, prepared, "lstm", seed, predict_lstm(model, data, prepared.test_rows))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in rows]).to_csv(RESULTS_DIR / "forecast_lstm.csv", index=False)


if __name__ == "__main__":
    main()

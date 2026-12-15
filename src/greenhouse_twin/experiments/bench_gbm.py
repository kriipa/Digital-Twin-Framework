"""LightGBM and persistence forecast scores on every benchmark dataset."""

from dataclasses import asdict

import pandas as pd

from greenhouse_twin.experiments.bench_data import BENCHMARK_SEEDS, benchmark_datasets
from greenhouse_twin.forecasting import persistence_scores, prepare, score_predictions, tabular_features
from greenhouse_twin.gbm import fit_lightgbm, predict_lightgbm
from greenhouse_twin.paths import RESULTS_DIR


def main() -> None:
    rows = []
    for data in benchmark_datasets():
        prepared = prepare(data)
        features = tabular_features(data)
        rows += persistence_scores(data, prepared)
        for seed in BENCHMARK_SEEDS:
            models = fit_lightgbm(features, prepared.deltas, prepared.train, prepared.calib, seed)
            rows += score_predictions(data, prepared, "lightgbm", seed, predict_lightgbm(models, features[prepared.test_rows]))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in rows]).to_csv(RESULTS_DIR / "forecast_gbm.csv", index=False)


if __name__ == "__main__":
    main()

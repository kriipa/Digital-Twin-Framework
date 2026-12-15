"""Gradient-boosted regression (LightGBM) forecasters."""

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

LIGHTGBM_PARAMS: dict[str, float | int | str] = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "lambda_l2": 1.0,
    "verbosity": -1,
}


def fit_lightgbm(features: FloatArray, deltas: FloatArray, train: BoolArray, calib: BoolArray, seed: int) -> list[lgb.Booster]:
    """One booster per output column, early-stopped on the calibration split."""
    models = []
    for j in range(deltas.shape[1]):
        train_set = lgb.Dataset(features[train], deltas[train, j])
        calib_set = lgb.Dataset(features[calib], deltas[calib, j], reference=train_set)
        booster = lgb.train(
            {**LIGHTGBM_PARAMS, "seed": seed},
            train_set,
            num_boost_round=3000,
            valid_sets=[calib_set],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        models.append(booster)
    return models


def predict_lightgbm(models: list[lgb.Booster], features: FloatArray) -> FloatArray:
    return np.column_stack([np.asarray(m.predict(features, num_iteration=m.best_iteration), dtype=np.float64) for m in models])

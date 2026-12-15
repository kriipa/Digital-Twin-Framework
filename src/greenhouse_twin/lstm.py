"""LSTM sequence forecaster over a 6-hour window of 10-minute readings."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import nn

from greenhouse_twin.forecasting import SERIES, WINDOW_STEPS, SeriesDataset, hour_features

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class SequenceForecaster(nn.Module):
    def __init__(self, n_inputs: int, n_outputs: int, hidden: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        result: torch.Tensor = self.head(output[:, -1, :])
        return result


@dataclass(frozen=True)
class LstmModel:
    network: SequenceForecaster
    input_mean: FloatArray
    input_std: FloatArray
    output_scale: FloatArray


def _sequence_inputs(data: SeriesDataset) -> FloatArray:
    sin, cos = hour_features(pd.DatetimeIndex(data.frame.index))
    base = data.frame[list(SERIES)].to_numpy(dtype=np.float64)
    return np.column_stack([base, sin, cos])


def _windows(inputs: FloatArray, rows: NDArray[np.int64]) -> FloatArray:
    offsets = np.arange(-WINDOW_STEPS + 1, 1)
    return np.asarray(inputs[rows[:, None] + offsets[None, :]], dtype=np.float64)


def fit_lstm(
    data: SeriesDataset, deltas: FloatArray, train: BoolArray, calib: BoolArray, seed: int, max_epochs: int = 60
) -> LstmModel:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    inputs = np.nan_to_num(_sequence_inputs(data))
    train_rows = np.flatnonzero(train)
    calib_rows = np.flatnonzero(calib)
    mean = inputs[train_rows].mean(axis=0)
    std = inputs[train_rows].std(axis=0) + 1e-6
    scaled = (inputs - mean) / std
    out_scale = deltas[train_rows].std(axis=0) + 1e-6
    x_calib = torch.tensor(_windows(scaled, calib_rows), dtype=torch.float32)
    y_calib = torch.tensor(deltas[calib_rows] / out_scale, dtype=torch.float32)
    network = SequenceForecaster(inputs.shape[1], deltas.shape[1], hidden=64)
    optimiser = torch.optim.Adam(network.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best_state = {k: v.clone() for k, v in network.state_dict().items()}
    best_loss = float("inf")
    patience = 0
    for _ in range(max_epochs):
        network.train()
        order = rng.permutation(train_rows)
        for start in range(0, len(order), 256):
            rows = order[start : start + 256]
            x = torch.tensor(_windows(scaled, rows), dtype=torch.float32)
            y = torch.tensor(deltas[rows] / out_scale, dtype=torch.float32)
            optimiser.zero_grad()
            loss = loss_fn(network(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
        network.eval()
        with torch.no_grad():
            calib_loss = float(loss_fn(network(x_calib), y_calib))
        if calib_loss < best_loss - 1e-4:
            best_loss = calib_loss
            best_state = {k: v.clone() for k, v in network.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 8:
                break
    network.load_state_dict(best_state)
    network.eval()
    return LstmModel(network=network, input_mean=mean, input_std=std, output_scale=out_scale)


def predict_lstm(model: LstmModel, data: SeriesDataset, rows: NDArray[np.int64]) -> FloatArray:
    scaled = (np.nan_to_num(_sequence_inputs(data)) - model.input_mean) / model.input_std
    predictions = []
    with torch.no_grad():
        for start in range(0, len(rows), 4096):
            x = torch.tensor(_windows(scaled, rows[start : start + 4096]), dtype=torch.float32)
            predictions.append(model.network(x).numpy().astype(np.float64))
    return np.concatenate(predictions) * model.output_scale

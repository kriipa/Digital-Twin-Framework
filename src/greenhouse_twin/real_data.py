"""Measured greenhouse climate series used to test the forecasters on real data.

- agc1_ref: Autonomous Greenhouse Challenge 2018, Reference compartment run by expert growers,
  Wageningen (4TU doi:10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a, CC0).
- kangwon: plastic greenhouse in Gangwon province, Korea (Mendeley doi:10.17632/mwg293k2r9.2, CC BY 4.0).

Both arrive as 10-minute tables with train / calib / test splits from the Zenodo record
doi:10.5281/zenodo.23754796.
"""

import numpy as np
import pandas as pd

from greenhouse_twin.forecasting import SeriesDataset
from greenhouse_twin.paths import REAL_GREENHOUSE_DIR

COLUMN_MAP: dict[str, str] = {
    "T_in": "t_in",
    "RH_in": "rh_in",
    "T_out": "t_out",
    "RH_out": "rh_out",
    "WS_out": "wind",
    "Light_out": "light",
    "Vent": "vent",
}
REAL_DATASETS: tuple[str, ...] = ("agc1_ref", "kangwon")


def load_real(name: str) -> SeriesDataset:
    raw = pd.read_parquet(REAL_GREENHOUSE_DIR / f"{name}.parquet")
    frame = raw[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).astype("float64")
    return SeriesDataset(
        name=name,
        frame=frame,
        valid=raw["valid"].to_numpy().astype(np.bool_),
        split=raw["split"].to_numpy().astype(np.str_),
    )

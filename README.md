# Greenhouse digital twin for Karnali

Prototype for the thesis *Digital Twin Framework for High-Altitude Greenhouse Optimisation in Karnali Province, Nepal*.
It simulates a passive solar greenhouse at Simikot (Humla, about 2,950 m), a smallholder who runs it, and four ways of
helping that farmer: none (their own routine), sensor threshold alerts, and a digital twin with or without
self-calibration and a machine-learning correction.

## What is modelled

| Part | Module | Notes |
|---|---|---|
| Weather | `weather.py` | ERA5 hourly 2019-2024 via the Open-Meteo archive API, lapse-rate corrected to site elevation |
| Sun on the cover | `solar.py` | Erbs diffuse split, isotropic sky, south-facing tilt |
| Greenhouse physics | `physics.py` | Thermal mass and deep soil states, quasi-steady air heat and moisture balance, CO2 with photosynthesis, altitude via surface pressure |
| Designs | `designs.py` | HARS (measured, used for calibration) and the RIDS-Nepal family-sized design (managed by the twin) |
| Calibration | `calibration.py` | MAP fit of HARS to Fuller & Zahnd (2012): +7.5 C mid-January, soil at 600 mm at least 10.3 C, winter nights below 5 C, summer days above 30 C |
| Crop | `crop.py` | Spinach bands: day 12-25 C, night at least 4 C, RH 50-85 %, CO2 at least 300 ppm |
| Sensors | `sensors.py` | SHT31 / MH-Z19-class noise and resolution, power cuts, biased sensor |
| Farmer | `farmer.py` | Awake 06:00-20:00, routine visits at 08:00, 12:00, 15:00, 17:30, judges temperature by feel, follows 85 % of alerts after 10-30 min |
| Threshold alerts | `reactive.py` | Sensor rules, no model, no forecast |
| Digital twin | `twin.py` | State sync with the sensors, 24-hour receding-horizon plan over the farmer's six settings, offline outdoor forecast, offline notice when the sensor goes quiet |
| Self-calibration | `online_calibration.py` | Nightly re-fit of transmittance, cover heat loss and canopy conductance on the last 72 h |
| ML correction | `residual.py` | LightGBM learns the physics forecast's 30/60-minute errors from a commissioning year |
| Explanations | `explain.py` | One or two plain sentences per alert, built from the twin's own forecast |
| Forecast benchmark | `forecasting.py`, `gbm.py`, `lstm.py` | Persistence vs LightGBM vs LSTM, 30 and 60 min ahead, on two real greenhouses and the simulated one |
| Metrics | `metrics.py` | H1 share (daylight hours with T, RH and CO2 all in band), frost and heat hours, degree-hours, net assimilation, alerts per day |

Real greenhouse data for the forecast benchmark come from Zenodo record 10.5281/zenodo.23754796: the Autonomous
Greenhouse Challenge 2018 Reference compartment (Wageningen, CC0) and a plastic greenhouse in Gangwon, Korea (CC BY 4.0).

## Evaluation protocol

- The twin knows only the greenhouse *design*. Each simulated greenhouse is a perturbed copy (seeds 1-5, about 15 %
  spread in heat loss, transmittance, leakage, thermal mass, ventilation and crop parameters), so the twin always
  manages a greenhouse it does not know exactly.
- 2021 tunes the twin's cost weights, 2022 is the commissioning year for the ML correction, 2023-2024 is the test.
- Every run starts 30 days early so soil and thermal mass settle.

## Running

```sh
uv sync
uv run python -m greenhouse_twin.weather               # download and cache ERA5 for Simikot and Jumla
uv run python -m greenhouse_twin.calibration           # fit HARS -> results/calibration.json
uv run python -m greenhouse_twin.experiments.run tune
uv run python -m greenhouse_twin.experiments.run commission
uv run python -m greenhouse_twin.experiments.run main
uv run python -m greenhouse_twin.experiments.run compliance
uv run python -m greenhouse_twin.experiments.run faults
uv run python -m greenhouse_twin.experiments.run site
uv run python -m greenhouse_twin.experiments.run sensorlog
uv run python -m greenhouse_twin.experiments.run ceiling
uv run python -m greenhouse_twin.experiments.run bands      # rescores main traces against narrower and wider crop bands
uv run python -m greenhouse_twin.experiments.bench_gbm
uv run python -m greenhouse_twin.experiments.bench_lstm
uv run python -m greenhouse_twin.experiments.report    # results/summary.md and results/figures/
uv run python -m greenhouse_twin.experiments.diagrams  # method and architecture diagrams in results/figures/
uv run pytest
```

LightGBM and PyTorch ship separate OpenMP runtimes on macOS that abort when loaded together, so the two forecast
families run as separate commands.

## Limitations

- No field data from a Karnali greenhouse beyond the figures in Fuller & Zahnd (2012); the calibration checks plausibility,
  it does not validate the model. The fit misses three targets: mid-January air excess 8.45 C (target 7.5),
  deep soil minimum 8.9 C (target 10.3) and the summer hot-day maximum 28.8 C (target above 30).
- ERA5 at 0.25 degrees smooths mountain weather; it was not bias-corrected against a DHM station.
- Geometry the paper does not state (glazed area, vent area, wall height) is assumed.
- UV, soil water and crop development are not modelled. Net CO2 assimilation stands in for growth.
- The farmer model is a set of assumptions, not observed behaviour.
- The spinach bands are assumed, not taken from a horticultural source. The `bands` stage shows the cost: the H1 share
  runs 0.37 / 0.71 / 0.90 for the self-calibrating twin on narrow / stated / wide bands, while the ranking of the five
  approaches holds in all three.
- The twin trusts its temperature sensor. A +3 C bias removes most of its lead over threshold alerts.

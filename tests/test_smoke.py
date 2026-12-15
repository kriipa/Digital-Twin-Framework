import numpy as np

from greenhouse_twin.advice import Status
from greenhouse_twin.crop import SPINACH
from greenhouse_twin.farmer import FarmerSpec
from greenhouse_twin.forcing import build_forcing
from greenhouse_twin.metrics import score
from greenhouse_twin.online_calibration import recalibrate
from greenhouse_twin.physics import GreenhouseParams, perturb
from greenhouse_twin.sensors import SensorFaults, SensorSpec, no_faults
from greenhouse_twin.simulate import simulate
from greenhouse_twin.twin import TwinConfig, make_twin_advisor
from greenhouse_twin.weather import SIMIKOT, load_weather


def test_twin_closed_loop_on_real_weather() -> None:
    nominal = GreenhouseParams()
    forcing = build_forcing(load_weather(SIMIKOT), SIMIKOT, nominal, "2021-01-01", "2021-01-08")
    advisor = make_twin_advisor(nominal, SPINACH, SIMIKOT, forcing.t_far_ground, TwinConfig(), recalibrate, None)
    log = simulate(perturb(nominal, np.random.default_rng(0), 0.15), forcing, FarmerSpec(), advisor, SensorSpec(), no_faults(len(forcing)), 0)

    t_air = log.frame["t_air"].to_numpy()
    assert np.isfinite(t_air).all()
    assert -25.0 < t_air.min() and t_air.max() < 50.0
    assert log.frame["rh"].between(0.0, 100.0).all()
    assert any(e.delivered and e.message for e in log.advice)
    assert 0.0 <= score(log, SPINACH, "2021-01-02", "2021-01-07").in_band_share <= 1.0


def test_twin_reports_offline_during_power_cut() -> None:
    nominal = GreenhouseParams()
    forcing = build_forcing(load_weather(SIMIKOT), SIMIKOT, nominal, "2021-01-01", "2021-01-04")
    outage = np.zeros(len(forcing), dtype=np.bool_)
    outage[200:] = True
    advisor = make_twin_advisor(nominal, SPINACH, SIMIKOT, forcing.t_far_ground, TwinConfig(), None, None)
    log = simulate(nominal, forcing, FarmerSpec(), advisor, SensorSpec(), SensorFaults(outage, 0.0, len(forcing)), 0)

    assert any(e.status is Status.OFFLINE for e in log.advice)

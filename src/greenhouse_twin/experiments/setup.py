"""Shared experiment setup: the managed greenhouse, its plant variants, periods and advisors.

Periods follow a time-ordered protocol:
- 2021: tuning year for the twin's cost weights;
- 2022: commissioning year in which the hybrid twin collects its training data;
- 2023-2024: test years, never seen during tuning or commissioning.
Every run starts 30 days before its scoring window so that soil and thermal mass settle.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from greenhouse_twin.advice import Advisor
from greenhouse_twin.calibration import load_calibrated_hars
from greenhouse_twin.crop import SPINACH
from greenhouse_twin.designs import family_design, shared_from_hars
from greenhouse_twin.farmer import FarmerSpec
from greenhouse_twin.forcing import Forcing, build_forcing
from greenhouse_twin.metrics import Scores, score
from greenhouse_twin.online_calibration import recalibrate
from greenhouse_twin.physics import GreenhouseParams, perturb
from greenhouse_twin.reactive import make_reactive_advisor
from greenhouse_twin.residual import ResidualModels, make_corrector
from greenhouse_twin.sensors import SensorFaults, SensorSpec, no_faults, random_outages
from greenhouse_twin.simulate import STEPS_PER_HOUR, SimulationLog, simulate
from greenhouse_twin.twin import Corrector, PredictionRecord, TwinConfig, make_twin_advisor
from greenhouse_twin.weather import SITES, Site, load_weather

PLANT_SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5)
PLANT_SPREAD = 0.15
WARMUP_DAYS = 30


@dataclass(frozen=True)
class Period:
    name: str
    start: str
    end: str

    @property
    def run_start(self) -> str:
        return (pd.Timestamp(self.start) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")

    @property
    def run_end(self) -> str:
        return (pd.Timestamp(self.end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


TUNING = Period("tuning", "2021-01-01", "2021-12-31")
COMMISSIONING = Period("commissioning", "2022-01-01", "2022-12-31")
TEST = Period("test", "2023-01-01", "2024-12-31")


def nominal_design() -> GreenhouseParams:
    """The family greenhouse as designed, with HARS-calibrated materials: what the twin assumes."""
    return family_design(shared_from_hars(load_calibrated_hars()))


def plant_variant(seed: int, spread: float) -> GreenhouseParams:
    """One 'as built' greenhouse: the design with construction and material differences."""
    return perturb(nominal_design(), np.random.default_rng(seed), spread)


def period_forcing(site: Site, period: Period) -> Forcing:
    return build_forcing(load_weather(site), site, nominal_design(), period.run_start, period.run_end)


@dataclass(frozen=True)
class Faults:
    outages_per_30_days: float = 0.0
    outage_hours: tuple[float, float] = (2.0, 12.0)
    sensor_bias_from: str | None = None
    sensor_bias: float = 0.0


def sensor_faults(faults: Faults, forcing: Forcing, seed: int) -> SensorFaults:
    n = len(forcing)
    if faults.outages_per_30_days == 0.0 and faults.sensor_bias_from is None:
        return no_faults(n)
    rng = np.random.default_rng(seed + 5000)
    outage = random_outages(n, rng, faults.outages_per_30_days, *faults.outage_hours, STEPS_PER_HOUR)
    bias_start = n if faults.sensor_bias_from is None else int(forcing.index.searchsorted(pd.Timestamp(faults.sensor_bias_from)))
    return SensorFaults(outage=outage, t_bias=faults.sensor_bias, bias_start_step=bias_start)


AdvisorFactory = Callable[[Forcing, Site, Corrector | None, list[PredictionRecord] | None], Advisor | None]


def _twin(cfg: TwinConfig, self_calibrating: bool) -> AdvisorFactory:
    def build(forcing: Forcing, site: Site, corrector: Corrector | None, recorder: list[PredictionRecord] | None) -> Advisor:
        return make_twin_advisor(
            nominal_design(), SPINACH, site, forcing.t_far_ground, cfg, recalibrate if self_calibrating else None, corrector, recorder
        )

    return build


def advisor_factories(cfg: TwinConfig) -> dict[str, AdvisorFactory]:
    return {
        "manual": lambda forcing, site, corrector, recorder: None,
        "reactive": lambda forcing, site, corrector, recorder: make_reactive_advisor(SPINACH),
        "twin": _twin(cfg, self_calibrating=False),
        "twin_selfcal": _twin(cfg, self_calibrating=True),
        "twin_hybrid": _twin(cfg, self_calibrating=True),
    }


@dataclass(frozen=True)
class Job:
    controller: str
    plant_seed: int
    site: str = "simikot"
    period: Period = TEST
    farmer: FarmerSpec = field(default_factory=FarmerSpec)
    faults: Faults = field(default_factory=Faults)
    twin: TwinConfig = field(default_factory=TwinConfig)
    plant_spread: float = PLANT_SPREAD
    label: str = "main"


@dataclass(frozen=True)
class JobResult:
    job: Job
    scores: Scores
    log: SimulationLog
    records: list[PredictionRecord]


def run_job(job: Job, residual: ResidualModels | None) -> JobResult:
    site = SITES[job.site]
    forcing = period_forcing(site, job.period)
    corrector = make_corrector(residual) if residual is not None and job.controller == "twin_hybrid" else None
    records: list[PredictionRecord] = []
    advisor = advisor_factories(job.twin)[job.controller](forcing, site, corrector, records)
    log = simulate(
        plant_variant(job.plant_seed, job.plant_spread),
        forcing,
        job.farmer,
        advisor,
        SensorSpec(),
        sensor_faults(job.faults, forcing, job.plant_seed),
        seed=job.plant_seed,
    )
    return JobResult(job=job, scores=score(log, SPINACH, job.period.start, job.period.end), log=log, records=records)

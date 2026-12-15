"""Experiment stages. Run in order: tune, commission, main, compliance, faults, site, ceiling, bands, sensorlog.

    uv run python -m greenhouse_twin.experiments.run <stage>

Each stage writes CSV files to results/ and reads what earlier stages wrote.
"""

import json
import pickle
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import pandas as pd

from greenhouse_twin.advice import Status
from greenhouse_twin.crop import SPINACH, CropProfile
from greenhouse_twin.experiments.bench_data import HUMLA_SENSOR_LOG
from greenhouse_twin.experiments.setup import COMMISSIONING, PLANT_SEEDS, TEST, TUNING, Faults, Job, JobResult, Period, run_job
from greenhouse_twin.farmer import FarmerSpec
from greenhouse_twin.metrics import DAYLIGHT_THRESHOLD_W
from greenhouse_twin.paths import RESULTS_DIR
from greenhouse_twin.residual import ResidualModels, fit_residual_models, residual_skill, training_set
from greenhouse_twin.twin import TwinConfig

WORKERS = 8
TUNED_CONFIG_FILE = RESULTS_DIR / "tuned_twin_config.json"
RESIDUAL_DIR = RESULTS_DIR / "residual_models"
TRACE_DIR = RESULTS_DIR / "traces"
TRACE_COLUMNS = ["t_air", "rh", "co2", "vent", "blanket", "t_out", "solar", "net", "sensor_valid"]
TUNING_GRID: dict[str, tuple[float, ...]] = {
    "growth_weight": (0.1, 0.3, 0.6),
    "switch_cost": (1.0, 2.0, 4.0),
}
TUNING_TOLERANCE = 0.005
COMPLIANCE_LEVELS: tuple[float, ...] = (1.0, 0.85, 0.6, 0.4)
SWEEP_SEEDS: tuple[int, ...] = (1, 2, 3)


def tuned_config() -> TwinConfig:
    stored = json.loads(TUNED_CONFIG_FILE.read_text())
    return TwinConfig(growth_weight=float(stored["growth_weight"]), switch_cost=float(stored["switch_cost"]))


def residual_models(seed: int) -> ResidualModels:
    with (RESIDUAL_DIR / f"plant{seed}.pkl").open("rb") as handle:
        models: ResidualModels = pickle.load(handle)
    return models


def _run(job: Job) -> JobResult:
    residual = residual_models(job.plant_seed) if job.controller == "twin_hybrid" else None
    return run_job(job, residual)


def _row(result: JobResult) -> dict[str, object]:
    job = result.job
    offline_alerts = sum(e.status is Status.OFFLINE for e in result.log.advice)
    return {
        "label": job.label,
        "controller": job.controller,
        "plant_seed": job.plant_seed,
        "site": job.site,
        "period": job.period.name,
        "compliance": job.farmer.compliance,
        "outages_per_30_days": job.faults.outages_per_30_days,
        "sensor_bias": job.faults.sensor_bias,
        "reports_offline": job.twin.reports_offline,
        "offline_notices": offline_alerts,
        **result.scores.as_dict(),
    }


def run_jobs(jobs: Sequence[Job], csv_name: str, keep_traces: bool = False) -> list[JobResult]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(_run, jobs))
    pd.DataFrame([_row(r) for r in results]).to_csv(RESULTS_DIR / csv_name, index=False)
    if keep_traces:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        for r in results:
            name = f"{r.job.label}_{r.job.controller}_plant{r.job.plant_seed}"
            r.log.frame[TRACE_COLUMNS].astype("float32").to_parquet(TRACE_DIR / f"{name}.parquet")
            advice = pd.DataFrame(
                [{"time": e.time, "status": e.status.value, "vent": e.setting.vent if e.setting else None,
                  "blanket": e.setting.blanket if e.setting else None, "delivered": e.delivered, "followed": e.followed,
                  "message": e.message} for e in r.log.advice]
            )
            advice.to_csv(TRACE_DIR / f"{name}_advice.csv", index=False)
    return results


def stage_tune() -> None:
    """Pick the twin's cost weights on 2021: the fewest alerts among settings within TUNING_TOLERANCE of the best H1 share."""
    configs = [TwinConfig(growth_weight=g, switch_cost=s) for g, s in product(TUNING_GRID["growth_weight"], TUNING_GRID["switch_cost"])]
    jobs = [Job("twin_selfcal", seed, period=TUNING, twin=cfg, label="tune") for cfg in configs for seed in SWEEP_SEEDS]
    results = run_jobs(jobs, "tuning_raw.csv")
    rows = [{**{k: getattr(r.job.twin, k) for k in TUNING_GRID}, **r.scores.as_dict()} for r in results]
    summary = pd.DataFrame(rows).groupby(list(TUNING_GRID)).mean().reset_index()
    summary.to_csv(RESULTS_DIR / "tuning.csv", index=False)
    near_best = summary[summary["in_band_share"] >= summary["in_band_share"].max() - TUNING_TOLERANCE]
    best = near_best.sort_values("alerts_per_day").iloc[0]
    TUNED_CONFIG_FILE.write_text(json.dumps({k: float(best[k]) for k in TUNING_GRID}, indent=2))
    print(summary.round(3).to_string())


def stage_commission() -> None:
    cfg = tuned_config()
    jobs = [Job("twin_selfcal", seed, period=COMMISSIONING, twin=cfg, label="commission") for seed in PLANT_SEEDS]
    results = run_jobs(jobs, "commissioning.csv")
    RESIDUAL_DIR.mkdir(parents=True, exist_ok=True)
    skills = []
    for r in results:
        data = training_set(r.records, r.log)
        models = fit_residual_models(data, seed=r.job.plant_seed)
        with (RESIDUAL_DIR / f"plant{r.job.plant_seed}.pkl").open("wb") as handle:
            pickle.dump(models, handle)
        skills.append(residual_skill(models, data).assign(plant_seed=r.job.plant_seed, n_train=len(data.features)))
    pd.concat(skills).to_csv(RESULTS_DIR / "residual_skill.csv", index=False)
    print(pd.concat(skills).groupby("output")[["physics_rmse", "hybrid_rmse"]].mean().round(3))


def stage_main() -> None:
    cfg = tuned_config()
    controllers = ("manual", "reactive", "twin", "twin_selfcal", "twin_hybrid")
    jobs = [Job(c, seed, twin=cfg) for c in controllers for seed in PLANT_SEEDS]
    run_jobs(jobs, "main.csv", keep_traces=True)


def stage_compliance() -> None:
    cfg = tuned_config()
    jobs = [
        Job(c, seed, farmer=FarmerSpec(compliance=level), twin=cfg, label="compliance")
        for c in ("reactive", "twin_selfcal")
        for level in COMPLIANCE_LEVELS
        for seed in SWEEP_SEEDS
    ]
    run_jobs(jobs, "compliance.csv")


def stage_faults() -> None:
    cfg = tuned_config()
    outage = Faults(outages_per_30_days=4.0, outage_hours=(4.0, 30.0))
    bias = Faults(sensor_bias_from="2023-07-01", sensor_bias=3.0)
    jobs = []
    for seed in SWEEP_SEEDS:
        jobs += [
            Job("twin_selfcal", seed, faults=outage, twin=cfg, label="outage_reported"),
            Job("twin_selfcal", seed, faults=outage, twin=replace(cfg, reports_offline=False), label="outage_silent"),
            Job("reactive", seed, faults=outage, twin=cfg, label="outage_reactive"),
            Job("twin_selfcal", seed, faults=bias, twin=cfg, label="sensor_bias"),
            Job("reactive", seed, faults=bias, twin=cfg, label="sensor_bias_reactive"),
        ]
    run_jobs(jobs, "faults.csv")


def stage_site() -> None:
    cfg = tuned_config()
    jobs = [Job(c, seed, site="jumla", twin=cfg, label="jumla") for c in ("manual", "reactive", "twin_selfcal") for seed in SWEEP_SEEDS]
    run_jobs(jobs, "site_jumla.csv")


def stage_ceiling() -> None:
    """The twin on a greenhouse built exactly to its own model: separates the twin's errors from the greenhouse's limits."""
    cfg = tuned_config()
    jobs = [Job(c, seed, twin=cfg, plant_spread=0.0, label="ceiling") for c in ("manual", "twin") for seed in SWEEP_SEEDS]
    run_jobs(jobs, "ceiling.csv")


BAND_VARIANTS: dict[str, CropProfile] = {
    "narrow": replace(SPINACH, day_t_min=14.0, day_t_max=22.0, rh_min=55.0, rh_max=80.0, co2_min=350.0),
    "stated": SPINACH,
    "wide": replace(SPINACH, day_t_min=10.0, day_t_max=28.0, rh_min=45.0, rh_max=90.0, co2_min=250.0),
}


def stage_bands() -> None:
    """Rescores the saved test-year traces against narrower and wider crop bands.

    The stated bands are an assumption of this study, so the thesis has to report how much the H1
    share depends on them. Reads what stage_main wrote; runs no simulation.
    """
    rows = []
    for name, crop in BAND_VARIANTS.items():
        for controller in ("manual", "reactive", "twin_selfcal"):
            for seed in PLANT_SEEDS:
                frame = pd.read_parquet(TRACE_DIR / f"main_{controller}_plant{seed}.parquet").loc[TEST.start : TEST.end]
                day = frame["solar"].to_numpy() > DAYLIGHT_THRESHOLD_W
                t, rh, co2 = (frame[c].to_numpy() for c in ("t_air", "rh", "co2"))
                in_band = (t >= crop.day_t_min) & (t <= crop.day_t_max) & (rh >= crop.rh_min) & (rh <= crop.rh_max) & (co2 >= crop.co2_min)
                rows.append({"bands": name, "controller": controller, "plant_seed": seed, "in_band_share": float(in_band[day].mean())})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS_DIR / "bands.csv", index=False)
    print(frame.pivot_table(index="bands", columns="controller", values="in_band_share").round(3).to_string())


def stage_sensorlog() -> None:
    """Six years of sensor readings from one greenhouse under the farmer's routine, for the forecast benchmark."""
    job = Job("manual", 1, period=Period("all", "2019-02-01", "2024-12-31"), label="sensorlog")
    result = run_jobs([job], "sensorlog.csv")[0]
    frame = result.log.frame
    out = pd.DataFrame(
        {
            "t_in": frame["s_t_in"],
            "rh_in": frame["s_rh_in"],
            "t_out": frame["s_t_out"],
            "rh_out": frame["s_rh_out"],
            "wind": 0.0,
            "light": frame["s_light"],
            "vent": frame["vent"] * 100.0,
            "valid": frame["sensor_valid"],
        }
    )
    out.to_parquet(HUMLA_SENSOR_LOG)


STAGES = {
    "tune": stage_tune,
    "commission": stage_commission,
    "main": stage_main,
    "compliance": stage_compliance,
    "faults": stage_faults,
    "site": stage_site,
    "ceiling": stage_ceiling,
    "bands": stage_bands,
    "sensorlog": stage_sensorlog,
}


def main() -> None:
    STAGES[sys.argv[1]]()


if __name__ == "__main__":
    main()

"""Tables (results/summary.md) and figures (results/figures/) from the experiment CSVs."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from greenhouse_twin.crop import SPINACH
from greenhouse_twin.experiments.run import TRACE_DIR
from greenhouse_twin.metrics import DAYLIGHT_THRESHOLD_W
from greenhouse_twin.paths import FIGURES_DIR, RESULTS_DIR
from greenhouse_twin.weather import SIMIKOT, load_weather

CONTROLLER_LABELS: dict[str, str] = {
    "manual": "Manual routine",
    "reactive": "Threshold alerts",
    "twin": "Twin (physics)",
    "twin_selfcal": "Twin + self-calibration",
    "twin_hybrid": "Twin + self-cal + ML",
}
CONTROLLER_COLORS: dict[str, str] = {
    "manual": "#8a8984",
    "reactive": "#2a78d6",
    "twin": "#eb6834",
    "twin_selfcal": "#1baf7a",
    "twin_hybrid": "#eda100",
}
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
METRICS: dict[str, str] = {
    "in_band_share": "H1 share (T, RH, CO2 all in band)",
    "t_in_band_share": "T in band",
    "rh_in_band_share": "RH in band",
    "co2_in_band_share": "CO2 in band",
    "night_ok_share": "Nights >= 4 C",
    "frost_hours": "Frost hours (< 0 C)",
    "heat_stress_hours": "Heat-stress hours (> 30 C)",
    "disease_rh_hours": "Hours RH > 90 %",
    "degree_hours_outside": "Degree-hours outside band",
    "net_assimilation_mol": "Net CO2 assimilation (mol/m2)",
    "alerts_per_day": "Alerts per day",
}


def _style(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def mean_sd_table(frame: pd.DataFrame, group: list[str], metrics: dict[str, str]) -> str:
    stats = frame.groupby(group, sort=False)[list(metrics)].agg(["mean", "std"])
    lines = ["| " + " | ".join(group + list(metrics.values())) + " |", "|" + "---|" * (len(group) + len(metrics))]
    for key, row in stats.iterrows():
        keys = key if isinstance(key, tuple) else (key,)
        cells = [CONTROLLER_LABELS.get(str(k), str(k)) for k in keys]
        for m in metrics:
            mean, sd = row[(m, "mean")], row[(m, "std")]
            digits = 3 if "share" in m else 1
            cells.append(f"{mean:.{digits}f} ± {0.0 if np.isnan(sd) else sd:.{digits}f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def figure_main(main: pd.DataFrame) -> None:
    order = [c for c in CONTROLLER_LABELS if c in set(main["controller"])]
    stats = main.groupby("controller")["in_band_share"].agg(["mean", "std"]).reindex(order)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(order))
    ax.bar(x, stats["mean"], width=0.6, color=[CONTROLLER_COLORS[c] for c in order], yerr=stats["std"], capsize=3,
           error_kw={"ecolor": MUTED, "elinewidth": 1})
    ax.axhline(0.8, color=TEXT, linewidth=1, linestyle="--")
    ax.text(len(order) - 0.5, 0.81, "H1 target 80 %", ha="right", va="bottom", fontsize=9, color=TEXT)
    for xi, value in zip(x, stats["mean"], strict=True):
        ax.text(float(xi), value / 2, f"{value:.0%}", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.set_xticks(x, [CONTROLLER_LABELS[c].replace(" + ", "\n+ ", 1) for c in order], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of daylight hours", color=MUTED)
    ax.set_title("Daylight hours with temperature, humidity and CO2 all in band (2023-2024, 5 greenhouses)", fontsize=10, color=TEXT, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "h1_share_by_controller.png", dpi=200)
    plt.close(fig)


def _monthly_share(trace: pd.DataFrame) -> pd.Series:
    day = trace["solar"] > DAYLIGHT_THRESHOLD_W
    ok = (
        trace["t_air"].between(SPINACH.day_t_min, SPINACH.day_t_max)
        & trace["rh"].between(SPINACH.rh_min, SPINACH.rh_max)
        & (trace["co2"] >= SPINACH.co2_min)
    )
    return ok[day].groupby(pd.DatetimeIndex(trace.index[day]).month).mean()


def seasonal_limits() -> str:
    """Which band fails, by season, for the self-calibrating twin: explains where H1 is lost."""
    seasons = {"Winter (Dec-Feb)": (12, 1, 2), "Spring (Mar-May)": (3, 4, 5), "Monsoon (Jun-Sep)": (6, 7, 8, 9), "Autumn (Oct-Nov)": (10, 11)}
    rows = []
    for path in sorted(TRACE_DIR.glob("main_twin_selfcal_plant*.parquet")):
        trace = pd.read_parquet(path).loc["2023-01-01":"2024-12-31"]
        trace = trace[trace["solar"] > DAYLIGHT_THRESHOLD_W]
        for name, months in seasons.items():
            part = trace[pd.DatetimeIndex(trace.index).month.isin(months)]
            rows.append({
                "season": name,
                "too cold": float((part["t_air"] < SPINACH.day_t_min).mean()),
                "too hot": float((part["t_air"] > SPINACH.day_t_max).mean()),
                "too dry": float((part["rh"] < SPINACH.rh_min).mean()),
                "too humid": float((part["rh"] > SPINACH.rh_max).mean()),
                "CO2 low": float((part["co2"] < SPINACH.co2_min).mean()),
            })
    return pd.DataFrame(rows).groupby("season", sort=False).mean().round(3).to_markdown()


def figure_monthly() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for controller in ("manual", "reactive", "twin_selfcal"):
        series = [
            _monthly_share(pd.read_parquet(p).loc["2023-01-01":"2024-12-31"])
            for p in sorted(TRACE_DIR.glob(f"main_{controller}_plant*.parquet"))
        ]
        if not series:
            continue
        mean = pd.concat(series, axis=1).mean(axis=1)
        ax.plot(mean.index, mean.to_numpy(dtype=float), color=CONTROLLER_COLORS[controller], linewidth=2, marker="o", markersize=5,
                label=CONTROLLER_LABELS[controller])
    ax.axhline(0.8, color=TEXT, linewidth=1, linestyle="--")
    ax.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("H1 share", color=MUTED)
    ax.set_title("H1 share by month, mean of 5 greenhouses (2023-2024)", fontsize=10, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "h1_share_by_month.png", dpi=200)
    plt.close(fig)


def figure_week(start: str, name: str) -> None:
    end = (pd.Timestamp(start) + pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    manual = pd.read_parquet(TRACE_DIR / "main_manual_plant1.parquet").loc[start:end]
    twin = pd.read_parquet(TRACE_DIR / "main_twin_selfcal_plant1.parquet").loc[start:end]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.axhspan(SPINACH.day_t_min, SPINACH.day_t_max, color="#e8f3ee", label="Daytime band")
    ax.plot(manual.index, manual["t_out"], color=MUTED, linewidth=1, linestyle=":", label="Outside")
    ax.plot(manual.index, manual["t_air"], color=CONTROLLER_COLORS["manual"], linewidth=2, label=CONTROLLER_LABELS["manual"])
    ax.plot(twin.index, twin["t_air"], color=CONTROLLER_COLORS["twin_selfcal"], linewidth=2, label=CONTROLLER_LABELS["twin_selfcal"])
    ax.set_ylabel("Air temperature (C)", color=MUTED)
    ax.legend(frameon=False, fontsize=8, ncols=4, loc="upper left")
    _style(ax)
    bx.step(twin.index, twin["vent"], where="post", color=CONTROLLER_COLORS["twin_selfcal"], linewidth=1.5, label="Vent (twin)")
    bx.fill_between(twin.index, 0, twin["blanket"], step="post", color=CONTROLLER_COLORS["twin_selfcal"], alpha=0.25, label="Blanket on (twin)")
    bx.set_ylim(0, 1.05)
    bx.set_yticks([0, 0.5, 1])
    bx.legend(frameon=False, fontsize=8, ncols=2, loc="upper left")
    _style(bx)
    fig.suptitle(f"Five simulated days, greenhouse 1: {name}", fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"week_{name.split()[0].lower()}.png", dpi=200)
    plt.close(fig)


def figure_climate() -> None:
    weather = load_weather(SIMIKOT)
    daily_t = weather["t_out"].resample("D").agg(["min", "max", "mean"])
    t = daily_t.groupby(pd.DatetimeIndex(daily_t.index).month).mean()
    daily_solar_kwh = weather["solar"].resample("D").sum() / 1000
    solar = daily_solar_kwh.groupby(pd.DatetimeIndex(daily_solar_kwh.index).month).mean()
    months = np.arange(1, 13)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax.fill_between(months, t["min"], t["max"], color="#d9e6f2", label="Mean daily minimum to maximum")
    ax.plot(months, t["mean"], color="#2a78d6", linewidth=2, marker="o", markersize=4, label="Mean")
    ax.axhline(0, color=TEXT, linewidth=0.8)
    ax.set_ylabel("Outside air (C)", color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    bx.bar(months, solar.to_numpy(dtype=float), width=0.6, color="#eda100")
    bx.set_ylabel("Sunlight\n(kWh/m2 per day)", color=MUTED)
    bx.set_xticks(months, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    _style(bx)
    fig.suptitle("Outside climate at Simikot (2,950 m), monthly means 2019-2024, ERA5", fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "climate_simikot.png", dpi=200)
    plt.close(fig)


def figure_compliance(compliance: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for controller in ("reactive", "twin_selfcal"):
        stats = compliance[compliance["controller"] == controller].groupby("compliance")["in_band_share"].mean()
        ax.plot(stats.index, stats.to_numpy(dtype=float), color=CONTROLLER_COLORS[controller], linewidth=2, marker="o", markersize=6,
                label=CONTROLLER_LABELS[controller])
    ax.set_xlabel("Share of alerts the farmer follows", color=MUTED)
    ax.set_ylabel("H1 share", color=MUTED)
    ax.set_title("Benefit depends on the farmer acting on alerts", fontsize=10, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "compliance.png", dpi=200)
    plt.close(fig)


def forecast_table() -> str:
    frames = [pd.read_csv(RESULTS_DIR / name) for name in ("forecast_gbm.csv", "forecast_lstm.csv") if (RESULTS_DIR / name).exists()]
    if not frames:
        return "(forecast benchmark not run)"
    scores = pd.concat(frames)
    stats = scores.groupby(["dataset", "target", "horizon_min", "model"])[["rmse", "mae", "r2", "skill_vs_persistence"]].mean()
    pivot = stats["rmse"].unstack("model").round(3)
    skill = stats["skill_vs_persistence"].unstack("model").round(3).add_suffix(" skill")
    table = pd.concat([pivot, skill.drop(columns=[c for c in skill.columns if c.startswith("persistence")])], axis=1)
    return table.to_markdown()


def main() -> None:
    plt.switch_backend("Agg")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sections: list[str] = ["# Digital twin experiment results", ""]
    calibration = json.loads((RESULTS_DIR / "calibration.json").read_text())
    sections += ["## HARS calibration", "", "```json", json.dumps(calibration, indent=2), "```", ""]
    if (RESULTS_DIR / "tuning.csv").exists():
        sections += ["## Tuning (2021, 3 greenhouses)", "", pd.read_csv(RESULTS_DIR / "tuning.csv").round(3).to_markdown(index=False), ""]
    if (RESULTS_DIR / "residual_skill.csv").exists():
        skill = pd.read_csv(RESULTS_DIR / "residual_skill.csv").groupby("output")[["physics_rmse", "hybrid_rmse"]].mean().round(3)
        sections += ["## Hybrid residual model, held-out commissioning data (RMSE)", "", skill.to_markdown(), ""]
    main_frame = pd.read_csv(RESULTS_DIR / "main.csv")
    figure_main(main_frame)
    figure_monthly()
    figure_climate()
    figure_week("2023-01-14", "Winter (January 2023)")
    figure_week("2023-05-10", "Spring (May 2023)")
    sections += ["## Main test (2023-2024, Simikot, 5 greenhouses, compliance 0.85)", "", mean_sd_table(main_frame, ["controller"], METRICS), ""]
    relative = main_frame.pivot(index="plant_seed", columns="controller", values="net_assimilation_mol")
    growth = (relative.div(relative["manual"], axis=0).mean() - 1.0).round(3)
    sections += ["Net assimilation relative to manual routine:", "", growth.to_frame("change").to_markdown(), ""]
    sections += ["Share of daylight hours outside each band, twin + self-calibration, by season:", "", seasonal_limits(), ""]
    if (RESULTS_DIR / "compliance.csv").exists():
        compliance = pd.read_csv(RESULTS_DIR / "compliance.csv")
        figure_compliance(compliance)
        sections += ["## Compliance sweep (3 greenhouses)", "", mean_sd_table(compliance, ["controller", "compliance"], METRICS), ""]
    if (RESULTS_DIR / "faults.csv").exists():
        faults = pd.read_csv(RESULTS_DIR / "faults.csv")
        sections += ["## Fault scenarios (3 greenhouses)", "", mean_sd_table(faults, ["label"], METRICS), ""]
    if (RESULTS_DIR / "site_jumla.csv").exists():
        site = pd.read_csv(RESULTS_DIR / "site_jumla.csv")
        sections += ["## Second site: Jumla (2,370 m)", "", mean_sd_table(site, ["controller"], METRICS), ""]
    if (RESULTS_DIR / "ceiling.csv").exists():
        ceiling = pd.read_csv(RESULTS_DIR / "ceiling.csv")
        sections += ["## Ceiling: greenhouse built exactly to the twin's model (3 weather seeds)", "", mean_sd_table(ceiling, ["controller"], METRICS), ""]
    if (RESULTS_DIR / "bands.csv").exists():
        bands = pd.read_csv(RESULTS_DIR / "bands.csv")
        table = bands.pivot_table(index="bands", columns="controller", values="in_band_share").round(3)
        sections += ["## Crop-band sensitivity (test years, 5 greenhouses)", "", table.to_markdown(), ""]
    sections += ["## Forecast benchmark (test split, mean of 3 seeds)", "", forecast_table(), ""]
    (RESULTS_DIR / "summary.md").write_text("\n".join(sections))


if __name__ == "__main__":
    main()

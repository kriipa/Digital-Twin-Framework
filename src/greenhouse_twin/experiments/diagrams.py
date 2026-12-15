"""Method and architecture diagrams for the thesis (results/figures/)."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from greenhouse_twin.paths import FIGURES_DIR

TEXT = "#0b0b0b"
MUTED = "#52514e"
EDGE = "#3d3d3a"
FILL = "#f4f3ef"
ACCENT_FILL = "#e8f3ee"
ACCENT_EDGE = "#1baf7a"


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    title: str
    detail: str
    accent: bool = False

    @property
    def left(self) -> tuple[float, float]:
        return (self.x, self.y + self.h / 2)

    @property
    def right(self) -> tuple[float, float]:
        return (self.x + self.w, self.y + self.h / 2)

    @property
    def top(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h)

    @property
    def bottom(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y)


def _draw_box(ax: Axes, box: Box) -> None:
    ax.add_patch(FancyBboxPatch((box.x, box.y), box.w, box.h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=ACCENT_FILL if box.accent else FILL, edgecolor=ACCENT_EDGE if box.accent else EDGE,
                                linewidth=1.2))
    cx = box.x + box.w / 2
    ax.text(cx, box.y + box.h - 0.22, box.title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=TEXT)
    ax.text(cx, box.y + box.h - 0.62, box.detail, ha="center", va="top", fontsize=8, color=MUTED, linespacing=1.35)


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], label: str = "", dashed: bool = False,
           label_offset: tuple[float, float] = (0.0, 0.14)) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=EDGE, linewidth=1.2,
                                 linestyle="--" if dashed else "-", shrinkA=2, shrinkB=2))
    if label:
        mx, my = (start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=7.5, color=MUTED, style="italic")


def _canvas(width: float, height: float) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width * 2)
    ax.set_ylim(0, height * 2)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def figure_simulation_loop() -> None:
    fig, ax = _canvas(7.5, 2.6)
    weather = Box(0.2, 3.4, 4.0, 1.5, "Weather", "ERA5 hourly data,\nSimikot 2019-2024")
    greenhouse = Box(5.5, 3.4, 4.0, 1.5, "Simulated greenhouse", "design with parameters\nchanged by about 15%")
    sensors = Box(10.8, 3.4, 4.0, 1.5, "Sensor kit", "temperature, humidity, CO2\nwith noise and dropouts")
    approach = Box(10.8, 0.3, 4.0, 1.5, "Management approach", "one of five, from manual\nroutine to digital twin", accent=True)
    farmer = Box(5.5, 0.3, 4.0, 1.5, "Farmer model", "follows 85% of alerts,\n10-30 min delay, 06:00-20:00")
    for box in (weather, greenhouse, sensors, approach, farmer):
        _draw_box(ax, box)
    _arrow(ax, weather.right, greenhouse.left)
    _arrow(ax, greenhouse.right, sensors.left)
    _arrow(ax, sensors.bottom, approach.top, "readings", label_offset=(0.75, -0.1))
    _arrow(ax, approach.left, farmer.right, "alert")
    _arrow(ax, farmer.top, greenhouse.bottom, "vent, blanket", label_offset=(1.0, -0.1))
    ax.text(0.2, 1.05, "Each run steps every 10 minutes\nthrough the tuning year (2021),\nthe commissioning year (2022)\nand the test years (2023-2024).",
            ha="left", va="center", fontsize=8, color=MUTED, linespacing=1.4)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIGURES_DIR / "simulation_loop.png", dpi=200)
    plt.close(fig)


def figure_twin_architecture() -> None:
    fig, ax = _canvas(7.5, 3.25)
    sensors = Box(0.2, 2.5, 2.7, 1.5, "Sensor readings", "temperature,\nhumidity, CO2")
    sync = Box(3.7, 2.5, 2.7, 1.5, "State update", "every 30 minutes")
    plan = Box(7.2, 2.5, 3.2, 1.5, "Plan", "try 6 vent and blanket\nsettings over 24 h", accent=True)
    alert = Box(11.2, 2.5, 3.6, 1.5, "Alert with reason", "plain-language advice\nfor the next step")
    model = Box(3.7, 4.7, 3.4, 1.5, "Greenhouse model", "heat, humidity and CO2\nbalance, calibrated")
    forecast = Box(7.8, 4.7, 3.2, 1.5, "Outdoor forecast", "no internet needed")
    correction = Box(11.7, 4.7, 3.1, 1.5, "ML correction", "LightGBM, learns\nmodel errors")
    selfcal = Box(0.2, 4.7, 2.7, 1.5, "Self-calibration", "nightly, from the\nlast 72 hours")
    farmer = Box(11.2, 0.3, 3.6, 1.5, "Farmer", "decides and moves\nvent or blanket")
    offline = Box(0.2, 0.3, 6.2, 1.5, "Offline notice", "no reading for 6 hours: pause advice,\nfarmer returns to the usual routine")
    for box in (sensors, sync, plan, alert, model, forecast, correction, selfcal, farmer, offline):
        _draw_box(ax, box)
    _arrow(ax, sensors.right, sync.left)
    _arrow(ax, sync.right, plan.left)
    _arrow(ax, plan.right, alert.left)
    _arrow(ax, alert.bottom, farmer.top)
    _arrow(ax, (model.x + model.w * 0.75, model.y), (plan.x + 0.6, plan.y + plan.h))
    _arrow(ax, forecast.bottom, (forecast.x + forecast.w / 2, plan.y + plan.h))
    _arrow(ax, (correction.x + 0.5, correction.y), (plan.x + plan.w - 0.4, plan.y + plan.h))
    _arrow(ax, sensors.top, selfcal.bottom, dashed=True)
    _arrow(ax, selfcal.right, model.left, dashed=True)
    _arrow(ax, sensors.bottom, (sensors.x + sensors.w / 2, offline.y + offline.h), dashed=True)
    _arrow(ax, offline.right, farmer.left, "notice", dashed=True, label_offset=(0.0, 0.1))
    fig.tight_layout(pad=0.2)
    fig.savefig(FIGURES_DIR / "twin_architecture.png", dpi=200)
    plt.close(fig)


def main() -> None:
    plt.switch_backend("Agg")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure_simulation_loop()
    figure_twin_architecture()


if __name__ == "__main__":
    main()

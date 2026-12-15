"""Sensor-threshold alerts with no model and no forecast: the ablation that separates sensing from prediction."""

from greenhouse_twin.advice import Advice, Advisor, DecisionContext, Setting, Status
from greenhouse_twin.crop import CropProfile

VENT_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0)
DAYLIGHT_W = 20.0
BLANKET_OFF_LIGHT_W = 150.0
BLANKET_ON_OUTSIDE_T = 10.0


def _step_vent(vent: float, direction: int) -> float:
    index = VENT_LEVELS.index(vent) if vent in VENT_LEVELS else 0
    return VENT_LEVELS[max(0, min(len(VENT_LEVELS) - 1, index + direction))]


def make_reactive_advisor(crop: CropProfile) -> Advisor:
    def advise(ctx: DecisionContext) -> Advice:
        r = ctx.readings[ctx.step]
        if not r.valid or ctx.steps_until_farmer_unavailable == 0:
            return Advice(Status.OK, None, "")
        current = ctx.current
        vent = current.vent
        blanket = current.blanket
        messages: list[str] = []
        last_chance = ctx.steps_until_farmer_unavailable <= 3
        if r.light < DAYLIGHT_W and (last_chance or r.t_in < crop.day_t_min + 2.0) and r.t_out < BLANKET_ON_OUTSIDE_T:
            if blanket == 0.0 or vent > 0.0:
                messages.append(f"It is {r.t_out:.0f}°C outside and getting dark: close the vent and put the blanket on.")
            blanket, vent = 1.0, 0.0
        elif r.light >= BLANKET_OFF_LIGHT_W and blanket == 1.0:
            blanket = 0.0
            messages.append("The sun is up: roll up the night blanket.")
        if r.light >= DAYLIGHT_W:
            if r.t_in > crop.day_t_max - 1.0 or (r.rh_in > crop.rh_max and r.t_in > crop.day_t_min + 3.0):
                new_vent = _step_vent(vent, +1)
                if new_vent != vent:
                    messages.append(f"It is {r.t_in:.0f}°C and {r.rh_in:.0f}% humidity inside: open the vent more.")
                vent = new_vent
            elif r.t_in < crop.day_t_min + 2.0:
                new_vent = _step_vent(vent, -1)
                if new_vent != vent:
                    messages.append(f"It is only {r.t_in:.0f}°C inside: close the vent a little.")
                vent = new_vent
        proposal = Setting(vent=vent, blanket=blanket)
        if proposal == current:
            return Advice(Status.OK, None, "")
        return Advice(Status.OK, proposal, " ".join(messages))

    return advise

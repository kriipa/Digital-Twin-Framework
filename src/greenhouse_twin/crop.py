"""Climate targets for the greenhouse crop."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CropProfile:
    """Bands the controller aims for and the evaluation scores against.

    Daytime bands apply while the sun is up ("active growing hours" in H1). At night only cold
    matters for a cool-season leafy crop, so the night band has a floor and no ceiling.
    """

    name: str
    day_t_min: float
    day_t_max: float
    night_t_min: float
    rh_min: float
    rh_max: float
    co2_min: float
    frost_t: float
    heat_stress_t: float
    disease_rh: float


SPINACH = CropProfile(
    name="spinach",
    day_t_min=12.0,
    day_t_max=25.0,
    night_t_min=4.0,
    rh_min=50.0,
    rh_max=85.0,
    co2_min=300.0,
    frost_t=0.0,
    heat_stress_t=30.0,
    disease_rh=90.0,
)

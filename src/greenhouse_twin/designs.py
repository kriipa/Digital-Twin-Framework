"""The two greenhouse designs from Fuller & Zahnd (2012).

HARS (Simikot, 3,000 m, built 2004) is the only Karnali greenhouse with published measurements,
so the model is calibrated on it. The family-sized design (Sawyer & Fuller, 2012) is the one
RIDS-Nepal proposes for single households, with night insulation and vents, and it is the design
the digital twin manages. It inherits the calibrated cover and ground properties from HARS,
the same way Fuller & Zahnd used their validated HARS model to predict the family design.

Geometry the paper does not state (glazed area, wall height, vent area) is an assumption.
"""

from dataclasses import dataclass

from greenhouse_twin.physics import GreenhouseParams


@dataclass(frozen=True)
class SharedProperties:
    """Material and ground properties that carry over from HARS to the family design."""

    cover_transmittance: float
    far_ground_offset: float
    ground_conductance_per_m2: float


HARS = GreenhouseParams(
    floor_area=50.0,
    volume=115.0,
    cover_area=35.0,
    cover_tilt_deg=15.0,
    wall_area=60.0,
    cover_u=4.0,
    wall_u=1.5,
    cover_transmittance=0.65,
    mass_exposed_area=110.0,
    mass_capacity=22.0e6,
    deep_capacity=50.0e6,
    mass_to_deep_conductance=170.0,
    deep_to_far_conductance=50.0,
    leakage_ach=2.5,
    vent_area=1.5,
    vent_height=1.0,
)


def family_design(shared: SharedProperties) -> GreenhouseParams:
    """6.6 x 4.5 m family greenhouse: insulated rock-lined walls, steep south glazing, night blanket and panels, vents."""
    floor = 21.0
    return GreenhouseParams(
        floor_area=floor,
        volume=46.0,
        cover_area=18.0,
        cover_tilt_deg=50.0,
        wall_area=55.0,
        cover_u=4.0,
        wall_u=0.5,
        blanket_u=1.4,
        cover_transmittance=shared.cover_transmittance,
        mass_exposed_area=50.0,
        mass_capacity=10.0e6,
        deep_capacity=21.0e6,
        mass_to_deep_conductance=70.0,
        deep_to_far_conductance=shared.ground_conductance_per_m2 * floor,
        far_ground_offset=shared.far_ground_offset,
        leakage_ach=1.0,
        vent_area=1.2,
        vent_height=1.5,
    )


def shared_from_hars(hars: GreenhouseParams) -> SharedProperties:
    return SharedProperties(
        cover_transmittance=float(hars.cover_transmittance),
        far_ground_offset=hars.far_ground_offset,
        ground_conductance_per_m2=hars.deep_to_far_conductance / hars.floor_area,
    )


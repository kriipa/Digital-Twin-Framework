"""Lumped physical model of a passive solar greenhouse at high altitude.

Three slow states (thermal mass, deep soil, CO2) are integrated in time. Inside air temperature
and humidity are solved as a quasi-steady balance at every step: the air time constant is a few
minutes, far shorter than the 10-minute step, so treating air as an ODE would only add stiffness.

Altitude enters through surface pressure: thinner air carries less heat per cubic metre of
ventilation, and the CO2 partial pressure the crop sees falls in proportion to pressure.
"""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Value = float | FloatArray

GAS_CONSTANT = 8.314
DRY_AIR_GAS_CONSTANT = 287.05
WATER_VAPOUR_GAS_CONSTANT = 461.5
AIR_HEAT_CAPACITY = 1005.0
LATENT_HEAT = 2.45e6
GRAVITY = 9.81
SEA_LEVEL_PRESSURE = 101325.0
PAR_PER_WATT = 2.02
CO2_SUB_STEP_S = 600.0


@dataclass(frozen=True)
class GreenhouseParams:
    """Geometry and thermal properties of a HARS-style passive solar greenhouse (Fuller & Zahnd, 2012).

    Dimensions are representative of a small research or family greenhouse with a south-facing
    double polyethylene cover and insulated double stone walls on the other sides.
    """

    floor_area: float = 30.0
    volume: float = 70.0
    cover_area: float = 28.0
    cover_tilt_deg: float = 45.0
    wall_area: float = 70.0
    cover_u: Value = 4.0
    wall_u: float = 0.7
    blanket_u: float = 1.6
    cover_transmittance: Value = 0.70
    blanket_transmittance: float = 0.05
    cover_longwave_fraction: float = 0.30
    blanket_longwave_fraction: float = 0.03
    inner_surface_h: float = 7.0
    radiative_h: float = 4.6
    clear_sky_depression: float = 22.0
    overcast_sky_depression: float = 4.0
    solar_to_air_fraction: float = 0.30
    latent_solar_fraction: float = 0.20
    condensation_heat_to_air: float = 0.5
    mass_exposed_area: float = 70.0
    mass_h: float = 6.0
    mass_capacity: float = 14.0e6
    deep_capacity: float = 30.0e6
    mass_to_deep_conductance: float = 100.0
    deep_to_far_conductance: float = 25.0
    far_ground_offset: float = 3.0
    leakage_ach: float = 1.0
    leakage_wind_factor: float = 0.3
    vent_area: float = 1.2
    vent_height: float = 1.5
    vent_discharge: float = 0.6
    vent_wind_coefficient: float = 0.10
    wind_shelter: float = 0.6
    leaf_area_index: float = 2.0
    canopy_conductance: Value = 1.5e-3
    night_conductance_fraction: float = 0.2
    photo_max: float = 20.0
    photo_light_half: float = 400.0
    photo_co2_half: float = 300.0
    co2_compensation: float = 50.0
    photo_t_opt: float = 18.0
    photo_t_width: float = 14.0
    respiration_20c: float = 1.0
    outdoor_co2_ppm: float = 420.0


@dataclass(frozen=True)
class State:
    t_mass: Value
    t_deep: Value
    co2: Value


@dataclass(frozen=True)
class Action:
    vent: Value
    blanket: Value


@dataclass(frozen=True)
class ForcingStep:
    t_out: float
    chi_out: float
    solar_cover: float
    solar_horizontal: float
    wind: float
    cloud: float
    pressure_pa: float
    t_far_ground: float


@dataclass(frozen=True)
class Climate:
    t_air: Value
    rh: Value
    chi: Value
    co2: Value
    gross_photosynthesis: Value
    net_assimilation: Value
    ventilation: Value
    condensation: Value


def saturation_vapour_pressure(t_c: Value) -> Value:
    """Magnus formula over water, Pa."""
    return 611.2 * np.exp(17.62 * t_c / (243.12 + t_c))


def saturation_concentration(t_c: Value) -> Value:
    """Saturation water vapour concentration, kg per m3."""
    return saturation_vapour_pressure(t_c) / (WATER_VAPOUR_GAS_CONSTANT * (t_c + 273.15))


def _ventilation(p: GreenhouseParams, vent: Value, wind: float, delta_t: Value, t_mean_k: Value) -> Value:
    leakage = p.leakage_ach * p.volume / 3600.0 * (1.0 + p.leakage_wind_factor * wind)
    driving = GRAVITY * p.vent_height * np.abs(delta_t) / (2.0 * t_mean_k) + p.vent_wind_coefficient * (p.wind_shelter * wind) ** 2
    return leakage + vent * p.vent_discharge * p.vent_area * np.sqrt(driving)


def _photosynthesis(p: GreenhouseParams, par: Value, co2: Value, t_air: Value, pressure_pa: float) -> Value:
    co2_effective = co2 * pressure_pa / SEA_LEVEL_PRESSURE
    co2_term = np.maximum(co2_effective - p.co2_compensation, 0.0)
    light = par / (par + p.photo_light_half)
    temperature = np.clip(1.0 - ((t_air - p.photo_t_opt) / p.photo_t_width) ** 2, 0.0, 1.0)
    gross: Value = p.photo_max * light * co2_term / (co2_term + p.photo_co2_half) * temperature
    return gross


def step(p: GreenhouseParams, s: State, f: ForcingStep, a: Action, dt: float) -> tuple[State, Climate]:
    """Advance the greenhouse by `dt` seconds. Works on scalars or on arrays of candidate actions."""
    blanket = a.blanket
    cover_u = p.cover_u + blanket * (p.blanket_u - p.cover_u)
    transmittance = p.cover_transmittance + blanket * (p.blanket_transmittance - p.cover_transmittance)
    longwave = p.cover_longwave_fraction + blanket * (p.blanket_longwave_fraction - p.cover_longwave_fraction)

    solar_in = p.cover_area * f.solar_cover * transmittance
    sensible_solar = solar_in * (1.0 - p.latent_solar_fraction)
    transpiration_radiative = p.latent_solar_fraction * solar_in / LATENT_HEAT

    g_mass = p.mass_h * p.mass_exposed_area
    g_conduction = cover_u * p.cover_area + p.wall_u * p.wall_area
    g_sky = p.cover_area * longwave * p.radiative_h
    t_sky = f.t_out - (p.clear_sky_depression * (1.0 - f.cloud) + p.overcast_sky_depression * f.cloud)

    par_floor = PAR_PER_WATT * solar_in / p.floor_area
    stomatal = p.night_conductance_fraction + (1.0 - p.night_conductance_fraction) * np.minimum(par_floor / 200.0, 1.0)
    g_canopy = p.floor_area * p.leaf_area_index * p.canopy_conductance * stomatal
    k_condensation = p.cover_area * p.inner_surface_h / (1.2 * AIR_HEAT_CAPACITY)

    t_air: Value = s.t_mass + 0.0 * blanket
    latent_to_air: Value = 0.0 * blanket
    chi: Value = f.chi_out + 0.0 * blanket
    ventilation: Value = 0.0 * blanket
    condensation: Value = 0.0 * blanket
    for _ in range(4):
        t_mean_k = 0.5 * (t_air + f.t_out) + 273.15
        rho = f.pressure_pa / (DRY_AIR_GAS_CONSTANT * (t_air + 273.15))
        ventilation = _ventilation(p, a.vent, f.wind, t_air - f.t_out, t_mean_k)
        g_vent = rho * AIR_HEAT_CAPACITY * ventilation
        numerator = (
            g_mass * s.t_mass
            + (g_conduction + g_vent) * f.t_out
            + g_sky * t_sky
            + p.solar_to_air_fraction * sensible_solar
            + latent_to_air
        )
        t_air = numerator / (g_mass + g_conduction + g_vent + g_sky)

        chi_sat = saturation_concentration(t_air)
        t_cover_inner = t_air - cover_u / p.inner_surface_h * (t_air - f.t_out)
        chi_sat_cover = saturation_concentration(t_cover_inner)
        source = transpiration_radiative + g_canopy * chi_sat + ventilation * f.chi_out
        chi_dry = source / (g_canopy + ventilation)
        chi_wet = (source + k_condensation * chi_sat_cover) / (g_canopy + ventilation + k_condensation)
        chi = np.minimum(np.where(chi_dry > chi_sat_cover, chi_wet, chi_dry), chi_sat)
        transpiration_vpd = g_canopy * np.maximum(chi_sat - chi, 0.0)
        condensation = k_condensation * np.maximum(chi - chi_sat_cover, 0.0)
        latent_to_air = LATENT_HEAT * (p.condensation_heat_to_air * condensation - transpiration_vpd)

    rh = np.minimum(100.0 * chi / saturation_concentration(t_air), 100.0)

    mass_solar = (1.0 - p.solar_to_air_fraction) * sensible_solar
    d_mass = (mass_solar - g_mass * (s.t_mass - t_air) - p.mass_to_deep_conductance * (s.t_mass - s.t_deep)) / p.mass_capacity
    d_deep = (
        p.mass_to_deep_conductance * (s.t_mass - s.t_deep) - p.deep_to_far_conductance * (s.t_deep - f.t_far_ground)
    ) / p.deep_capacity

    n_air = f.pressure_pa / (GAS_CONSTANT * (t_air + 273.15))
    respiration = p.respiration_20c * 2.0 ** ((t_air - 20.0) / 10.0)
    n_sub = max(1, int(np.ceil(dt / CO2_SUB_STEP_S)))
    dt_sub = dt / n_sub
    decay = np.exp(-ventilation * dt_sub / p.volume)
    co2 = s.co2
    gross = 0.0 * co2
    gross_mean = 0.0 * co2
    for _ in range(n_sub):
        gross = _photosynthesis(p, par_floor, co2, t_air, f.pressure_pa)
        gross_mean = gross_mean + gross / n_sub
        co2 = p.outdoor_co2_ppm + (co2 - p.outdoor_co2_ppm) * decay
        co2 = co2 + (respiration - gross) * p.floor_area / (n_air * p.volume) * dt_sub
        co2 = np.maximum(co2, p.co2_compensation / 0.6)

    new_state = State(t_mass=s.t_mass + d_mass * dt, t_deep=s.t_deep + d_deep * dt, co2=co2)
    climate = Climate(
        t_air=t_air,
        rh=rh,
        chi=chi,
        co2=s.co2,
        gross_photosynthesis=gross_mean,
        net_assimilation=gross_mean - 0.5 * respiration,
        ventilation=ventilation,
        condensation=condensation,
    )
    return new_state, climate


def perturb(p: GreenhouseParams, rng: np.random.Generator, spread: float) -> GreenhouseParams:
    """A plausible 'real' greenhouse that differs from the nominal design the twin assumes."""

    def scale(value: float) -> float:
        return float(value * np.exp(rng.normal(0.0, spread)))

    return replace(
        p,
        cover_u=scale(float(p.cover_u)),
        wall_u=scale(p.wall_u),
        blanket_u=scale(p.blanket_u),
        cover_transmittance=float(np.clip(p.cover_transmittance + rng.normal(0.0, 0.05), 0.5, 0.85)),
        leakage_ach=scale(p.leakage_ach),
        mass_capacity=scale(p.mass_capacity),
        mass_h=scale(p.mass_h),
        vent_discharge=scale(p.vent_discharge),
        canopy_conductance=scale(float(p.canopy_conductance)),
        photo_max=scale(p.photo_max),
    )

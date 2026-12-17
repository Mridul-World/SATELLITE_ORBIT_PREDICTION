"""Complete configuration models for all Orekit & SGP4 propagation methods."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class OrekitPropagatorConfig(BaseModel):
    """Full configurable physical, integrator, atmosphere, tide, maneuver, and event settings."""

    @classmethod
    def high_accuracy(cls, **overrides: object) -> OrekitPropagatorConfig:
        """Maximum-fidelity 50x50 geopotential, NRLMSISE-00, tides, N-body & albedo preset."""
        defaults: dict[str, object] = {
            "integrator_type": "dormand_prince_853",
            "min_step_s": 1e-4,
            "max_step_s": 60.0,
            "position_tolerance_m": 1e-4,
            "iers_conventions": "IERS_2010",
            "gravity_degree": 50,
            "gravity_order": 50,
            "enable_solid_tides": True,
            "enable_ocean_tides": True,
            "ocean_tides_degree": 4,
            "ocean_tides_order": 4,
            "enable_drag": True,
            "atmosphere_model": "nrlmsise00",
            "space_weather_source": "MSAFE_AVERAGE",
            "enable_srp": True,
            "enable_knocke_albedo_ir": True,
            "enable_sun_gravity": True,
            "enable_moon_gravity": True,
            "enable_jupiter_gravity": True,
            "enable_venus_gravity": True,
            "enable_mars_gravity": True,
            "enable_relativity": True,
            "dsst_propagation_type": "OSCULATING",
            "dsst_initial_state_type": "OSCULATING",
        }
        defaults.update(overrides)
        return cls(**defaults)

    integrator_type: Literal[
        "dormand_prince_853",
        "dormand_prince_54",
        "gragg_bulirsch_stoer",
        "adams_bashforth",
        "adams_moulton",
        "classical_rk4",
        "gill_rk4",
    ] = "dormand_prince_853"
    min_step_s: float = Field(default=0.001, gt=0.0)
    max_step_s: float = Field(default=300.0, gt=0.0)
    position_tolerance_m: float = Field(default=0.01, gt=0.0)
    rk4_fixed_step_s: float = Field(default=10.0, gt=0.0)
    adams_n_steps: int = Field(default=4, ge=2, le=12)

    orbit_type: Literal["CARTESIAN", "KEPLERIAN", "EQUINOCTIAL", "CIRCULAR"] = (
        "CARTESIAN"
    )
    position_angle_type: Literal["TRUE", "ECCENTRIC", "MEAN"] = "TRUE"
    attitude_mode: Literal[
        "INERTIAL",
        "NADIR_POINTING",
        "LOF_LVLH",
        "LOF_VNC",
        "LOF_QSW",
    ] = "INERTIAL"
    output_frame: Literal["GCRF", "EME2000", "ITRF", "TEME", "TOD", "MOD"] = "GCRF"
    iers_conventions: Literal["IERS_2010", "IERS_2003", "IERS_1996"] = "IERS_2010"
    central_body_mu_m3_s2: float | None = Field(default=None, gt=0.0)

    mass_kg: float = Field(default=1000.0, gt=0.0)
    drag_area_m2: float = Field(default=10.0, ge=0.0)
    drag_coeff_cd: float = Field(default=2.2, ge=0.0)
    srp_area_m2: float = Field(default=10.0, ge=0.0)
    srp_coeff_cr: float = Field(default=1.2, ge=0.0)
    enable_ecom2_srp: bool = False
    ecom2_d0_nm_s2: float = -83.752
    ecom2_y0_nm_s2: float = -0.547
    ecom2_b0_nm_s2: float = 1.885

    gravity_degree: int = Field(default=0, ge=0, le=360)
    gravity_order: int = Field(default=0, ge=0, le=360)
    enable_solid_tides: bool = False
    enable_ocean_tides: bool = False
    ocean_tides_degree: int = Field(default=4, ge=1, le=20)
    ocean_tides_order: int = Field(default=4, ge=1, le=20)

    enable_drag: bool = False
    atmosphere_model: Literal[
        "nrlmsise00",
        "dtm2000",
        "harris_priester",
        "simple_exponential",
    ] = "harris_priester"
    space_weather_source: Literal[
        "CUSTOM_FLUX",
        "CSSI_DATA",
        "MSAFE_AVERAGE",
        "MSAFE_STRONG",
        "MSAFE_WEAK",
        "SW_LAST5YEARS",
    ] = "CUSTOM_FLUX"
    solar_f107_daily: float = Field(default=150.0, gt=0.0)
    solar_f107_mean: float = Field(default=150.0, gt=0.0)
    geomagnetic_ap: float = Field(default=15.0, ge=0.0)
    geomagnetic_kp: float = Field(default=3.0, ge=0.0, le=9.0)
    hp_cosine_exponent: float = Field(default=4.0, ge=2.0, le=6.0)
    exp_rho0_kg_m3: float = Field(default=3.614e-13, gt=0.0)
    exp_h0_m: float = Field(default=700_000.0, ge=0.0)
    exp_scale_height_m: float = Field(default=88_667.0, gt=0.0)

    enable_sun_gravity: bool = False
    enable_moon_gravity: bool = False
    enable_jupiter_gravity: bool = False
    enable_venus_gravity: bool = False
    enable_mars_gravity: bool = False

    enable_srp: bool = False
    enable_knocke_albedo_ir: bool = False
    knocke_angular_res_deg: float = Field(default=10.0, gt=1.0, le=45.0)
    enable_relativity: bool = False

    reentry_stop_altitude_m: float = Field(default=105_000.0, ge=0.0)

    # Impulsive Delta-V maneuver parameters (in local VNC / LVLH or inertial frame)
    enable_impulsive_maneuver: bool = False
    maneuver_offset_hours: float = Field(default=24.0, ge=0.0)
    maneuver_dv_x_m_s: float = Field(default=0.0)
    maneuver_dv_y_m_s: float = Field(default=15.0)
    maneuver_dv_z_m_s: float = Field(default=0.0)
    maneuver_frame_mode: Literal["VNC", "LVLH", "INERTIAL"] = "VNC"
    maneuver_isp_s: float = Field(default=300.0, gt=1.0)

    # Ground-station pass & eclipse event detection settings
    enable_pass_analysis: bool = True
    enable_ground_station: bool = True
    station_name: str = "STRATOGATE-GS1"
    station_lat_deg: float = Field(default=13.0827, ge=-90.0, le=90.0)
    station_lon_deg: float = Field(default=80.2707, ge=-180.0, le=180.0)
    station_alt_m: float = Field(default=50.0, ge=-500.0, le=10000.0)
    min_elevation_deg: float = Field(default=10.0, ge=0.0, le=89.0)
    station_min_el_deg: float = Field(default=10.0, ge=0.0, le=89.0)
    enable_eclipse_analysis: bool = True
    enable_eclipse_log: bool = True

    dsst_propagation_type: Literal["OSCULATING", "MEAN"] = "OSCULATING"
    dsst_initial_state_type: Literal["OSCULATING", "MEAN"] = "OSCULATING"
    brouwer_lyddane_m2_rad_s2: float = Field(default=0.0, ge=0.0)


class TLEPropagatorConfig(BaseModel):
    """Full configurable parameters for SGP4/SDP4 TLE propagation."""

    output_frame: Literal["TEME", "GCRF", "EME2000", "ITRF", "TOD", "MOD"] = "TEME"
    iers_conventions: Literal["IERS_2010", "IERS_2003", "IERS_1996"] = "IERS_2010"
    verify_checksum: bool = True
    mass_kg: float = Field(default=1000.0, gt=0.0)
    attitude_mode: Literal[
        "INERTIAL",
        "NADIR_POINTING",
        "LOF_LVLH",
        "LOF_VNC",
        "LOF_QSW",
    ] = "INERTIAL"
    bstar_override: float | None = None

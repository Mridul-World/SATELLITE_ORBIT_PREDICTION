"""Full-suite Orekit Numerical, DSST Semi-Analytical, and Analytical Propagators."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Any, Literal

from src.input_handlers.models import (
    EphemerisSegment,
    EphemerisSeries,
    EphemerisState,
    SatelliteInput,
    Vector3D,
)
from src.orbit.elements import keplerian_to_cartesian_m
from src.orbit.events import compute_impulsive_delta_v_inertial
from src.propagation.config import OrekitPropagatorConfig
from src.propagation.flight_dynamics import (
    compute_station_passes_and_eclipses,
    extract_state_sigma,
)
from src.propagation.orekit_runtime import ensure_orekit_initialized

SUPPORTED_FRAMES = ("GCRF", "EME2000", "ITRF", "TEME", "TOD", "MOD")


def _parse_utc_epoch(epoch: str) -> datetime:
    """Parse an ISO-8601 epoch and normalize it to UTC."""
    cleaned = epoch.strip()
    try:
        parsed = datetime.fromisoformat(
            cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
        )
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 epoch: {epoch!r}") from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "Epoch must include a timezone, for example '2025-01-01T12:00:00Z'."
        )

    return parsed.astimezone(timezone.utc)


def _validate_positive_finite(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number.")


def _make_epoch_string(epoch: datetime) -> str:
    return epoch.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _resolve_iers(conventions_name: str) -> Any:
    from org.orekit.utils import IERSConventions

    key = conventions_name.strip().upper()
    if key == "IERS_2003":
        return IERSConventions.IERS_2003
    if key == "IERS_1996":
        return IERSConventions.IERS_1996
    return IERSConventions.IERS_2010


def _resolve_orekit_frame(
    frame_name: str | None,
    iers_name: str = "IERS_2010",
) -> tuple[str, Any]:
    from org.orekit.frames import FramesFactory

    iers = _resolve_iers(iers_name)
    normalized = (frame_name or "GCRF").strip().upper()
    if normalized in ("GCRF", "ICRF"):
        return "GCRF", FramesFactory.getGCRF()
    if normalized in ("EME2000", "J2000"):
        return "EME2000", FramesFactory.getEME2000()
    if normalized in ("ITRF", "ITRF2014", "ITRF2020", "WGS84", "ECEF", "IGS20"):
        return "ITRF", FramesFactory.getITRF(iers, True)
    if normalized == "TEME":
        return "TEME", FramesFactory.getTEME()
    if normalized == "TOD":
        return "TOD", FramesFactory.getTOD(iers, True)
    if normalized == "MOD":
        return "MOD", FramesFactory.getMOD(iers)

    raise ValueError(
        f"Unsupported coordinate frame {frame_name!r}. "
        f"Supported frames: {', '.join(SUPPORTED_FRAMES)}."
    )


def _resolve_attitude_provider(
    attitude_mode: str,
    inertial_frame: Any,
    earth: Any,
) -> Any:
    """Build an Orekit AttitudeProvider for aerodynamic/radiation/frame coupling."""
    from org.orekit.attitudes import FrameAlignedProvider, LofOffset, NadirPointing
    from org.orekit.frames import LOFType

    key = attitude_mode.strip().upper()
    if key == "NADIR_POINTING":
        return NadirPointing(inertial_frame, earth)
    if key == "LOF_LVLH":
        return LofOffset(inertial_frame, LOFType.LVLH)
    if key == "LOF_VNC":
        return LofOffset(inertial_frame, LOFType.VNC)
    if key == "LOF_QSW":
        return LofOffset(inertial_frame, LOFType.QSW)
    return FrameAlignedProvider(inertial_frame)


def _compute_tolerances(
    position_tolerance_m: float,
    initial_orbit: Any,
    orbit_type_enum: Any,
) -> Any:
    """Compute integration tolerances across Orekit 12.x and 13.x+ APIs."""
    from org.orekit.propagation.numerical import NumericalPropagator

    if hasattr(NumericalPropagator, "tolerances"):
        return NumericalPropagator.tolerances(
            float(position_tolerance_m),
            initial_orbit,
            orbit_type_enum,
        )

    from org.orekit.propagation import ToleranceProvider

    provider = ToleranceProvider.getDefaultToleranceProvider(
        float(position_tolerance_m)
    )
    return provider.getTolerances(initial_orbit, orbit_type_enum)


def _build_integrator(
    cfg: OrekitPropagatorConfig,
    converted_orbit: Any,
    orbit_type_enum: Any,
) -> tuple[Any, str]:
    """Instantiate any of Orekit's 7 Hipparchus ODE integrators."""
    from org.hipparchus.ode.nonstiff import (
        AdamsBashforthIntegrator,
        AdamsMoultonIntegrator,
        ClassicalRungeKuttaIntegrator,
        DormandPrince54Integrator,
        DormandPrince853Integrator,
        GillIntegrator,
        GraggBulirschStoerIntegrator,
    )

    if cfg.integrator_type == "classical_rk4":
        return (
            ClassicalRungeKuttaIntegrator(float(cfg.rk4_fixed_step_s)),
            "ClassicalRungeKuttaIntegrator",
        )
    if cfg.integrator_type == "gill_rk4":
        return (
            GillIntegrator(float(cfg.rk4_fixed_step_s)),
            "GillIntegrator",
        )

    tolerances = _compute_tolerances(
        cfg.position_tolerance_m, converted_orbit, orbit_type_enum
    )
    min_s = float(cfg.min_step_s)
    max_s = float(cfg.max_step_s)

    if cfg.integrator_type == "dormand_prince_54":
        return (
            DormandPrince54Integrator(min_s, max_s, tolerances[0], tolerances[1]),
            "DormandPrince54Integrator",
        )
    if cfg.integrator_type == "gragg_bulirsch_stoer":
        return (
            GraggBulirschStoerIntegrator(min_s, max_s, tolerances[0], tolerances[1]),
            "GraggBulirschStoerIntegrator",
        )
    if cfg.integrator_type == "adams_bashforth":
        return (
            AdamsBashforthIntegrator(
                int(cfg.adams_n_steps), min_s, max_s, tolerances[0], tolerances[1]
            ),
            f"AdamsBashforthIntegrator({cfg.adams_n_steps})",
        )
    if cfg.integrator_type == "adams_moulton":
        return (
            AdamsMoultonIntegrator(
                int(cfg.adams_n_steps), min_s, max_s, tolerances[0], tolerances[1]
            ),
            f"AdamsMoultonIntegrator({cfg.adams_n_steps})",
        )

    return (
        DormandPrince853Integrator(min_s, max_s, tolerances[0], tolerances[1]),
        "DormandPrince853Integrator",
    )


def _build_space_weather_provider(cfg: OrekitPropagatorConfig) -> Any:
    """Create custom or file-backed space weather for NRLMSISE-00 / DTM-2000."""
    import jpype
    from org.orekit.models.earth.atmosphere import (
        DTM2000InputParameters,
        NRLMSISE00InputParameters,
    )
    from org.orekit.models.earth.atmosphere.data import (
        CssiSpaceWeatherData,
        MarshallSolarActivityFutureEstimation,
    )
    from org.orekit.time import AbsoluteDate

    src_key = cfg.space_weather_source.strip().upper()
    if src_key in {"CSSI", "LIVE", "CELESTRAK", "SW_LAST5YEARS"}:
        from pathlib import Path as _Path

        from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData

        from src.propagation.space_weather_live import download_space_weather_files

        _sw_path = _Path("data/space_weather/SW-Last5Years.txt")
        if not _sw_path.exists():
            download_space_weather_files(_sw_path.parent)
        try:
            from java.io import File
            from org.orekit.data import DataSource

            return CssiSpaceWeatherData(DataSource(File(str(_sw_path.resolve()))))
        except (ImportError, TypeError, RuntimeError):
            return CssiSpaceWeatherData(str(_sw_path.resolve()))
    if src_key == "CSSI_DATA":
        try:
            return CssiSpaceWeatherData(CssiSpaceWeatherData.DEFAULT_SUPPORTED_NAMES)
        except RuntimeError:
            pass
    elif src_key.startswith("MSAFE_"):
        level_map = {
            "MSAFE_STRONG": MarshallSolarActivityFutureEstimation.StrengthLevel.STRONG,
            "MSAFE_WEAK": MarshallSolarActivityFutureEstimation.StrengthLevel.WEAK,
            "MSAFE_AVERAGE": (
                MarshallSolarActivityFutureEstimation.StrengthLevel.AVERAGE
            ),
        }
        try:
            return MarshallSolarActivityFutureEstimation(
                MarshallSolarActivityFutureEstimation.DEFAULT_SUPPORTED_NAMES,
                level_map.get(
                    src_key,
                    MarshallSolarActivityFutureEstimation.StrengthLevel.AVERAGE,
                ),
            )
        except RuntimeError:
            pass

    @jpype.JImplements(NRLMSISE00InputParameters, DTM2000InputParameters)
    class _CustomSpaceWeather:
        def __init__(
            self,
            f107_daily: float,
            f107_mean: float,
            ap_val: float,
            kp_val: float,
        ) -> None:
            self._f_daily = float(f107_daily)
            self._f_mean = float(f107_mean)
            self._ap = float(ap_val)
            self._kp = float(kp_val)

        @jpype.JOverride
        def getMinDate(self) -> Any:
            return AbsoluteDate.PAST_INFINITY

        @jpype.JOverride
        def getMaxDate(self) -> Any:
            return AbsoluteDate.FUTURE_INFINITY

        @jpype.JOverride
        def getDailyFlux(self, date: Any) -> float:
            return self._f_daily

        @jpype.JOverride
        def getAverageFlux(self, date: Any) -> float:
            return self._f_mean

        @jpype.JOverride
        def getAp(self, date: Any) -> Any:
            return jpype.JArray(jpype.JDouble)([self._ap] * 7)

        @jpype.JOverride
        def getInstantFlux(self, date: Any) -> float:
            return self._f_daily

        @jpype.JOverride
        def getMeanFlux(self, date: Any) -> float:
            return self._f_mean

        @jpype.JOverride
        def getThreeHourlyKP(self, date: Any) -> float:
            return self._kp

        @jpype.JOverride
        def get24HoursKp(self, date: Any) -> float:
            return self._kp

    return _CustomSpaceWeather(
        cfg.solar_f107_daily,
        cfg.solar_f107_mean,
        cfg.geomagnetic_ap,
        cfg.geomagnetic_kp,
    )


def _build_atmosphere(
    cfg: OrekitPropagatorConfig,
    sun: Any,
    earth: Any,
) -> tuple[Any, str]:
    """Instantiate NRLMSISE-00, DTM-2000, Harris-Priester, or SimpleExponential."""
    from org.orekit.models.earth.atmosphere import (
        DTM2000,
        NRLMSISE00,
        HarrisPriester,
        SimpleExponentialAtmosphere,
    )

    if cfg.atmosphere_model == "nrlmsise00":
        sw = _build_space_weather_provider(cfg)
        return (
            NRLMSISE00(sw, sun, earth),
            f"NRLMSISE00(F10.7={cfg.solar_f107_daily}, Ap={cfg.geomagnetic_ap})",
        )
    if cfg.atmosphere_model == "dtm2000":
        sw = _build_space_weather_provider(cfg)
        return (
            DTM2000(sw, sun, earth),
            f"DTM2000(F10.7={cfg.solar_f107_daily}, Kp={cfg.geomagnetic_kp})",
        )
    if cfg.atmosphere_model == "harris_priester":
        return (
            HarrisPriester(sun, earth, float(cfg.hp_cosine_exponent)),
            f"HarrisPriester(n={cfg.hp_cosine_exponent})",
        )
    return (
        SimpleExponentialAtmosphere(
            earth,
            float(cfg.exp_rho0_kg_m3),
            float(cfg.exp_h0_m),
            float(cfg.exp_scale_height_m),
        ),
        "SimpleExponential",
    )


def _resolve_cartesian_state(
    satellite: SatelliteInput,
    mu: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if satellite.position_m is not None and satellite.velocity_m_s is not None:
        pos = (
            float(satellite.position_m.x),
            float(satellite.position_m.y),
            float(satellite.position_m.z),
        )
        vel = (
            float(satellite.velocity_m_s.x),
            float(satellite.velocity_m_s.y),
            float(satellite.velocity_m_s.z),
        )
    elif (
        satellite.orbital_elements is not None
        and satellite.orbital_elements.semi_major_axis_m is not None
        and satellite.orbital_elements.eccentricity is not None
    ):
        pos, vel = keplerian_to_cartesian_m(satellite.orbital_elements, mu=mu)
    else:
        raise ValueError(
            "Propagation requires both position_m and velocity_m_s "
            "(or Keplerian orbital_elements)."
        )

    if not all(isfinite(v) for v in (*pos, *vel)):
        raise ValueError("Initial position and velocity components must be finite.")

    r_mag = math.sqrt(sum(c * c for c in pos))
    v_mag = math.sqrt(sum(c * c for c in vel))

    if r_mag < 6_200_000.0:
        raise ValueError(
            f"Initial position magnitude ({r_mag:,.1f} m) is inside Earth or invalid."
        )
    if v_mag <= 100.0:
        raise ValueError(
            f"Initial velocity magnitude ({v_mag:,.2f} m/s) is too low for orbit."
        )

    return pos, vel


def _sample_bounded_ephemeris(
    bounded_ephemeris: Any,
    initial_state: Any,
    initial_date: Any,
    epoch: datetime,
    effective_duration_s: float,
    step_s: float,
    output_frame: Any,
) -> list[EphemerisState]:
    min_date = bounded_ephemeris.getMinDate()
    max_date = bounded_ephemeris.getMaxDate()
    max_span_s = max(0.0, float(max_date.durationFrom(initial_date)))
    bounded_dur_s = min(float(effective_duration_s), max_span_s)

    offsets: list[float] = [0.0]
    next_offset = float(step_s)
    while next_offset < bounded_dur_s:
        offsets.append(next_offset)
        next_offset += float(step_s)
    if offsets[-1] != bounded_dur_s:
        offsets.append(bounded_dur_s)

    states: list[EphemerisState] = []
    for offset in offsets:
        if offset == 0.0:
            state = initial_state
        else:
            raw_target = initial_date.shiftedBy(float(offset))
            if raw_target.compareTo(min_date) < 0:
                raw_target = min_date
            elif raw_target.compareTo(max_date) > 0:
                raw_target = max_date
            state = bounded_ephemeris.propagate(raw_target)

        actual_offset_s = float(state.getDate().durationFrom(initial_date))
        sample_epoch = epoch + timedelta(seconds=actual_offset_s)
        pv = state.getPVCoordinates(output_frame)
        pos = pv.getPosition()
        vel = pv.getVelocity()
        states.append(
            EphemerisState(
                epoch=_make_epoch_string(sample_epoch),
                position_m=Vector3D(
                    x=float(pos.getX()), y=float(pos.getY()), z=float(pos.getZ())
                ),
                velocity_m_s=Vector3D(
                    x=float(vel.getX()), y=float(vel.getY()), z=float(vel.getZ())
                ),
            )
        )
    return states


def _attach_post_and_events(
    propagator: Any,
    cfg: OrekitPropagatorConfig,
    initial_date: Any,
    initial_state: Any,
    propagation_frame: Any,
    earth: Any,
    itrf: Any,
    iers: Any,
    sun: Any,
    applied_forces: list[str],
) -> tuple[Any | None, list[dict[str, Any]]]:
    from src.propagation.flight_dynamics import (
        attach_planetary_and_pole_tide_forces,
        attach_propulsive_maneuvers,
        setup_stm_covariance_provider,
    )

    attach_planetary_and_pole_tide_forces(
        propagator, cfg, earth, itrf, iers, applied_forces
    )
    events = attach_propulsive_maneuvers(
        propagator, cfg, initial_date, propagation_frame, applied_forces
    )
    cov_prov = setup_stm_covariance_provider(propagator, cfg, initial_state)
    return cov_prov, events


def _build_ecom2_force_model(cfg: object) -> object:
    """Build native Orekit ECOM2 empirical SRP force model (D0, Y0, B0 in nm/s^2)."""
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.forces.radiation import ECOM2
    from org.orekit.utils import Constants

    sun_body = CelestialBodyFactory.getSun()
    r_eq = float(Constants.WGS84_EARTH_EQUATORIAL_RADIUS)
    ecom = ECOM2(0, 0, 0.0, sun_body, r_eq)
    targets = {
        "D0": float(getattr(cfg, "ecom2_d0_nm_s2", -83.752)) * 1e-9,
        "Y0": float(getattr(cfg, "ecom2_y0_nm_s2", -0.547)) * 1e-9,
        "B0": float(getattr(cfg, "ecom2_b0_nm_s2", 1.885)) * 1e-9,
    }
    for drv in ecom.getParametersDrivers():
        nm = str(drv.getName()).upper()
        for key, val in targets.items():
            if nm == key or nm.endswith((f" {key}", key)):
                drv.setValue(val)
                break
    return ecom


def propagate_orekit_numerical(
    satellite: SatelliteInput,
    duration_s: float,
    step_s: float = 60.0,
    config: OrekitPropagatorConfig | None = None,
) -> EphemerisSeries:
    """Propagate an orbit using Orekit's full NumericalPropagator Java engine."""
    cfg = config or OrekitPropagatorConfig()

    _validate_positive_finite("duration_s", duration_s)
    _validate_positive_finite("step_s", step_s)
    _validate_positive_finite("mass_kg", cfg.mass_kg)

    if cfg.gravity_order > cfg.gravity_degree:
        raise ValueError("gravity_order cannot exceed gravity_degree.")
    if (
        cfg.integrator_type not in ("classical_rk4", "gill_rk4")
        and cfg.min_step_s > cfg.max_step_s
    ):
        raise ValueError("min_step_s cannot exceed max_step_s.")
    if satellite.epoch is None or not str(satellite.epoch).strip():
        raise ValueError("Satellite input must contain an epoch.")

    epoch = _parse_utc_epoch(satellite.epoch)
    ensure_orekit_initialized()

    import jpype
    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVector3D
    from org.orekit.bodies import CelestialBody, CelestialBodyFactory, OneAxisEllipsoid
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    from org.orekit.forces.gravity import (
        HolmesFeatherstoneAttractionModel,
        NewtonianAttraction,
        OceanTides,
        Relativity,
        SolidTides,
        ThirdBodyAttraction,
    )
    from org.orekit.forces.gravity.potential import GravityFieldFactory, TideSystem
    from org.orekit.forces.radiation import (
        IsotropicRadiationSingleCoefficient,
        KnockeRediffusedForceModel,
        SolarRadiationPressure,
    )
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit, OrbitType, PositionAngleType
    from org.orekit.propagation import SpacecraftState
    from org.orekit.propagation.events import AltitudeDetector
    from org.orekit.propagation.events.handlers import StopOnEvent
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import Constants, PVCoordinates

    mu = float(cfg.central_body_mu_m3_s2 or Constants.WGS84_EARTH_MU)
    pos_tuple, vel_tuple = _resolve_cartesian_state(satellite, mu=mu)

    utc = TimeScalesFactory.getUTC()
    iers = _resolve_iers(cfg.iers_conventions)
    ut1 = TimeScalesFactory.getUT1(iers, True)

    input_frame_name, input_frame = _resolve_orekit_frame(
        satellite.coordinate_frame, cfg.iers_conventions
    )
    output_frame_name, output_frame = _resolve_orekit_frame(
        cfg.output_frame, cfg.iers_conventions
    )
    propagation_frame = FramesFactory.getGCRF()
    itrf = FramesFactory.getITRF(iers, True)

    earth = OneAxisEllipsoid(
        Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
        Constants.WGS84_EARTH_FLATTENING,
        itrf,
    )

    seconds = epoch.second + epoch.microsecond / 1_000_000.0
    initial_date = AbsoluteDate(
        epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute, seconds, utc
    )

    input_pv = PVCoordinates(OrekitVector3D(*pos_tuple), OrekitVector3D(*vel_tuple))
    if input_frame != propagation_frame:
        gcrf_pv = input_frame.getTransformTo(
            propagation_frame, initial_date
        ).transformPVCoordinates(input_pv)
    else:
        gcrf_pv = input_pv

    initial_orbit = CartesianOrbit(gcrf_pv, propagation_frame, initial_date, mu)

    orbit_type_map = {
        "CARTESIAN": OrbitType.CARTESIAN,
        "KEPLERIAN": OrbitType.KEPLERIAN,
        "EQUINOCTIAL": OrbitType.EQUINOCTIAL,
        "CIRCULAR": OrbitType.CIRCULAR,
    }
    angle_type_map = {
        "TRUE": PositionAngleType.TRUE,
        "ECCENTRIC": PositionAngleType.ECCENTRIC,
        "MEAN": PositionAngleType.MEAN,
    }
    orbit_type_enum = orbit_type_map[cfg.orbit_type]
    angle_enum = angle_type_map[cfg.position_angle_type]
    converted_orbit = orbit_type_enum.convertType(initial_orbit)

    attitude_provider = _resolve_attitude_provider(
        cfg.attitude_mode, propagation_frame, earth
    )
    initial_att = attitude_provider.getAttitude(
        converted_orbit, initial_date, propagation_frame
    )
    initial_state = SpacecraftState(converted_orbit, initial_att, float(cfg.mass_kg))

    integrator, integrator_name = _build_integrator(
        cfg, converted_orbit, orbit_type_enum
    )

    propagator = NumericalPropagator(integrator)
    propagator.setOrbitType(orbit_type_enum)
    propagator.setPositionAngleType(angle_enum)
    propagator.setAttitudeProvider(attitude_provider)
    propagator.setInitialState(initial_state)

    applied_forces: list[str] = []
    scheduled_events: list[str] = []
    tide_system = TideSystem.TIDE_FREE
    ae = float(Constants.WGS84_EARTH_EQUATORIAL_RADIUS)

    if cfg.gravity_degree >= 2:
        gravity_provider = GravityFieldFactory.getNormalizedProvider(
            int(cfg.gravity_degree), int(cfg.gravity_order)
        )
        mu = float(gravity_provider.getMu())
        ae = float(gravity_provider.getAe())
        tide_system = gravity_provider.getTideSystem()
        propagator.addForceModel(
            HolmesFeatherstoneAttractionModel(itrf, gravity_provider)
        )
        applied_forces.append(
            f"HolmesFeatherstone({cfg.gravity_degree}x{cfg.gravity_order})"
        )
    else:
        propagator.addForceModel(NewtonianAttraction(mu))
        applied_forces.append("NewtonianAttraction")

    sun = CelestialBodyFactory.getSun()
    moon = CelestialBodyFactory.getMoon()

    if cfg.enable_solid_tides:
        tide_bodies = jpype.JArray(CelestialBody)([sun, moon])
        propagator.addForceModel(
            SolidTides(itrf, ae, mu, tide_system, iers, ut1, tide_bodies)
        )
        applied_forces.append("SolidTides(Sun+Moon)")

    if cfg.enable_ocean_tides:
        propagator.addForceModel(
            OceanTides(
                itrf,
                ae,
                mu,
                int(cfg.ocean_tides_degree),
                int(cfg.ocean_tides_order),
                iers,
                ut1,
            )
        )
        applied_forces.append(
            f"OceanTides({cfg.ocean_tides_degree}x{cfg.ocean_tides_order})"
        )

    if cfg.enable_drag and cfg.drag_area_m2 > 0.0 and cfg.drag_coeff_cd > 0.0:
        atmosphere, atm_label = _build_atmosphere(cfg, sun, earth)
        propagator.addForceModel(
            DragForce(
                atmosphere,
                IsotropicDrag(float(cfg.drag_area_m2), float(cfg.drag_coeff_cd)),
            )
        )
        applied_forces.append(
            f"DragForce({atm_label}, Cd={cfg.drag_coeff_cd}, A={cfg.drag_area_m2}m2)"
        )

    if cfg.enable_sun_gravity:
        propagator.addForceModel(ThirdBodyAttraction(sun))
        applied_forces.append("ThirdBodyAttraction(Sun)")
    if cfg.enable_moon_gravity:
        propagator.addForceModel(ThirdBodyAttraction(moon))
        applied_forces.append("ThirdBodyAttraction(Moon)")
    if cfg.enable_jupiter_gravity:
        propagator.addForceModel(ThirdBodyAttraction(CelestialBodyFactory.getJupiter()))
        applied_forces.append("ThirdBodyAttraction(Jupiter)")
    if cfg.enable_venus_gravity:
        propagator.addForceModel(ThirdBodyAttraction(CelestialBodyFactory.getVenus()))
        applied_forces.append("ThirdBodyAttraction(Venus)")
    if cfg.enable_mars_gravity:
        propagator.addForceModel(ThirdBodyAttraction(CelestialBodyFactory.getMars()))
        applied_forces.append("ThirdBodyAttraction(Mars)")

    if cfg.enable_ecom2_srp:
        propagator.addForceModel(_build_ecom2_force_model(cfg))
        applied_forces.append(
            f"ECOM2(D0={cfg.ecom2_d0_nm_s2:+.3f}, Y0={cfg.ecom2_y0_nm_s2:+.3f}, B0={cfg.ecom2_b0_nm_s2:+.3f} nm/s^2)"
        )
    elif (cfg.enable_srp or cfg.enable_knocke_albedo_ir) and cfg.srp_area_m2 > 0.0:
        rad_sc = IsotropicRadiationSingleCoefficient(
            float(cfg.srp_area_m2), float(cfg.srp_coeff_cr)
        )
        if cfg.enable_ecom2_srp:
            propagator.addForceModel(_build_ecom2_force_model(cfg))
            applied_forces.append(
                f"ECOM2(D0={cfg.ecom2_d0_nm_s2:+.3f}, Y0={cfg.ecom2_y0_nm_s2:+.3f}, B0={cfg.ecom2_b0_nm_s2:+.3f} nm/s^2)"
            )
        elif cfg.enable_srp and cfg.srp_coeff_cr > 0.0:
            propagator.addForceModel(SolarRadiationPressure(sun, earth, rad_sc))
            applied_forces.append(
                f"SolarRadiationPressure(Cr={cfg.srp_coeff_cr}, A={cfg.srp_area_m2}m2)"
            )
        if cfg.enable_knocke_albedo_ir and cfg.srp_coeff_cr > 0.0:
            ang_res_rad = math.radians(float(cfg.knocke_angular_res_deg))
            propagator.addForceModel(
                KnockeRediffusedForceModel(sun, rad_sc, ae, ang_res_rad)
            )
            applied_forces.append(
                f"KnockeEarthAlbedoIR(res={cfg.knocke_angular_res_deg}deg)"
            )

    if cfg.enable_relativity:
        propagator.addForceModel(Relativity(mu))
        applied_forces.append("Relativity")

    if cfg.reentry_stop_altitude_m > 0.0:
        reentry_detector = AltitudeDetector(
            float(cfg.reentry_stop_altitude_m), earth
        ).withHandler(StopOnEvent())
        propagator.addEventDetector(reentry_detector)

    cov_provider = None
    ephemeris_generator = propagator.getEphemerisGenerator()
    if cfg.enable_impulsive_maneuver:
        import math as _math

        from org.orekit.forces.maneuvers import ImpulseManeuver

        burn_offset_s = min(
            float(cfg.maneuver_offset_hours) * 3600.0, float(duration_s)
        )
        burn_date = initial_date.shiftedBy(burn_offset_s)
        pre_state = propagator.propagate(initial_date, burn_date)
        pre_pv = pre_state.getPVCoordinates(propagation_frame)
        pre_pos = pre_pv.getPosition()
        pre_vel = pre_pv.getVelocity()
        pre_ep_state = EphemerisState(
            epoch=_make_epoch_string(epoch + timedelta(seconds=burn_offset_s)),
            position_m=Vector3D(
                x=float(pre_pos.getX()),
                y=float(pre_pos.getY()),
                z=float(pre_pos.getZ()),
            ),
            velocity_m_s=Vector3D(
                x=float(pre_vel.getX()),
                y=float(pre_vel.getY()),
                z=float(pre_vel.getZ()),
            ),
        )
        dv_ix, dv_iy, dv_iz = compute_impulsive_delta_v_inertial(
            pre_ep_state,
            float(cfg.maneuver_dv_x_m_s),
            float(cfg.maneuver_dv_y_m_s),
            float(cfg.maneuver_dv_z_m_s),
            mode=cfg.maneuver_frame_mode,
        )
        dv_vec = OrekitVector3D(dv_ix, dv_iy, dv_iz)
        dv_mag = dv_vec.getNorm()
        g0 = 9.80665
        isp = float(cfg.maneuver_isp_s)
        post_mass = (
            float(cfg.mass_kg) * _math.exp(-dv_mag / (g0 * isp))
            if dv_mag > 0
            else float(cfg.mass_kg)
        )
        post_vel = pre_vel.add(dv_vec)
        post_orbit = CartesianOrbit(
            PVCoordinates(pre_pos, post_vel), propagation_frame, burn_date, mu
        )
        post_att = attitude_provider.getAttitude(
            post_orbit, burn_date, propagation_frame
        )
        post_state = SpacecraftState(
            orbit_type_enum.convertType(post_orbit), post_att, post_mass
        )
        propagator.resetInitialState(post_state)
        end_state = propagator.propagate(
            burn_date, initial_date.shiftedBy(float(duration_s))
        )
        scheduled_events.append(
            f"ImpulseManeuver(dV={dv_mag:.2f}m/s@{cfg.maneuver_offset_hours}h,{cfg.maneuver_frame_mode})"
        )
        applied_forces.append(
            f"ImpulseManeuver(dV={dv_mag:.2f}m/s@{cfg.maneuver_offset_hours}h,{cfg.maneuver_frame_mode})"
        )
        _ = ImpulseManeuver
    else:
        end_state = propagator.propagate(
            initial_date, initial_date.shiftedBy(float(duration_s))
        )
    bounded_ephemeris = ephemeris_generator.getGeneratedEphemeris()
    actual_duration_s = float(end_state.getDate().durationFrom(initial_date))
    effective_duration_s = min(float(duration_s), max(0.0, actual_duration_s))

    states = _sample_bounded_ephemeris(
        bounded_ephemeris=bounded_ephemeris,
        initial_state=initial_state,
        initial_date=initial_date,
        epoch=epoch,
        effective_duration_s=effective_duration_s,
        step_s=step_s,
        output_frame=output_frame,
    )

    segment = EphemerisSegment(
        satellite_name=satellite.satellite_name or "SATELLITE",
        object_id=str(
            satellite.metadata.get("OBJECT_ID")
            or satellite.metadata.get("catalog_number")
            or "SAT-001"
        ),
        center_name="EARTH",
        coordinate_frame=output_frame_name,
        time_system="UTC",
        states=states,
        metadata={
            "propagation_engine": "Orekit NumericalPropagator",
            "orbit_type": cfg.orbit_type.capitalize(),
            "position_angle_type": cfg.position_angle_type,
            "attitude_mode": cfg.attitude_mode,
            "iers_conventions": cfg.iers_conventions,
            "input_frame": input_frame_name,
            "output_frame": output_frame_name,
            "force_models": applied_forces,
            "earth_gravitational_parameter_m3_s2": float(mu),
            "mass_kg": float(cfg.mass_kg),
            "integrator": integrator_name,
            "integrator_step_s": float(step_s),
            "output_step_s": float(step_s),
            "duration_s": float(effective_duration_s),
            "scheduled_events": scheduled_events,
        },
    )

    passes_log, eclipses_log, station_marker = compute_station_passes_and_eclipses(
        states=states,
        output_frame=output_frame,
        initial_date=initial_date,
        initial_epoch_dt=epoch,
        step_s=float(step_s),
        cfg=cfg,
    )
    segment.metadata["ground_station_passes"] = passes_log
    segment.metadata["eclipse_events"] = eclipses_log
    if station_marker is not None:
        segment.metadata["ground_station_marker"] = station_marker
    if cov_provider is not None:
        for idx, st_obj in enumerate(states):
            off = min(idx * float(step_s), float(effective_duration_s))
            s_ref = (
                initial_state
                if idx == 0
                else bounded_ephemeris.propagate(initial_date.shiftedBy(float(off)))
            )
            p_sig, v_sig = extract_state_sigma(cov_provider, s_ref)
            st_obj.pos_sigma_m = p_sig
            st_obj.vel_sigma_m_s = v_sig

    warnings_list: list[str] = []
    if actual_duration_s + 1e-3 < duration_s:
        re_km = cfg.reentry_stop_altitude_m / 1000.0
        warnings_list.append(
            f"Spacecraft reached re-entry threshold ({re_km:.1f} km) after "
            f"{actual_duration_s / 86400.0:.2f} days; propagation stopped cleanly."
        )

    return EphemerisSeries(
        source_format="orekit-numerical",
        source_file=satellite.source_file,
        segments=[segment],
        warnings=warnings_list,
    )


def propagate_orekit_dsst(
    satellite: SatelliteInput,
    duration_s: float,
    step_s: float = 60.0,
    config: OrekitPropagatorConfig | None = None,
) -> EphemerisSeries:
    """Propagate using Orekit's Draper Semi-analytical Satellite Theory (DSST)."""
    cfg = config or OrekitPropagatorConfig()
    _validate_positive_finite("duration_s", duration_s)
    _validate_positive_finite("step_s", step_s)
    if satellite.epoch is None or not str(satellite.epoch).strip():
        raise ValueError("Satellite input must contain an epoch.")

    epoch = _parse_utc_epoch(satellite.epoch)
    ensure_orekit_initialized()

    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVector3D
    from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit, OrbitType
    from org.orekit.propagation import PropagationType, SpacecraftState
    from org.orekit.propagation.semianalytical.dsst import DSSTPropagator
    from org.orekit.propagation.semianalytical.dsst.forces import (
        DSSTAtmosphericDrag,
        DSSTNewtonianAttraction,
        DSSTSolarRadiationPressure,
        DSSTTesseral,
        DSSTThirdBody,
        DSSTZonal,
    )
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import Constants, PVCoordinates

    mu = float(cfg.central_body_mu_m3_s2 or Constants.WGS84_EARTH_MU)
    pos_tuple, vel_tuple = _resolve_cartesian_state(satellite, mu=mu)

    utc = TimeScalesFactory.getUTC()
    iers = _resolve_iers(cfg.iers_conventions)
    input_frame_name, input_frame = _resolve_orekit_frame(
        satellite.coordinate_frame, cfg.iers_conventions
    )
    output_frame_name, output_frame = _resolve_orekit_frame(
        cfg.output_frame, cfg.iers_conventions
    )
    propagation_frame = FramesFactory.getGCRF()
    itrf = FramesFactory.getITRF(iers, True)
    earth = OneAxisEllipsoid(
        Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
        Constants.WGS84_EARTH_FLATTENING,
        itrf,
    )

    seconds = epoch.second + epoch.microsecond / 1_000_000.0
    initial_date = AbsoluteDate(
        epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute, seconds, utc
    )
    input_pv = PVCoordinates(OrekitVector3D(*pos_tuple), OrekitVector3D(*vel_tuple))
    gcrf_pv = (
        input_frame.getTransformTo(
            propagation_frame, initial_date
        ).transformPVCoordinates(input_pv)
        if input_frame != propagation_frame
        else input_pv
    )

    equin_orbit = OrbitType.EQUINOCTIAL.convertType(
        CartesianOrbit(gcrf_pv, propagation_frame, initial_date, mu)
    )
    integrator, integrator_name = _build_integrator(
        cfg, equin_orbit, OrbitType.EQUINOCTIAL
    )

    prop_type = (
        PropagationType.MEAN
        if cfg.dsst_propagation_type == "MEAN"
        else PropagationType.OSCULATING
    )
    init_type = (
        PropagationType.MEAN
        if cfg.dsst_initial_state_type == "MEAN"
        else PropagationType.OSCULATING
    )

    dsst = DSSTPropagator(integrator, prop_type)
    dsst.setInitialState(SpacecraftState(equin_orbit, float(cfg.mass_kg)), init_type)

    applied: list[str] = []
    if cfg.gravity_degree >= 2:
        unnorm = GravityFieldFactory.getUnnormalizedProvider(
            int(cfg.gravity_degree), int(cfg.gravity_order)
        )
        mu = float(unnorm.getMu())
        dsst.addForceModel(DSSTZonal(unnorm))
        applied.append(f"DSSTZonal(deg={cfg.gravity_degree})")
        if cfg.gravity_order >= 1:
            dsst.addForceModel(
                DSSTTesseral(itrf, Constants.WGS84_EARTH_ANGULAR_VELOCITY, unnorm)
            )
            applied.append(f"DSSTTesseral(ord={cfg.gravity_order})")
    else:
        dsst.addForceModel(DSSTNewtonianAttraction(mu))
        applied.append("DSSTNewtonianAttraction")

    sun = CelestialBodyFactory.getSun()
    if cfg.enable_drag and cfg.drag_area_m2 > 0.0 and cfg.drag_coeff_cd > 0.0:
        atmosphere, atm_label = _build_atmosphere(cfg, sun, earth)
        dsst.addForceModel(
            DSSTAtmosphericDrag(
                atmosphere,
                float(cfg.drag_coeff_cd),
                float(cfg.drag_area_m2),
                mu,
            )
        )
        applied.append(f"DSSTAtmosphericDrag({atm_label})")

    if cfg.enable_sun_gravity:
        dsst.addForceModel(DSSTThirdBody(sun, mu))
        applied.append("DSSTThirdBody(Sun)")
    if cfg.enable_moon_gravity:
        dsst.addForceModel(DSSTThirdBody(CelestialBodyFactory.getMoon(), mu))
        applied.append("DSSTThirdBody(Moon)")
    if cfg.enable_ecom2_srp:
        dsst.addForceModel(_build_ecom2_force_model(cfg))
        applied.append(
            f"ECOM2(D0={cfg.ecom2_d0_nm_s2:+.3f}, Y0={cfg.ecom2_y0_nm_s2:+.3f}, B0={cfg.ecom2_b0_nm_s2:+.3f} nm/s^2)"
        )
    elif cfg.enable_srp and cfg.srp_area_m2 > 0.0 and cfg.srp_coeff_cr > 0.0:
        dsst.addForceModel(
            DSSTSolarRadiationPressure(
                float(cfg.srp_coeff_cr),
                float(cfg.srp_area_m2),
                sun,
                earth,
                mu,
            )
        )
        applied.append("DSSTSolarRadiationPressure")

    eph_gen = dsst.getEphemerisGenerator()
    end_state = dsst.propagate(initial_date, initial_date.shiftedBy(float(duration_s)))
    bounded = eph_gen.getGeneratedEphemeris()
    eff_dur = min(
        float(duration_s),
        max(0.0, float(end_state.getDate().durationFrom(initial_date))),
    )

    states = _sample_bounded_ephemeris(
        bounded_ephemeris=bounded,
        initial_state=SpacecraftState(equin_orbit, float(cfg.mass_kg)),
        initial_date=initial_date,
        epoch=epoch,
        effective_duration_s=eff_dur,
        step_s=step_s,
        output_frame=output_frame,
    )

    segment = EphemerisSegment(
        satellite_name=satellite.satellite_name or "SATELLITE",
        object_id="DSST-001",
        center_name="EARTH",
        coordinate_frame=output_frame_name,
        time_system="UTC",
        states=states,
        metadata={
            "propagation_engine": (
                f"Orekit DSSTPropagator ({cfg.dsst_propagation_type})"
            ),
            "integrator": integrator_name,
            "force_models": applied,
            "input_frame": input_frame_name,
            "output_frame": output_frame_name,
            "duration_s": eff_dur,
        },
    )
    return EphemerisSeries(
        source_format="orekit-dsst",
        source_file=satellite.source_file,
        segments=[segment],
    )


def propagate_orekit_analytical(
    satellite: SatelliteInput,
    duration_s: float,
    step_s: float = 60.0,
    method: Literal["keplerian", "eckstein_hechler", "brouwer_lyddane"] = (
        "eckstein_hechler"
    ),
    config: OrekitPropagatorConfig | None = None,
) -> EphemerisSeries:
    """Propagate using Orekit Keplerian, Eckstein-Hechler, or Brouwer-Lyddane."""
    cfg = config or OrekitPropagatorConfig()
    _validate_positive_finite("duration_s", duration_s)
    _validate_positive_finite("step_s", step_s)
    if satellite.epoch is None or not str(satellite.epoch).strip():
        raise ValueError("Satellite input must contain an epoch.")

    epoch = _parse_utc_epoch(satellite.epoch)
    ensure_orekit_initialized()

    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVector3D
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit
    from org.orekit.propagation.analytical import (
        BrouwerLyddanePropagator,
        EcksteinHechlerPropagator,
        KeplerianPropagator,
    )
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import Constants, PVCoordinates

    mu = float(cfg.central_body_mu_m3_s2 or Constants.WGS84_EARTH_MU)
    pos_tuple, vel_tuple = _resolve_cartesian_state(satellite, mu=mu)
    utc = TimeScalesFactory.getUTC()

    input_frame_name, input_frame = _resolve_orekit_frame(
        satellite.coordinate_frame, cfg.iers_conventions
    )
    output_frame_name, output_frame = _resolve_orekit_frame(
        cfg.output_frame, cfg.iers_conventions
    )
    propagation_frame = FramesFactory.getGCRF()

    seconds = epoch.second + epoch.microsecond / 1_000_000.0
    initial_date = AbsoluteDate(
        epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute, seconds, utc
    )
    input_pv = PVCoordinates(OrekitVector3D(*pos_tuple), OrekitVector3D(*vel_tuple))
    gcrf_pv = (
        input_frame.getTransformTo(
            propagation_frame, initial_date
        ).transformPVCoordinates(input_pv)
        if input_frame != propagation_frame
        else input_pv
    )
    initial_orbit = CartesianOrbit(gcrf_pv, propagation_frame, initial_date, mu)

    if method == "keplerian":
        propagator = KeplerianPropagator(initial_orbit)
        eng_label = "Orekit KeplerianPropagator"
        forces = ["TwoBodyKeplerian"]
    elif method == "eckstein_hechler":
        unnorm = GravityFieldFactory.getUnnormalizedProvider(6, 0)
        propagator = EcksteinHechlerPropagator(
            initial_orbit, float(cfg.mass_kg), unnorm
        )
        eng_label = "Orekit EcksteinHechlerPropagator"
        forces = ["ZonalHarmonics(J2..J6)"]
    else:
        unnorm = GravityFieldFactory.getUnnormalizedProvider(5, 0)
        propagator = BrouwerLyddanePropagator(
            initial_orbit,
            float(cfg.mass_kg),
            unnorm,
            float(cfg.brouwer_lyddane_m2_rad_s2),
        )
        eng_label = "Orekit BrouwerLyddanePropagator"
        forces = [
            "ZonalHarmonics(J2..J5)",
            f"M2Drag({cfg.brouwer_lyddane_m2_rad_s2})",
        ]

    offsets: list[float] = [0.0]
    nxt = float(step_s)
    while nxt < duration_s:
        offsets.append(nxt)
        nxt += float(step_s)
    if offsets[-1] != duration_s:
        offsets.append(float(duration_s))

    states: list[EphemerisState] = []
    for offset in offsets:
        state = propagator.propagate(initial_date.shiftedBy(float(offset)))
        pv = state.getPVCoordinates(output_frame)
        pos, vel = pv.getPosition(), pv.getVelocity()
        states.append(
            EphemerisState(
                epoch=_make_epoch_string(epoch + timedelta(seconds=offset)),
                position_m=Vector3D(
                    x=float(pos.getX()), y=float(pos.getY()), z=float(pos.getZ())
                ),
                velocity_m_s=Vector3D(
                    x=float(vel.getX()), y=float(vel.getY()), z=float(vel.getZ())
                ),
            )
        )

    segment = EphemerisSegment(
        satellite_name=satellite.satellite_name or "SATELLITE",
        object_id="ANA-001",
        center_name="EARTH",
        coordinate_frame=output_frame_name,
        time_system="UTC",
        states=states,
        metadata={
            "propagation_engine": eng_label,
            "force_models": forces,
            "input_frame": input_frame_name,
            "output_frame": output_frame_name,
            "duration_s": float(duration_s),
        },
    )
    return EphemerisSeries(
        source_format=f"orekit-{method}",
        source_file=satellite.source_file,
        segments=[segment],
    )


def propagate_cartesian(
    satellite: SatelliteInput,
    duration_s: float,
    step_s: float = 60.0,
    mass_kg: float = 1000.0,
    config: OrekitPropagatorConfig | None = None,
) -> EphemerisSeries:
    """Backward-compatible wrapper around propagate_orekit_numerical."""
    cfg = config or OrekitPropagatorConfig(
        mass_kg=mass_kg,
        gravity_degree=0,
        gravity_order=0,
        enable_drag=False,
        enable_sun_gravity=False,
        enable_moon_gravity=False,
        enable_srp=False,
        enable_relativity=False,
    )
    return propagate_orekit_numerical(
        satellite=satellite,
        duration_s=duration_s,
        step_s=step_s,
        config=cfg,
    )

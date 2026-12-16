"""NASA/ESA-grade Flight Dynamics: Box-Wing, Maneuvers, 6x6 STM, Passes & Eclipses."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from src.input_handlers.models import EphemerisState, Vector3D
from src.propagation.config import OrekitPropagatorConfig


def build_spacecraft_drag_and_srp(
    cfg: OrekitPropagatorConfig,
    sun: Any,
) -> tuple[Any, Any, str]:
    """Build either 3D BoxAndSolarArraySpacecraft or Isotropic drag/SRP models."""
    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVec3
    from org.orekit.forces.BoxAndSolarArraySpacecraft import (
        BoxAndSolarArraySpacecraft,
    )
    from org.orekit.forces.drag import IsotropicDrag
    from org.orekit.forces.radiation import IsotropicRadiationSingleCoefficient

    if cfg.spacecraft_shape == "BOX_AND_SOLAR_ARRAY":
        box_wing = BoxAndSolarArraySpacecraft(
            float(cfg.box_x_length_m),
            float(cfg.box_y_length_m),
            float(cfg.box_z_length_m),
            sun,
            float(cfg.solar_array_area_m2),
            OrekitVec3.PLUS_J,
            float(cfg.drag_coeff_cd),
            float(cfg.box_absorption_coeff),
            float(cfg.box_specular_coeff),
        )
        shape_tag = (
            f"BoxWing({cfg.box_x_length_m}x{cfg.box_y_length_m}x"
            f"{cfg.box_z_length_m}m+SA={cfg.solar_array_area_m2}m2)"
        )
        return box_wing, box_wing, shape_tag

    drag_sc = IsotropicDrag(float(cfg.drag_area_m2), float(cfg.drag_coeff_cd))
    srp_sc = IsotropicRadiationSingleCoefficient(
        float(cfg.srp_area_m2), float(cfg.srp_coeff_cr)
    )
    return drag_sc, srp_sc, "IsotropicCannonball"


def attach_planetary_and_pole_tide_forces(
    propagator: Any,
    cfg: OrekitPropagatorConfig,
    earth: Any,
    itrf: Any,
    iers: Any,
    applied_forces: list[str],
) -> None:
    """Attach full solar-system planetary third-body forces and IERS Ocean Pole Tide."""
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.forces.gravity import OceanPoleTide, ThirdBodyAttraction
    from org.orekit.frames import FramesFactory

    planet_flags = [
        (cfg.enable_mercury_gravity, "Mercury", CelestialBodyFactory.getMercury),
        (cfg.enable_venus_gravity, "Venus", CelestialBodyFactory.getVenus),
        (cfg.enable_mars_gravity, "Mars", CelestialBodyFactory.getMars),
        (cfg.enable_jupiter_gravity, "Jupiter", CelestialBodyFactory.getJupiter),
        (cfg.enable_saturn_gravity, "Saturn", CelestialBodyFactory.getSaturn),
        (cfg.enable_uranus_gravity, "Uranus", CelestialBodyFactory.getUranus),
        (cfg.enable_neptune_gravity, "Neptune", CelestialBodyFactory.getNeptune),
        (cfg.enable_pluto_gravity, "Pluto", CelestialBodyFactory.getPluto),
    ]
    for enabled, label, getter in planet_flags:
        if enabled:
            propagator.addForceModel(ThirdBodyAttraction(getter()))
            applied_forces.append(f"ThirdBody({label})")

    if cfg.enable_ocean_pole_tide:
        try:
            eop = FramesFactory.getEOPHistory(iers, True)
            if hasattr(earth, "getBodyFrame"):
                propagator.addForceModel(OceanPoleTide(itrf, eop))
                applied_forces.append("OceanPoleTide(IERS)")
        except RuntimeError:
            return


def attach_propulsive_maneuvers(
    propagator: Any,
    cfg: OrekitPropagatorConfig,
    initial_date: Any,
    inertial_frame: Any,
    applied_forces: list[str],
) -> list[dict[str, Any]]:
    """Attach Impulsive Delta-V and/or Constant-Thrust finite burns to Orekit."""
    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVec3
    from org.orekit.forces.maneuvers import ConstantThrustManeuver, ImpulseManeuver
    from org.orekit.propagation.events import (
        ApsideDetector,
        DateDetector,
        EventSlopeFilter,
        FilterType,
        NodeDetector,
    )

    scheduled_events: list[dict[str, Any]] = []

    if cfg.enable_impulsive_maneuver:
        dv_vec = OrekitVec3(
            float(cfg.impulsive_dv_x_m_s),
            float(cfg.impulsive_dv_y_m_s),
            float(cfg.impulsive_dv_z_m_s),
        )
        dv_mag = float(dv_vec.getNorm())
        if dv_mag > 0.0:
            orbit = propagator.getInitialState().getOrbit()
            trig = cfg.impulsive_trigger
            if trig == "ELAPSED_TIME":
                burn_date = initial_date.shiftedBy(float(cfg.impulsive_offset_s))
                detector = DateDetector(burn_date)
                trig_desc = f"T+{cfg.impulsive_offset_s:.1f}s"
            elif trig == "APOGEE":
                detector = EventSlopeFilter(
                    ApsideDetector(orbit), FilterType.TRIGGER_ONLY_INCREASING_EVENTS
                )
                trig_desc = "Apogee Crossing"
            elif trig == "PERIGEE":
                detector = EventSlopeFilter(
                    ApsideDetector(orbit), FilterType.TRIGGER_ONLY_DECREASING_EVENTS
                )
                trig_desc = "Perigee Crossing"
            else:
                detector = EventSlopeFilter(
                    NodeDetector(orbit, inertial_frame),
                    FilterType.TRIGGER_ONLY_INCREASING_EVENTS,
                )
                trig_desc = "Ascending Node"

            maneuver = ImpulseManeuver(detector, dv_vec, float(cfg.impulsive_isp_s))
            propagator.addEventDetector(maneuver)
            applied_forces.append(
                f"ImpulseManeuver({trig_desc}, dV={dv_mag:.2f}m/s, "
                f"Isp={cfg.impulsive_isp_s:.0f}s)"
            )
            scheduled_events.append(
                {
                    "type": "IMPULSIVE_BURN",
                    "trigger": trig_desc,
                    "dv_m_s": round(dv_mag, 4),
                    "isp_s": float(cfg.impulsive_isp_s),
                }
            )

    if cfg.enable_continuous_thrust and cfg.continuous_thrust_n > 0.0:
        dir_vec = OrekitVec3(
            float(cfg.continuous_dir_x),
            float(cfg.continuous_dir_y),
            float(cfg.continuous_dir_z),
        )
        if dir_vec.getNorm() > 0.0:
            burn_start = initial_date.shiftedBy(float(cfg.continuous_start_offset_s))
            ct_maneuver = ConstantThrustManeuver(
                burn_start,
                float(cfg.continuous_duration_s),
                float(cfg.continuous_thrust_n),
                float(cfg.continuous_isp_s),
                dir_vec.normalize(),
            )
            propagator.addForceModel(ct_maneuver)
            applied_forces.append(
                f"ConstantThrust(F={cfg.continuous_thrust_n}N, "
                f"dt={cfg.continuous_duration_s}s, Isp={cfg.continuous_isp_s}s)"
            )
            scheduled_events.append(
                {
                    "type": "CONTINUOUS_THRUST",
                    "trigger": f"T+{cfg.continuous_start_offset_s:.1f}s "
                    f"for {cfg.continuous_duration_s:.1f}s",
                    "thrust_n": float(cfg.continuous_thrust_n),
                    "isp_s": float(cfg.continuous_isp_s),
                }
            )

    return scheduled_events


def setup_stm_covariance_provider(
    propagator: Any,
    cfg: OrekitPropagatorConfig,
    initial_state: Any,
) -> Any | None:
    """Attach Orekit's 6x6 State Transition Matrix & StateCovarianceMatrixProvider."""
    if not cfg.enable_covariance_stm:
        return None

    try:
        from org.hipparchus.linear import MatrixUtils
        from org.orekit.orbits import OrbitType, PositionAngleType
        from org.orekit.propagation import (
            StateCovariance,
            StateCovarianceMatrixProvider,
        )

        stm_harvester = propagator.setupMatricesComputation("stm", None, None)
        p0 = float(cfg.init_pos_sigma_m) ** 2
        v0 = float(cfg.init_vel_sigma_m_s) ** 2
        cov_mat = MatrixUtils.createRealDiagonalMatrix([p0, p0, p0, v0, v0, v0])
        init_cov = StateCovariance(
            cov_mat,
            initial_state.getDate(),
            initial_state.getFrame(),
            OrbitType.CARTESIAN,
            PositionAngleType.TRUE,
        )
        cov_provider = StateCovarianceMatrixProvider(
            "covariance", "stm", stm_harvester, init_cov
        )
        propagator.addAdditionalStateProvider(cov_provider)
        return cov_provider
    except RuntimeError:
        return None


def extract_state_sigma(
    cov_provider: Any | None,
    state: Any,
) -> tuple[Vector3D | None, Vector3D | None]:
    """Extract 1-sigma position (m) and velocity (m/s) uncertainties from 6x6 STM."""
    if cov_provider is None:
        return None, None
    try:
        cov = cov_provider.getStateCovariance(state)
        mat = cov.getMatrix()
        sx = math.sqrt(max(0.0, float(mat.getEntry(0, 0))))
        sy = math.sqrt(max(0.0, float(mat.getEntry(1, 1))))
        sz = math.sqrt(max(0.0, float(mat.getEntry(2, 2))))
        svx = math.sqrt(max(0.0, float(mat.getEntry(3, 3))))
        svy = math.sqrt(max(0.0, float(mat.getEntry(4, 4))))
        svz = math.sqrt(max(0.0, float(mat.getEntry(5, 5))))
        return (
            Vector3D(x=sx, y=sy, z=sz),
            Vector3D(x=svx, y=svy, z=svz),
        )
    except RuntimeError:
        return None, None


def compute_station_passes_and_eclipses(
    states: list[EphemerisState],
    output_frame: Any,
    initial_date: Any,
    initial_epoch_dt: datetime,
    step_s: float,
    cfg: OrekitPropagatorConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float] | None]:
    """Compute Ground-Station AOS/LOS passes & Umbra eclipse logs via Orekit."""
    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVec3
    from org.orekit.bodies import CelestialBodyFactory, GeodeticPoint, OneAxisEllipsoid
    from org.orekit.frames import FramesFactory, TopocentricFrame
    from org.orekit.utils import Constants, IERSConventions

    passes: list[dict[str, Any]] = []
    eclipses: list[dict[str, Any]] = []
    station_marker: dict[str, float] | None = None

    if not getattr(
        cfg, "enable_ground_station", getattr(cfg, "enable_pass_analysis", False)
    ) and not getattr(
        cfg, "enable_eclipse_log", getattr(cfg, "enable_eclipse_analysis", False)
    ):
        return passes, eclipses, station_marker

    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(
        Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
        Constants.WGS84_EARTH_FLATTENING,
        itrf,
    )
    sun = CelestialBodyFactory.getSun()
    gcrf = FramesFactory.getGCRF()

    topo: Any | None = None
    if getattr(
        cfg, "enable_ground_station", getattr(cfg, "enable_pass_analysis", False)
    ):
        gp = GeodeticPoint(
            math.radians(float(cfg.station_lat_deg)),
            math.radians(float(cfg.station_lon_deg)),
            float(cfg.station_alt_m),
        )
        topo = TopocentricFrame(earth, gp, cfg.station_name)
        st_itrf = earth.transform(gp)
        st_init = itrf.getTransformTo(output_frame, initial_date).transformPosition(
            st_itrf
        )
        station_marker = {
            "lat_deg": float(cfg.station_lat_deg),
            "lon_deg": float(cfg.station_lon_deg),
            "x_km": float(st_init.getX()) / 1000.0,
            "y_km": float(st_init.getY()) / 1000.0,
            "z_km": float(st_init.getZ()) / 1000.0,
        }

    in_pass = False
    aos_epoch = ""
    aos_offset = 0.0
    max_el_deg = 0.0
    min_range_km = 1e12

    in_umbra = False
    umbra_start = ""
    umbra_offset = 0.0

    r_earth = float(Constants.WGS84_EARTH_EQUATORIAL_RADIUS)
    r_sun = 696_000_000.0

    for idx, st in enumerate(states):
        offset = min(idx * float(step_s), (len(states) - 1) * float(step_s))
        if idx == len(states) - 1:
            dt_cur = datetime.fromisoformat(st.epoch.replace("Z", "+00:00"))
            offset = (dt_cur - initial_epoch_dt).total_seconds()
        cur_date = initial_date.shiftedBy(float(offset))
        pos_vec = OrekitVec3(st.position_m.x, st.position_m.y, st.position_m.z)

        if topo is not None:
            el_rad = float(topo.getElevation(pos_vec, output_frame, cur_date))
            el_deg = math.degrees(el_rad)
            rng_km = float(topo.getRange(pos_vec, output_frame, cur_date)) / 1000.0
            if el_deg >= getattr(
                cfg, "station_min_el_deg", getattr(cfg, "min_elevation_deg", 10.0)
            ):
                if not in_pass:
                    in_pass = True
                    aos_epoch = st.epoch
                    aos_offset = offset
                    max_el_deg = el_deg
                    min_range_km = rng_km
                else:
                    max_el_deg = max(max_el_deg, el_deg)
                    min_range_km = min(min_range_km, rng_km)
            elif in_pass:
                in_pass = False
                passes.append(
                    {
                        "station": cfg.station_name,
                        "aos_utc": aos_epoch,
                        "los_utc": st.epoch,
                        "duration_min": round((offset - aos_offset) / 60.0, 2),
                        "max_elevation_deg": round(max_el_deg, 2),
                        "min_slant_range_km": round(min_range_km, 2),
                    }
                )

        if getattr(
            cfg, "enable_eclipse_log", getattr(cfg, "enable_eclipse_analysis", False)
        ):
            sat_gcrf = (
                output_frame.getTransformTo(gcrf, cur_date).transformPosition(pos_vec)
                if output_frame != gcrf
                else pos_vec
            )
            sun_gcrf = sun.getPVCoordinates(cur_date, gcrf).getPosition()
            r_sat = float(sat_gcrf.getNorm())
            s_dist = float(sun_gcrf.getNorm())
            dot_val = float(sat_gcrf.dotProduct(sun_gcrf))
            is_shadow = False
            if dot_val < 0.0 and r_sat > 0.0 and s_dist > 0.0:
                cos_ang = max(-1.0, min(1.0, dot_val / (r_sat * s_dist)))
                perp_dist = r_sat * math.sqrt(max(0.0, 1.0 - cos_ang * cos_ang))
                alpha_umb = math.asin(max(-1.0, min(1.0, (r_sun - r_earth) / s_dist)))
                r_umb = max(0.0, r_earth - abs(dot_val / s_dist) * math.tan(alpha_umb))
                is_shadow = perp_dist <= r_umb

            if is_shadow and not in_umbra:
                in_umbra = True
                umbra_start = st.epoch
                umbra_offset = offset
            elif not is_shadow and in_umbra:
                in_umbra = False
                eclipses.append(
                    {
                        "event": "UMBRA_ECLIPSE",
                        "entry_utc": umbra_start,
                        "exit_utc": st.epoch,
                        "duration_min": round((offset - umbra_offset) / 60.0, 2),
                    }
                )

    if in_pass and states:
        last_dt = datetime.fromisoformat(states[-1].epoch.replace("Z", "+00:00"))
        end_off = (last_dt - initial_epoch_dt).total_seconds()
        passes.append(
            {
                "station": cfg.station_name,
                "aos_utc": aos_epoch,
                "los_utc": states[-1].epoch,
                "duration_min": round((end_off - aos_offset) / 60.0, 2),
                "max_elevation_deg": round(max_el_deg, 2),
                "min_slant_range_km": round(min_range_km, 2),
            }
        )
    if in_umbra and states:
        last_dt = datetime.fromisoformat(states[-1].epoch.replace("Z", "+00:00"))
        end_off = (last_dt - initial_epoch_dt).total_seconds()
        eclipses.append(
            {
                "event": "UMBRA_ECLIPSE",
                "entry_utc": umbra_start,
                "exit_utc": states[-1].epoch,
                "duration_min": round((end_off - umbra_offset) / 60.0, 2),
            }
        )

    return passes, eclipses, station_marker

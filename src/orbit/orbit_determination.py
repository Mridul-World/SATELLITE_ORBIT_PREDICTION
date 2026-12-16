"""Batch Least-Squares Orbit Determination (OD) powered by Orekit 13.1."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from src.input_handlers.models import SatelliteInput
from src.propagation import numerical_propagator as _num_mod


@dataclass
class PositionObservation:
    """3D Cartesian position measurement (e.g., GNSS / precision tracking) in GCRF."""

    epoch_utc: str
    position_m: tuple[float, float, float]
    sigma_m: float = 50.0


@dataclass
class OrbitDeterminationResult:
    """Estimated state vector, solve-for parameters, and residual diagnostics."""

    estimated_epoch_utc: str
    estimated_position_m: tuple[float, float, float]
    estimated_velocity_m_s: tuple[float, float, float]
    estimated_cd: float
    initial_position_correction_m: float
    initial_velocity_correction_m_s: float
    post_fit_rms_m: float
    iterations: int
    evaluations: int
    converged: bool


def _init_orekit_jvm() -> None:
    """Bootstrap Orekit JVM using the repository numerical propagator initializer."""
    for attr in dir(_num_mod):
        low = attr.lower()
        if "orekit" in low and ("init" in low or "boot" in low or "setup" in low):
            fn = getattr(_num_mod, attr)
            if callable(fn):
                fn()
                return
    import jpype

    if not jpype.isJVMStarted():
        import orekit_jpype as orekit

        orekit.initVM()


def _to_absolute_date(epoch_utc: str) -> object:
    from org.orekit.time import AbsoluteDate, TimeScalesFactory

    dt = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00")).astimezone(
        timezone.utc
    )
    sec = dt.second + dt.microsecond * 1e-6
    return AbsoluteDate(
        dt.year, dt.month, dt.day, dt.hour, dt.minute, sec, TimeScalesFactory.getUTC()
    )


def run_batch_ls_orbit_determination(
    initial_guess: SatelliteInput,
    observations: Sequence[PositionObservation],
    *,
    gravity_degree: int = 20,
    gravity_order: int = 20,
    estimate_drag_cd: bool = True,
    initial_cd: float = 2.0,
    mass_kg: float = 1000.0,
    drag_area_m2: float = 10.0,
    srp_area_m2: float = 10.0,
    srp_coeff_cr: float = 1.3,
    max_iterations: int = 60,
    max_evaluations: int = 250,
) -> OrbitDeterminationResult:
    """Fit a high-fidelity numerical orbit (and optional Cd) to 3D position observations."""
    if len(observations) < 3:
        raise ValueError(
            "At least 3 observations are required for 6-DOF orbit determination."
        )
    if initial_guess.position_m is None or initial_guess.velocity_m_s is None:
        raise ValueError("initial_guess must specify position_m and velocity_m_s.")

    _init_orekit_jvm()

    from org.hipparchus.geometry.euclidean.threed import Vector3D as OrekitVector3D
    from org.hipparchus.optim.nonlinear.vector.leastsquares import (
        LevenbergMarquardtOptimizer,
    )
    from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
    from org.orekit.estimation.leastsquares import BatchLSEstimator
    from org.orekit.estimation.measurements import (
        ObservableSatellite,
        Position,
    )
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    from org.orekit.forces.gravity import (
        HolmesFeatherstoneAttractionModel,
        ThirdBodyAttraction,
    )
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.forces.radiation import (
        IsotropicRadiationSingleCoefficient,
        SolarRadiationPressure,
    )
    from org.orekit.frames import FramesFactory
    from org.orekit.models.earth.atmosphere import HarrisPriester
    from org.orekit.orbits import CartesianOrbit, PositionAngleType
    from org.orekit.propagation.conversion import (
        DormandPrince853IntegratorBuilder,
        NumericalPropagatorBuilder,
    )
    from org.orekit.utils import Constants, IERSConventions, PVCoordinates

    gcrf = FramesFactory.getGCRF()
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(
        Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
        Constants.WGS84_EARTH_FLATTENING,
        itrf,
    )
    mu = Constants.EIGEN5C_EARTH_MU
    t0 = _to_absolute_date(initial_guess.epoch)

    r0_in = np.array(
        [
            initial_guess.position_m.x,
            initial_guess.position_m.y,
            initial_guess.position_m.z,
        ],
        dtype=float,
    )
    v0_in = np.array(
        [
            initial_guess.velocity_m_s.x,
            initial_guess.velocity_m_s.y,
            initial_guess.velocity_m_s.z,
        ],
        dtype=float,
    )
    pv0 = PVCoordinates(
        OrekitVector3D(float(r0_in[0]), float(r0_in[1]), float(r0_in[2])),
        OrekitVector3D(float(v0_in[0]), float(v0_in[1]), float(v0_in[2])),
    )
    init_orbit = CartesianOrbit(pv0, gcrf, t0, mu)

    integrator_builder = DormandPrince853IntegratorBuilder(0.001, 60.0, 1e-3)
    prop_builder = NumericalPropagatorBuilder(
        init_orbit, integrator_builder, PositionAngleType.TRUE, 100.0
    )
    prop_builder.setMass(float((initial_guess.metadata or {}).get("mass_kg", mass_kg)))

    grav_provider = GravityFieldFactory.getNormalizedProvider(
        int(gravity_degree), int(gravity_order)
    )
    prop_builder.addForceModel(HolmesFeatherstoneAttractionModel(itrf, grav_provider))

    sun = CelestialBodyFactory.getSun()
    moon = CelestialBodyFactory.getMoon()
    prop_builder.addForceModel(ThirdBodyAttraction(sun))
    prop_builder.addForceModel(ThirdBodyAttraction(moon))

    atm = HarrisPriester(sun, earth)
    iso_drag = IsotropicDrag(float(drag_area_m2), float(initial_cd))
    prop_builder.addForceModel(DragForce(atm, iso_drag))

    iso_srp = IsotropicRadiationSingleCoefficient(
        float(srp_area_m2), float(srp_coeff_cr)
    )
    prop_builder.addForceModel(SolarRadiationPressure(sun, earth, iso_srp))

    cd_driver = None
    for drv in prop_builder.getPropagationParametersDrivers().getDrivers():
        if "drag" in str(drv.getName()).lower() or "cd" in str(drv.getName()).lower():
            cd_driver = drv
            if estimate_drag_cd:
                drv.setSelected(True)

    optimizer = LevenbergMarquardtOptimizer()
    estimator = BatchLSEstimator(optimizer, prop_builder)
    estimator.setParametersConvergenceThreshold(1e-3)
    estimator.setMaxIterations(int(max_iterations))
    estimator.setMaxEvaluations(int(max_evaluations))

    sat_obs = ObservableSatellite(0)
    for obs in observations:
        obs_date = _to_absolute_date(obs.epoch_utc)
        obs_vec = OrekitVector3D(
            float(obs.position_m[0]), float(obs.position_m[1]), float(obs.position_m[2])
        )
        meas = Position(obs_date, obs_vec, float(obs.sigma_m), 1.0, sat_obs)
        estimator.addMeasurement(meas)

    estimated_props = estimator.estimate()
    est_state = estimated_props[0].getInitialState()
    est_pv = est_state.getPVCoordinates(gcrf)
    p_est = est_pv.getPosition()
    v_est = est_pv.getVelocity()

    r_est = np.array(
        [float(p_est.getX()), float(p_est.getY()), float(p_est.getZ())], dtype=float
    )
    v_est_arr = np.array(
        [float(v_est.getX()), float(v_est.getY()), float(v_est.getZ())], dtype=float
    )

    est_cd_val = (
        float(cd_driver.getValue()) if cd_driver is not None else float(initial_cd)
    )
    eval_opt = estimator.getOptimum()
    rms_val = float(eval_opt.getRMS()) if eval_opt is not None else 0.0

    sq_err = []
    propagator = estimated_props[0]
    for obs in observations:
        obs_date = _to_absolute_date(obs.epoch_utc)
        pred_p = propagator.propagate(obs_date).getPVCoordinates(gcrf).getPosition()
        dx = float(pred_p.getX()) - obs.position_m[0]
        dy = float(pred_p.getY()) - obs.position_m[1]
        dz = float(pred_p.getZ()) - obs.position_m[2]
        sq_err.append(dx * dx + dy * dy + dz * dz)
    post_rms_m = float(math.sqrt(sum(sq_err) / len(sq_err))) if sq_err else rms_val

    return OrbitDeterminationResult(
        estimated_epoch_utc=initial_guess.epoch,
        estimated_position_m=(float(r_est[0]), float(r_est[1]), float(r_est[2])),
        estimated_velocity_m_s=(
            float(v_est_arr[0]),
            float(v_est_arr[1]),
            float(v_est_arr[2]),
        ),
        estimated_cd=est_cd_val,
        initial_position_correction_m=float(np.linalg.norm(r_est - r0_in)),
        initial_velocity_correction_m_s=float(np.linalg.norm(v_est_arr - v0_in)),
        post_fit_rms_m=post_rms_m,
        iterations=int(estimator.getIterationsCount()),
        evaluations=int(estimator.getEvaluationsCount()),
        converged=True,
    )

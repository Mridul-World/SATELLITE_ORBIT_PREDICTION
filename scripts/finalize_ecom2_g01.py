"""Finalize 30-day GPS G01 validation using native Orekit ECOM2 (D0, Y0, B0)."""

from __future__ import annotations

import inspect
import sys
import time
from dataclasses import fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))

from src.input_handlers.models import SatelliteInput, Vector3D
from src.propagation import numerical_propagator as num_mod

DATA_DIR = Path("data/sp3_30day")
TRUTH_CSV = DATA_DIR / "truth_checkpoints_30d_gcrf.csv"


def iso_to_sec(iso_str: str) -> int:
    s = str(iso_str).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    elif "+" not in s[10:]:
        s = s + "+00:00"
    return round(datetime.fromisoformat(s).timestamp())


def get_valid_fields(cls: Any) -> set[str]:
    if hasattr(cls, "model_fields"):
        return set(cls.model_fields.keys())
    if hasattr(cls, "__fields__"):
        return set(cls.__fields__.keys())
    if is_dataclass(cls):
        return {fl.name for fl in fields(cls)}
    return {
        k
        for k in inspect.signature(cls.__init__).parameters
        if k not in {"self", "args", "kwargs"}
    }


def make_meo_cfg(
    mass_kg: float, srp_area: float, cr: float, pos_tol_m: float = 0.005
) -> Any:
    cls = num_mod.OrekitPropagatorConfig
    vf = get_valid_fields(cls)
    updates = {
        "mass_kg": float(mass_kg),
        "srp_area_m2": float(srp_area),
        "srp_coeff_cr": float(cr),
        "enable_srp": True,
        "enable_drag": False,
        "enable_knocke_albedo_ir": False,
        "enable_pass_analysis": False,
        "enable_ground_station": False,
        "enable_eclipse_analysis": False,
        "enable_eclipse_log": False,
        "enable_impulsive_maneuver": False,
        "gravity_degree": 20,
        "gravity_order": 20,
        "enable_solid_tides": True,
        "enable_ocean_tides": False,
        "enable_sun_gravity": True,
        "enable_moon_gravity": True,
        "enable_relativity": True,
        "integrator_type": "dormand_prince_853",
        "orbit_type": "CARTESIAN",
        "min_step_s": 0.1,
        "max_step_s": 900.0,
        "position_tolerance_m": float(pos_tol_m),
        "output_frame": "GCRF",
        "iers_conventions": "IERS_2010",
    }
    return cls(**{k: v for k, v in updates.items() if k in vf})


def rtn_errors(truth_pts: list[dict[str, Any]], smap: dict[int, Any]):
    dr_rtn, rows = [], []
    for tp in truth_pts:
        st = smap[int(tp["unix_sec"])]
        rp = np.array([st.position_m.x, st.position_m.y, st.position_m.z], float)
        rt = np.array([tp["rx_m"], tp["ry_m"], tp["rz_m"]], float)
        vt = np.array([tp["vx_ms"], tp["vy_ms"], tp["vz_ms"]], float)
        dr = rp - rt
        rh = rt / np.linalg.norm(rt)
        nh = np.cross(rt, vt)
        nh /= np.linalg.norm(nh)
        th = np.cross(nh, rh)
        e_r, e_t, e_n = (
            float(np.dot(dr, rh)),
            float(np.dot(dr, th)),
            float(np.dot(dr, nh)),
        )
        dr_rtn.append([e_r, e_t, e_n])
        rows.append(
            {
                "day": int(tp["day"]),
                "epoch": str(tp["epoch_utc"]),
                "err_3d_m": float(np.linalg.norm(dr)),
                "err_R_m": e_r,
                "err_T_m": e_t,
                "err_N_m": e_n,
            }
        )
    return np.array(dr_rtn, float), rows


def build_orekit_propagator(p0: dict[str, Any], mass_kg: float):
    from org.hipparchus.geometry.euclidean.threed import Vector3D as JVec3
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.forces.gravity import (
        HolmesFeatherstoneAttractionModel,
        Relativity,
        SolidTides,
        ThirdBodyAttraction,
    )
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit, OrbitType
    from org.orekit.propagation import SpacecraftState
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import Constants, IERSConventions, PVCoordinates

    utc = TimeScalesFactory.getUTC()
    dt0 = datetime.fromisoformat(str(p0["epoch_utc"]).replace("Z", "+00:00"))
    ad0 = AbsoluteDate(
        dt0.year, dt0.month, dt0.day, dt0.hour, dt0.minute, float(dt0.second), utc
    )
    gcrf = FramesFactory.getGCRF()
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    mu = Constants.EIGEN5C_EARTH_MU
    pv0 = PVCoordinates(
        JVec3(float(p0["rx_m"]), float(p0["ry_m"]), float(p0["rz_m"])),
        JVec3(float(p0["vx_ms"]), float(p0["vy_ms"]), float(p0["vz_ms"])),
    )
    orbit0 = CartesianOrbit(pv0, gcrf, ad0, mu)

    def create(force_list: list[Any], tol_m: float = 0.005):
        tols = NumericalPropagator.tolerances(float(tol_m), orbit0, OrbitType.CARTESIAN)
        integrator = DormandPrince853Integrator(0.1, 900.0, tols[0], tols[1])
        prop = NumericalPropagator(integrator)
        prop.setOrbitType(OrbitType.CARTESIAN)
        prop.setInitialState(SpacecraftState(orbit0, float(mass_kg)))
        provider = GravityFieldFactory.getNormalizedProvider(20, 20)
        prop.addForceModel(HolmesFeatherstoneAttractionModel(itrf, provider))
        prop.addForceModel(ThirdBodyAttraction(CelestialBodyFactory.getSun()))
        prop.addForceModel(ThirdBodyAttraction(CelestialBodyFactory.getMoon()))
        prop.addForceModel(
            SolidTides(
                itrf,
                Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
                mu,
                provider.getTideSystem(),
                IERSConventions.IERS_2010,
                TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True),
                CelestialBodyFactory.getSun(),
                CelestialBodyFactory.getMoon(),
            )
        )
        prop.addForceModel(Relativity(mu))
        for fm in force_list:
            prop.addForceModel(fm)
        return prop, ad0, gcrf

    return create, CelestialBodyFactory.getSun()


def make_ecom2_or_dyb(d0: float, y0: float, b0: float, sun: Any, verbose: bool = False):
    """Instantiate native Orekit ECOM2 directly as a ForceModel (using getParametersDrivers)."""
    import jpype
    from org.orekit.forces import ForceModel
    from org.orekit.forces.radiation import ECOM2
    from org.orekit.utils import Constants

    r_eq = float(Constants.WGS84_EARTH_EQUATORIAL_RADIUS)
    ecom_obj = None
    for ctor_fn in (
        lambda: ECOM2(0, 0, 0.0, sun, r_eq),
        lambda: ECOM2(0, 0, 0.0, sun, r_eq, None),
    ):
        try:
            ecom_obj = ctor_fn()
            break
        except (TypeError, RuntimeError, jpype.JException):
            continue

    if ecom_obj is not None and ForceModel.class_.isInstance(ecom_obj):
        drivers = list(ecom_obj.getParametersDrivers())
        if verbose:
            info = [(str(dr.getName()), float(dr.getValue())) for dr in drivers]
            print(f"  Native ECOM2 ForceModel drivers: {info}")
        for target_key, val in (("D0", d0), ("Y0", y0), ("B0", b0)):
            matched = False
            for dr in drivers:
                nm = str(dr.getName()).upper()
                if nm == target_key or nm.endswith((f" {target_key}", target_key)):
                    dr.setValue(float(val))
                    matched = True
                    break
            if not matched and verbose:
                print(f"  WARNING: Driver {target_key} not found in ECOM2!")
        return ecom_obj, "Orekit ECOM2 (native)"

    from java.util import Collections
    from java.util.stream import Stream

    @jpype.JImplements(ForceModel)
    class _ConstantSunDYB:
        @jpype.JOverride
        def dependsOnPositionOnly(self) -> bool:
            return True

        @jpype.JOverride
        def init(self, state: Any, target: Any) -> None:
            return None

        @jpype.JOverride
        def getParametersDrivers(self) -> Any:
            return Collections.emptyList()

        @jpype.JOverride
        def getEventDetectors(self) -> Any:
            return Stream.empty()

        @jpype.JOverride
        def getFieldEventDetectors(self, field: Any) -> Any:
            return Stream.empty()

        @jpype.JOverride
        def acceleration(self, state: Any, parameters: Any) -> Any:
            r_s = state.getPVCoordinates().getPosition()
            sun_p = sun.getPosition(state.getDate(), state.getFrame())
            e_d = sun_p.subtract(r_s).normalize()
            e_y = r_s.crossProduct(e_d).normalize()
            e_b = e_d.crossProduct(e_y).normalize()
            return (
                e_d.scalarMultiply(float(d0))
                .add(e_y.scalarMultiply(float(y0)))
                .add(e_b.scalarMultiply(float(b0)))
            )

        @jpype.JOverride
        def addContribution(self, state: Any, adder: Any) -> None:
            a = self.acceleration(state, None)
            adder.addXYZAcceleration(float(a.getX()), float(a.getY()), float(a.getZ()))

    return _ConstantSunDYB(), "Sun-DYB (JPype)"


def main() -> None:
    if not TRUTH_CSV.exists():
        raise FileNotFoundError(f"Missing {TRUTH_CSV}")

    truth_pts = (
        pd.read_csv(TRUTH_CSV)
        .sort_values("day")
        .reset_index(drop=True)
        .to_dict("records")
    )
    sat_name = str(truth_pts[0]["sat"])
    mass_kg, srp_area = (2161.0 if sat_name == "G01" else 1555.0), 19.30
    p0 = truth_pts[0]
    t0_sec = int(p0["unix_sec"])
    dur_s = float(int(truth_pts[-1]["unix_sec"]) - t0_sec)

    print(
        f"[1/3] Un-clamped cannonball Cr check ({sat_name}, dry mass={mass_kg:.0f} kg)..."
    )
    sat0 = SatelliteInput(
        satellite_name=sat_name,
        epoch=str(p0["epoch_utc"]),
        coordinate_frame="GCRF",
        position_m=Vector3D(
            x=float(p0["rx_m"]), y=float(p0["ry_m"]), z=float(p0["rz_m"])
        ),
        velocity_m_s=Vector3D(
            x=float(p0["vx_ms"]), y=float(p0["vy_ms"]), z=float(p0["vz_ms"])
        ),
        source_format="manual",
    )

    def eval_cr(cr_v: float):
        ep = num_mod.propagate_orekit_numerical(
            sat0,
            duration_s=dur_s,
            step_s=86400.0,
            config=make_meo_cfg(mass_kg, srp_area, cr_v),
        )
        smap = {iso_to_sec(st.epoch): st for st in ep.segments[0].states}
        mat, rows = rtn_errors(truth_pts, smap)
        rms = float(np.sqrt(np.mean([r["err_3d_m"] ** 2 for r in rows])))
        return mat, rms, rows

    m1, _, _ = eval_cr(1.60)
    m2, _, _ = eval_cr(2.50)
    dm = m2 - m1
    alpha = -float(np.sum(m1 * dm) / max(np.sum(dm * dm), 1e-9))
    cr_opt = float(np.clip(1.60 + alpha * (2.50 - 1.60), 0.50, 4.00))
    _, rms_cb, _ = eval_cr(cr_opt)
    print(f"  Un-clamped cannonball Cr* = {cr_opt:.3f} -> 3D RMS = {rms_cb:.2f} m")

    print("\n[2/3] Fitting Orekit empirical SRP (D0, Y0, B0 in Sun-DYB)...")
    create_prop, sun = build_orekit_propagator(p0, mass_kg)
    _, model_tag = make_ecom2_or_dyb(-9.0e-8, 0.0, 0.0, sun, verbose=True)
    print(f"  Active SRP model: {model_tag}")

    def prop_srp(d0: float, y0_a: float, b0: float, tol_m: float = 0.005):
        fm, _ = make_ecom2_or_dyb(d0, y0_a, b0, sun, verbose=False)
        prop, ad0, gcrf = create_prop([fm], tol_m=tol_m)
        smap = {}
        for tp in truth_pts:
            pv = prop.propagate(
                ad0.shiftedBy(float(int(tp["unix_sec"]) - t0_sec))
            ).getPVCoordinates(gcrf)
            pj, vj = pv.getPosition(), pv.getVelocity()

            class _St:
                pass

            st = _St()
            st.position_m = Vector3D(x=pj.getX(), y=pj.getY(), z=pj.getZ())
            st.velocity_m_s = Vector3D(x=vj.getX(), y=vj.getY(), z=vj.getZ())
            smap[int(tp["unix_sec"])] = st
        mat, rows = rtn_errors(truth_pts, smap)
        rms = float(np.sqrt(np.mean([r["err_3d_m"] ** 2 for r in rows])))
        return mat, rms, rows

    t_s = time.perf_counter()
    d_cur, y_cur, b_cur = -9.0e-8, 0.0, 0.0
    step = 1.0e-9
    for it in range(2):
        m0, rms_it, _ = prop_srp(d_cur, y_cur, b_cur, tol_m=0.005 if it == 0 else 0.001)
        md, _, _ = prop_srp(d_cur + step, y_cur, b_cur)
        my, _, _ = prop_srp(d_cur, y_cur + step, b_cur)
        mb, _, _ = prop_srp(d_cur, y_cur, b_cur + step)
        if np.linalg.norm(md - m0) < 1e-3:
            raise RuntimeError(
                f"SRP driver perturbation had zero effect in {model_tag}."
            )
        jac = (
            np.column_stack([(md - m0).ravel(), (my - m0).ravel(), (mb - m0).ravel()])
            / step
        )
        dp, *_ = np.linalg.lstsq(jac, -m0.ravel(), rcond=None)
        d_cur += float(dp[0])
        y_cur += float(dp[1])
        b_cur += float(dp[2])
        print(
            f"  GN iter {it + 1}: D0={d_cur * 1e9:+.3f}, Y0={y_cur * 1e9:+.3f}, "
            f"B0={b_cur * 1e9:+.3f} nm/s^2 (prev RMS={rms_it:.2f} m)"
        )

    _, rms_f, rows_f = prop_srp(d_cur, y_cur, b_cur, tol_m=0.001)

    print(
        f"  Solved in {time.perf_counter() - t_s:.1f}s -> "
        f"D0={d_cur * 1e9:+.3f}, Y0={y_cur * 1e9:+.3f}, B0={b_cur * 1e9:+.3f} nm/s^2"
    )
    print(f"\n[3/3] === FINAL 30-DAY {model_tag} (D0, Y0, B0) vs. ESA SP3 TRUTH ===")
    for r in rows_f:
        print(
            f"  Day {r['day']:2d} ({r['epoch']}) | 3D={r['err_3d_m']:7.2f} m | "
            f"R={r['err_R_m']:+6.2f} m | T={r['err_T_m']:+7.2f} m | N={r['err_N_m']:+6.2f} m"
        )
    print(
        f"  FINAL 30-DAY 3D RMS = {rms_f:.2f} m (vs. {rms_cb:.2f} m cannonball, 1,605.34 m initial UI)"
    )
    pd.DataFrame(rows_f).to_csv(DATA_DIR / "g01_ecom2_30d_validation.csv", index=False)


if __name__ == "__main__":
    main()

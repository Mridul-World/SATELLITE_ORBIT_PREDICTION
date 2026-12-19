# Satellite Orbit Prediction & Flight Dynamics Suite

A hybrid astrodynamics and flight-dynamics console pairing **Java Orekit** (numerical `DormandPrince853`, semi-analytical `DSST`, analytical `Eckstein-Hechler`, `Brouwer-Lyddane`, `Keplerian`, and `SGP4/SDP4`) with a zero-flicker **HTML5 2D Canvas + WebGL 1.0** real-time satellite tracker synced to `1x` UTC.

* **Full Technical Manual:** [`docs/Satellite_Orbit_Prediction_Technical_Manual.docx`](docs/Satellite_Orbit_Prediction_Technical_Manual.docx) *(complete input/output dictionary, formulas, topocentric tracking derivations, worked `SENTINEL-LEO` example, and glossary)*
* **Testing Data & Validation Results Sheet:** [Google Sheets — Test Data Results](https://docs.google.com/spreadsheets/d/1OzFnHTJXRaFUBtPhVYQoAXgBIBUNX1rT69chqtQkBhQ/edit?usp=sharing)

---

## Flowcharts

### End-to-End System & Live 2D/3D Tracker Architecture
![End-to-End System Architecture Flowchart](docs/images/system_architecture_flowchart.png)

### Satellite Orbit Prediction Pipeline (ISO-5807)
![Satellite Orbit Prediction Pipeline Flowchart](docs/images/orbit_prediction_flowchart.png)

---

## Validation Benchmarks

All numerical accuracy benchmarks are evaluated against independent, non-TLE space-agency truth ephemerides.

| Regime & Truth Source | Arc Length | Baseline (Uncalibrated) | Validated Configuration | Final 3D RMS | R / T / N RMS |
| :--- | :--- | ---: | :--- | ---: | :--- |
| **LEO Drag — NASA JSC ISS Public OEM** (`447` 4-min epochs) | `29.73 hr` *(~3-day ballistic window)* | `1,301.25 m` (`F10.7 = 150, Ap = 15`) | `DP853`, `50x50` gravity, tides, GR, SRP, `NRLMSISE-00` (`F10.7 = 118, Ap = 8`, `m = 477,610 kg`, `A = 1,209.7 m^2`, `Cd = 1.65`) | **`24.66 m`** (`52.8x` reduction) | `8.53 m` / `22.59 m` / `4.98 m` |
| **MEO SRP — ESA/ESOC Final `.SP3` GPS `G01`** (`60.17` orbits, `10,041,103 km`) | `30.00 days` (`7` checkpoints) | `1,605.34 m` (scalar `Cr = 1.60`); `548.71 m` scalar ceiling (`Cr* = 2.942`) | `DP853`, `20x20` gravity, tides, Sun/Moon, GR, native Orekit **`ECOM2`** (`D0 = -83.752`, `Y0 = -0.547`, `B0 = +1.885 nm/s^2`) | **`3.35 m`** (`4.71 m` at Day 30) | `0.90 m` / `3.04 m` / `1.08 m` |

> **Why ISS truth validation is ~3 days instead of 30 days:** Public NASA JSC ISS `OEM` ephemerides only publish short ~3-day maneuver-free ballistic arcs because the station performs frequent reboosts, attitude desaturations, and visiting-vehicle burns. Multi-week LEO checks are supplemented using live CelesTrak GP (`TLE`/`OMM`) data and observed space weather (`SW-Last5Years.txt`), while full 30-day maneuver-free numerical verification is completed against ESA `.SP3` GNSS `G01` truth.

### Live Tracker & Numerical Verification Checks

* **WGS84 Geodetic Round-Trip (6-iter):** `< 10^-8 deg` Lat/Lon, `< 0.1 mm` altitude
* **Vallado IAU-82 `GMST` at J2000:** `280.460618 deg`
* **24-hr `RK4 + J2` Energy Drift:** `4.84 x 10^-8` relative energy drift (`-4.96 deg/day` ISS nodal precession)
* **Browser Cubic Hermite Spline (`250 ms`):** `3.9 mm` LEO / `2.6 cm` MEO midpoint error
* **Closed 3D Ring Alignment:** `1.82 x 10^-9 m` after `1 hr` Earth rotation

---

## Core Capabilities

### 1. Propagation Engines (`7 Engines + Operator`)
* `Orekit Numerical (Full Force Models)` — adaptive `DormandPrince853` (plus `dormand_prince_54`, `classical_rk4`, `adams_bashforth`, `adams_moulton`) with up to `50x50` Holmes-Featherstone gravity, `IERS 2010` conventions, `IERS` solid Earth tides, `FES2004` ocean tides (`4x4`), `NRLMSISE-00` / `Harris-Priester` / exponential drag, direct SRP, native Orekit **`ECOM2`**, Knocke Earth Albedo/IR, third-body planets (`Sun`, `Moon`, optional `Jupiter`/`Venus`/`Mars`), and post-Newtonian General Relativity
* `Orekit DSST (Semi-Analytical Mean/Osculating)` — fast multi-month and 1-year decay studies
* `Orekit Eckstein-Hechler (Analytical J2-J6)` & `Orekit Brouwer-Lyddane (Analytical J2-J5 + M2 Drag)`
* `Orekit Keplerian (Analytical Two-Body)`
* `Orekit SGP4/SDP4 (Analytical TLE)` & `Vallado C++ SGP4 (Reference TLE Benchmark)`
* `Satellite Operator (Multi-Format Window)`

### 2. Orbital State Inputs, Frames & Automation
* **8 Input Modes:** `Manual Cartesian State`, `Manual TLE Paste`, universal upload (`.opm`/`.oem`/`.sp3`/`.tle`/`.csv`), `Keplerian Elements (6-DOF)`, non-singular `Equinoctial Elements (GEO/MEO)`, `Geodetic / Launch Injection (SECO)`, `CCSDS OMM (JSON/XML + Live NORAD)`, and `CCSDS OEM Ephemeris`
* **6 Catalog Presets:** `Custom Satellite Configuration`, `Sentinel-2A`, `ISS Zarya`, `GPS BIIR-2`, `Molniya-3`, `GSAT-Geo`
* **Live Fetch & Auto-Insert (`src/ui/auto_input_insert.py`):** Fetches live CelesTrak GP `TLE`/`OMM`, NASA JSC ISS `OEM`, and NOAA SWPC space weather (`F10.7`/`Ap`), classifies `LEO`/`MEO`/`GEO`, and auto-selects the matching engine and force models (strictly separating mean `TLE` elements for `SGP4/SDP4` from osculating states for `Orekit Numerical`)
* **Coordinate Frames:** `GCRF`, `EME2000`, `ITRF` (`ECEF`), `TEME`, `TOD`, `MOD`, topocentric `ENU` (`TopocentricFrame`), `VNC` maneuver frame, `R/T/N` error frame, and `D-Y-B` (`ECOM2`)

### 3. Mission Analysis, Orbit Determination & Real-Time Tracker
* **Console Viewports:** `INITIAL POINT -> AFTER-EPOCH CHECK (UTC)` comparator, 3D globe modes (`BLUE MARBLE`, `TACTICAL DARK`, `CAD WIREFRAME`, `FOLLOW SAT`), ground-station `AOS/LOS` passes & umbra eclipse windows (e.g., `CHENNAI-GS1` / `Chennai / Thaiyur`), impulsive `VNC` delta-V burns, and CSV ephemeris export
* **v2.0 Mission Analysis Suite:** `Hohmann & Plane-Change Planner`, `Multi-Satellite Conjunction (TCA)`, and `Sensor Swath & RF Link Budget`
* **Astrodynamics Suite:** `Batch-LS Orbit Determination` (Levenberg-Marquardt `BatchLSEstimator`) and `1-Year Orbital Decay & Lifetime (Orekit DSST + NRLMSISE-00)`
* **Zero-Flicker Real-Time 2D & 3D Tracker (`src/ui/live_tracker_panel.py`):** Embedded HTML5 2D Canvas + WebGL 1.0 ray-sphere globe running at `1x` real-time UTC (`Date.now()`), sampling `>= 1.15` full orbits plus a closed `128`-point 3D inertial ring across `Propagated Satellite (Auto)`, `ISS Live (25544)`, `Latest Fetch (TLE / OEM / OMM)`, and `Custom NORAD ID`

---

## Quick Start

```bash
source .venv/bin/activate
./launch_orbit_system.sh
```

Run lint checks and automated tests:

```bash
source .venv/bin/activate
python -m ruff check src/ui/live_tracker_panel.py tests/test_live_tracker.py
python -m pytest -q
```

---

## Key Project Structure

```text
SATELLITE_ORBIT_PREDICTION/
├── app.py                                               # Main Streamlit flight-dynamics console
├── launch_orbit_system.sh                               # Startup script
├── src/
│   ├── propagation/numerical_propagator.py              # Orekit numerical engine & force models
│   └── ui/
│       ├── auto_input_insert.py                         # Live fetch routing & regime classifier
│       └── live_tracker_panel.py                        # Zero-flicker 2D Canvas + 3D WebGL tracker
├── tests/test_live_tracker.py                           # Tracker, WGS84, GMST & Hermite unit tests
├── docs/
│   ├── Satellite_Orbit_Prediction_Technical_Manual.docx # Full technical reference manual
│   └── images/
│       ├── system_architecture_flowchart.png            # Master ISO-5807 system architecture diagram
│       └── orbit_prediction_flowchart.png               # ISO-5807 orbit propagation pipeline diagram
└── README.md
```

---

## Core Documentation Index

Inside [`docs/Satellite_Orbit_Prediction_Technical_Manual.docx`](docs/Satellite_Orbit_Prediction_Technical_Manual.docx) *(approximate US Letter pages)*:

| Topic | Section(s) | Approx. Pages |
| :--- | :--- | :--- |
| Frames of reference & input processing | `01 (1.1)`, `02`, `03 (3.2-3.4)`, `04 (4.1, 4.4-4.5)`, `05`, `06 (6.1, 6.3)`, `07 (7.1-7.2)`, `11` | pp. 2–16, 18, 21, 29–31 |
| Tracking parameters (`Slant Range`, `Azimuth`, `Elevation`) | `04 (4.5)`, `06 (6.1-6.2)`, `08 (8.1-8.2)`, `09 (Step 4)`, `11` | pp. 12, 15, 23–26, 29–31 |
| Orbit propagation equations & worked `SENTINEL-LEO` example | `03 (3.2)`, `04 (4.1-4.5)`, `06 (6.2-6.4)`, `07 (7.1-7.2)`, `09 (Steps 1-3)` | pp. 5–6, 9–12, 15–22, 25 |
| Verification plan & space-agency benchmarks | Cover, `01 (1.1)`, `10 (10.1-10.3)` | pp. 1–3, 27–28 |

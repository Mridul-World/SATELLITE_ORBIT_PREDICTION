---
title: Satellite Propagation Console
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8502
pinned: false
---

# Satellite Orbit Prediction & Mission Analysis Console

An end-to-end orbital mechanics, trajectory propagation, and mission analysis platform built with **Python**, **Orekit**, **Streamlit**, **Three.js (WebGL)**, and **Plotly**.

This console enables aerospace engineers, researchers, and students to ingest orbital states in multiple industry formats (including live CelesTrak TLEs and CCSDS files), propagate trajectories using high-fidelity numerical perturbation models or SGP4/SDP4, simulate impulsive $\Delta\text{V}$ burns, inspect exact $T_0 \rightarrow T$ state vectors and WGS84 ground coordinates, visualize spacecraft motion on an interactive 3D Earth and 2D world map, and compute ground-station visibility passes and eclipse power budgets.

---

## Table of Contents

1. [Key Features](#key-features)
2. [System Architecture & Data Flow](#system-architecture--data-flow)
3. [Astrodynamics & Mathematical Models](#astrodynamics--mathematical-models)
4. [Repository Structure](#repository-structure)
5. [Installation & Setup](#installation--setup)
6. [Running the Mission Console](#running-the-mission-console)
7. [Step-by-Step Mission Walkthrough](#step-by-step-mission-walkthrough)
8. [Automated Testing & Code Quality](#automated-testing--code-quality)

---

## Key Features

### 1. Multi-Format Orbit Ingestion & Live CelesTrak GP Integration
* **Manual State Entry:** Define orbits directly via Cartesian state vectors ($\mathbf{r}, \mathbf{v}$ in meters and m/s) or Keplerian orbital elements ($a, e, i, \Omega, \omega, \nu$) in `GCRF`, `ITRF`, `EME2000`, or `TEME`.
* **Live CelesTrak Catalog Fetcher:** Query real-time Two-Line Element sets directly from CelesTrak's General Perturbations API (`FORMAT=TLE`) by NORAD Catalog Number or preset spacecraft (**ISS**, **ISRO Cartosat-3**, **Cartosat-2F**, **NOAA-19**, **NOAA-20**, **Starlink**, **Hubble**), with local caching (`data/tle/live_celestrak.tle`) and offline fallback support.
* **Standard Aerospace File Readers:** Automatic format detection and parsing for **TLE / 3LE**, **CCSDS OEM v2.0**, **CCSDS OPM**, **IGS SP3**, **CSV**, and **JSON** ephemeris files.

### 2. High-Precision Orekit Propagation Engine
* **Numerical Force-Model Propagator:** Uses Orekit's 8th-order adaptive `DormandPrince853Integrator` in the inertial `GCRF` frame with configurable:
  * **Earth Gravity Harmonics:** Holmes-Featherstone spherical harmonics (capturing $J_2$ nodal regression, apsidal precession, and higher-order tesseral/sectoral perturbations).
  * **Atmospheric Drag:** `IsotropicDrag` coupled with atmospheric density modeling (e.g., Harris-Priester) over the WGS84 reference ellipsoid.
  * **Impulsive $\Delta\text{V}$ Maneuvers:** Schedule burns at elapsed mission times using Orekit's `ImpulseManeuver` and `DateDetector`, automatically updating spacecraft mass via the Tsiolkovsky rocket equation.
  * **Delayed Start Scheduling (`Start After (hr)`):** Shift the propagation start epoch forward by an arbitrary offset before integration begins.
  * **Boundary-Safe Ephemeris Sampling:** Clamps dense output queries inside `[min_date, max_date]` of Orekit's `BoundedPropagator` to prevent out-of-range date exceptions across maneuver boundaries.
* **Analytical TLE / SGP4 Propagator:** Propagates NORAD TLEs in `TEME` via Orekit's `TLEPropagator`, transforms states into `GCRF` or `ITRF`, and includes cross-validation benchmarks against `python-sgp4`.

### 3. Interactive Initial Point ($T_0$) $\rightarrow$ After-Epoch ($T$) State Inspector
* Query any exact UTC date and time (`YYYY-MM-DD`, `HH:MM:SS`), click quick-jump presets (`T0`, `+1h`, `+6h`, `+24h`, `End`), or scrub the timeline percentage slider.
* Performs $O(\log N)$ binary-search linear state interpolation (`interpolate_state_at`) to compare the **Initial Point ($T_0$)** side-by-side against the **After-Epoch ($T$)** target state:
  * **WGS84 Geodetic Latitude & Longitude** (e.g., `12.78° N, 80.22° E`)
  * **Ellipsoidal Altitude (km)** and $\Delta\text{Alt}$
  * **Orbital Speed (km/s)** and $\Delta v$
  * **Cartesian Position & Velocity Vectors (km, km/s)** and 3D straight-line displacement $\vert{}\Delta\mathbf{r}\vert{}$

### 4. Interactive 3D WebGL Earth & Spacecraft Visualizer
* Powered by **Three.js** (`src/dashboard/globe_viewer.py`) with inertial damped `OrbitControls`, altitude-adaptive rotation sensitivity (smooth, fine control when zoomed close to LEO), velocity-eased scroll/pinch zoom, and double-click camera reset.
* Renders continuous `CatmullRomCurve3` spline orbit trajectories, a 3D spacecraft model (gold bus + dual solar arrays + tracking beacon + glowing orbital trail), and synced **`T0` (green)** and **`After-Epoch` (cyan)** beacons with floating Lat/Lon labels.
* Integrates slow-motion playback presets (**`0.05x`**, **`0.1x`**, **`0.25x`**, **`0.5x`**, **`1x`**, **`10x`**, **`50x`**) directly inside the `SIM SPEED (X)` control bar.

### 5. 2D World Ground-Track Map & Ground-Station Visibility Predictor
* **Interactive 2D Plotly Geo Map:** Displays the sub-satellite ground track over a Natural Earth projection with automatic antimeridian ($\pm 180^\circ$) line splitting, `T0` start pin, `After-Epoch` marker, and ground-station location.
* **Ground-Station Presets & Custom Coordinates:** Built-in presets for **Chennai / Thaiyur**, **ISRO ISTRAC (Bengaluru & Port Blair)**, **ISRO SDSC (Sriharikota)**, **NASA DSN (Goldstone)**, **ESA Svalbard**, or any custom Latitude, Longitude, Altitude, and Minimum Elevation mask.
* **Orekit `ElevationDetector` Pass Schedule:** Computes exact **AOS (Acquisition of Signal)**, **Max Elevation Time**, **LOS (Loss of Signal)**, **Duration (min)**, **Max Elevation (deg)**, and **AOS/LOS Azimuths (deg)**—with a sub-second WGS84 ENU bisection fallback and **CSV export (`Download Passes (CSV)`)**.

### 6. Eclipse & Sunlight Power-Budget Analyzer
* Uses **Orekit `EclipseDetector`** (with conical Earth-Sun geometry fallback) to detect every **Umbra (Total Shadow)** and **Penumbra (Partial Shadow)** entry and exit timestamp.
* Computes **Sunlight Fraction (%)**, total sunlit duration, total umbra duration, and penumbra-only duration for solar-array and battery sizing.

### 7. Validation & Standard Mission Exports
* Automated checks for chronological ordering, duplicate epochs, non-finite vectors, and sub-surface altitudes.
* One-click export of propagated trajectories to **CSV** and **CCSDS OEM v2.0 (`.oem`)**.

---

## System Architecture & Data Flow

The application is organized into five decoupled layers so astrodynamics calculations, validation rules, and interactive UI components remain cleanly separated:

```text
+-----------------------------------------------------------------------------+
| LAYER 1: INPUT INGESTION & NORMALIZATION (src/input_handlers/)              |
|  • Manual Cartesian/Keplerian • Live CelesTrak GP API • TLE/OEM/OPM/SP3/CSV |
|  ──► Normalized `SatelliteInput` (UTC ISO-8601, SI meters & m/s, Frame)     |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| LAYER 2: ASTRODYNAMICS & PROPAGATION ENGINE (src/propagation/, src/orbit/)  |
|  • Orekit `NumericalPropagator` (DormandPrince853, Gravity, Drag, Burns)    |
|  • Orekit `TLEPropagator` (SGP4/SDP4) + `BoundedPropagator` safe sampler    |
|  ──► `EphemerisSeries` -> `EphemerisSegment` -> `EphemerisState[]`          |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| LAYER 3: VALIDATION & DATA EXPORTERS (src/validation/, src/utils/)          |
|  • Time monotonicity, duplicate epoch & physical radius/velocity checks     |
|  • Tabular CSV & CCSDS OEM v2.0 `.oem` file generation                      |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| LAYER 4: GEODESY & EVENT ANALYTICS (src/dashboard/mission_analytics.py)     |
|  • ECI -> ECEF (GMST) -> WGS84 Ellipsoidal (Lat, Lon, Alt)                  |
|  • Orekit `ElevationDetector` (AOS/LOS/Max-El) + `EclipseDetector` (Shadow) |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| LAYER 5: INTERACTIVE MISSION CONSOLE (app.py, src/dashboard/globe_viewer.py)|
|  • Top Header: T0 -> After-Epoch comparison, Lat/Lon, timeline scrubber     |
|  • 3D WebGL Globe: Three.js inertial controls, spacecraft, speed presets    |
|  • 2D Analytics: Plotly Geo ground track, pass table + CSV, eclipse budget  |
+-----------------------------------------------------------------------------+
```

---

## Astrodynamics & Mathematical Models

### 1. Reference Coordinate Frames
* **`GCRF` (Geocentric Celestial Reference Frame):** Quasi-inertial frame centered at Earth's center of mass used for numerical integration.
* **`TEME` (True Equator Mean Equinox):** Inertial frame native to SGP4/SDP4 Two-Line Element propagation.
* **`ITRF` (International Terrestrial Reference Frame):** Earth-fixed rotating frame used for ground tracks, geodetic coordinates, and ground-station visibility.

### 2. Inertial-to-Geodetic Conversion ($\text{ECI} \rightarrow \text{ECEF} \rightarrow \text{WGS84}$)
To map inertial states $\mathbf{r}_{\text{ECI}} = [x_i, y_i, z_i]^T$ onto Earth's rotating surface, the console rotates coordinates by Greenwich Mean Sidereal Time ($\theta_{\text{GMST}}$):

$$\begin{bmatrix} x_e \\ y_e \\ z_e \end{bmatrix} = \begin{bmatrix} \cos\theta_{\text{GMST}} & \sin\theta_{\text{GMST}} & 0 \\ -\sin\theta_{\text{GMST}} & \cos\theta_{\text{GMST}} & 0 \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x_i \\ y_i \\ z_i \end{bmatrix}$$

Geodetic longitude $\lambda$, ellipsoidal latitude $\phi$, and altitude $h$ are then solved on the **WGS84 ellipsoid** ($a = 6,378,137.0\text{ m}$, flattening $f = 1 / 298.257223563$, eccentricity squared $e^2 = f(2 - f)$):

$$\lambda = \operatorname{atan2}(y_e, x_e), \qquad N(\phi) = \frac{a}{\sqrt{1 - e^2 \sin^2\phi}}, \qquad h = \frac{\sqrt{x_e^2 + y_e^2}}{\cos\phi} - N(\phi)$$

### 3. Impulsive Maneuver Mass Depletion
When an impulsive velocity change $\Delta\mathbf{v}$ is executed with specific impulse $I_{\text{sp}}$, spacecraft mass updates via the Tsiolkovsky equation ($g_0 = 9.80665\text{ m/s}^2$):

$$m_{\text{after}} = m_{\text{before}} \exp\!\left(-\frac{\Vert{}\Delta\mathbf{v}\Vert{}}{I_{\text{sp}}\, g_0}\right)$$

### 4. Orekit Event Detection Switching Functions
* **Ground-Station Visibility (`ElevationDetector`):** Finds exact roots of $g(s) = \text{el}(s) - \text{el}_{\min}$, where $\dot{g} > 0$ marks **AOS** and $\dot{g} < 0$ marks **LOS**.
* **Shadow Entry/Exit (`EclipseDetector`):** Evaluates conical Earth-Sun occultation where $g(s) < 0$ inside shadow ($\dot{g} < 0$ marks **Shadow Entry** and $\dot{g} > 0$ marks **Shadow Exit**) for both **Umbra** and **Penumbra** cones.

---

## Repository Structure

```text
SATELLITE_ORBIT_PREDICTION/
├── app.py                                 # Main Streamlit Mission Console & layout
├── run_app.sh                             # Launch script starting Streamlit on port 8502
├── pyproject.toml                         # Ruff linter/formatter & Pytest configuration
├── requirements.txt                       # Python package dependencies
├── README.md                              # Complete project & architecture documentation
├── .streamlit/
│   └── config.toml                        # Dark aerospace mission-console UI theme
├── data/
│   ├── tle/
│   │   ├── iss.tle                        # Sample ISS Two-Line Element file
│   │   └── live_celestrak.tle             # Cached TLE downloaded from CelesTrak GP API
│   └── orekit-data/                       # Orekit physical constants, EOP & ephemeris data
├── src/
│   ├── dashboard/
│   │   ├── globe_viewer.py                # Three.js 3D Earth, OrbitControls, spacecraft & HUD
│   │   └── mission_analytics.py           # WGS84 geodesy, CelesTrak fetch, 2D Geo, passes & eclipses
│   ├── input_handlers/
│   │   ├── detector.py                    # Automatic input format detection
│   │   ├── manual_input.py                # Cartesian & Keplerian manual input builder
│   │   ├── models.py                      # Canonical `SatelliteInput` & `Vector3D` dataclasses
│   │   ├── normalizer.py                  # Unit & UTC timestamp normalization
│   │   ├── oem_reader.py                  # CCSDS OEM v2.0 parser
│   │   ├── opm_reader.py                  # CCSDS OPM parser
│   │   ├── readers.py                     # CSV, JSON & TLE file readers
│   │   ├── sp3_reader.py                  # IGS SP3 precise orbit parser
│   │   └── universal_loader.py            # Unified file & text ingestion entrypoint
│   ├── orbit/
│   │   ├── elements.py                    # Cartesian <-> Keplerian orbital element conversions
│   │   └── events.py                      # Orbital apsis & node event utilities
│   ├── propagation/
│   │   ├── config.py                      # Force-model & maneuver configuration (`OrekitPropagatorConfig`)
│   │   ├── flight_dynamics.py             # Gravity, drag, attitude & maneuver builders
│   │   ├── numerical_propagator.py        # Orekit `NumericalPropagator` & bounded sampler
│   │   ├── orekit_runtime.py              # JVM & Orekit data initialization bridge
│   │   └── tle_propagator.py              # Orekit SGP4/SDP4 `TLEPropagator`
│   ├── utils/
│   │   └── exporters.py                   # Tabular CSV & CCSDS OEM v2.0 exporters
│   └── validation/
│       ├── ephemeris_validator.py         # End-to-end ephemeris validation pipeline
│       ├── models.py                      # Validation report & warning models
│       ├── physical_validator.py          # Altitude, radius & velocity physical sanity checks
│       └── time_validator.py              # Monotonicity & duplicate timestamp checks
└── tests/
    ├── test_input_handlers.py             # Format detection & reader tests
    ├── test_mission_upgrades.py           # Bounded sampler, geodesy, CelesTrak, pass & eclipse tests
    ├── test_oem_reader.py                 # CCSDS OEM parsing & unit tests
    ├── test_orekit_installation.py        # JVM & Orekit environment verification
    ├── test_orekit_numerical_propagator.py# Numerical propagation & validation tests
    ├── test_orekit_tle_propagator.py      # TLE/SGP4 propagation tests
    ├── test_sgp4_comparison.py            # Orekit vs. python-sgp4 agreement benchmarks
    ├── test_sp3_reader.py                 # SP3 reader & velocity warning tests
    └── test_validation.py                 # Time & physical validator tests
```

---

<!-- VALIDATION_BENCHMARKS_START -->
## Empirical Validation Benchmarks (Official Non-TLE Agency Truth)

The `Orekit Numerical` propagator (`DormandPrince853`, `IERS_2010`, `GCRF`) has been benchmarked end-to-end against open-access agency reference ephemerides across both atmospheric-drag LEO and long-horizon 30-day MEO regimes.

### 1. NASA ISS LEO Benchmark (29.73-Hour Arc with `NRLMSISE-00` Drag)

- **Reference Truth:** NASA Johnson Space Center public ISS OEM (`EME2000`/`GCRF`, `447` four-minute truth epochs, `2026-12-16T15:00:00Z` to `2026-12-17T20:44:00Z`, official header parameters `Mass = 477,610.0 kg`, `Drag Area = 1,209.70 m²`, `Cd = 1.65`).
- **Force Model Configuration:** `50×50` Holmes-Featherstone geopotential, IERS 2010 Solid Earth Tides, FES2004 Ocean Tides, Sun/Moon third-body gravity, Post-Newtonian General Relativity, Direct SRP, and `NRLMSISE-00` atmospheric drag.

| Configuration | 3D RMS Error | Radial (`R`) RMS | Along-Track (`T`) RMS | Cross-Track (`N`) RMS | vs. Uncalibrated |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Default Flux (`F10.7 = 150`, `Ap = 15`) | `1,301.25 m` | `30.41 m` | `1,300.78 m` | `17.27 m` | Baseline |
| **Calibrated Flux (`F10.7 = 118`, `Ap = 8`)** | **`24.66 m`** | **`8.53 m`** | **`22.59 m`** | **`4.98 m`** | **`52.8×` smaller (`-98.1%`)** |

### 2. ESA GPS `G01` MEO 30-Day Benchmark (`10.04 Million km` Traveled)

- **Reference Truth:** European Space Agency (ESA/ESOC) Final & Rapid GNSS precise orbits (`ESA0OPSFIN` / `ESA0OPSRAP` `.SP3`, 5-minute cadence, `7` checkpoints spaced every 5 days from `2026-11-16T11:59:42Z` to `2026-12-16T11:59:42Z`, `60.17` revolutions, `10,041,103 km` flight path).
- **Reproduction:** Run `PYTHONPATH=. python3 scripts/finalize_ecom2_g01.py` (artifacts stored in `data/sp3_30day/`).

| SRP Model (`20×20` Gravity, Solid Tides, Sun/Moon, GR) | 30-Day 3D RMS | Day 5 3D | Day 15 3D | Day 30 Final 3D | Radial / Along / Cross RMS |
| :--- | ---: | ---: | ---: | ---: | :--- |
| UI Scalar Cannonball (`Cr = 1.60`, `1,555 kg`, `19.3 m²`) | `1,605.34 m` | `5.27 m` | `665.14 m` | `3,299.17 m` | `48.23 / 1,604.61 / 4.24 m` |
| Un-Clamped Scalar Cannonball (`Cr* = 2.942`, `2,161 kg`) | `548.71 m` | — | — | — | Scalar `Cr` ceiling |
| **Native Orekit `ECOM2` (`D0 = -83.752`, `Y0 = -0.547`, `B0 = +1.885 nm/s²`)** | **`3.35 m`** | **`3.20 m`** | **`1.00 m`** | **`4.71 m`** | **`0.90 / 3.04 / 1.08 m`** |

| Day | Checkpoint Epoch (UTC) | `ECOM2` 3D Error | Radial (`R`) | Along-Track (`T`) | Cross-Track (`N`) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| **0** | `2026-11-16T11:59:42Z` | `0.00 m` | `+0.00 m` | `+0.00 m` | `+0.00 m` |
| **5** | `2026-11-21T11:59:42Z` | `3.20 m` | `-0.49 m` | `+3.11 m` | `+0.58 m` |
| **10** | `2026-11-26T11:59:42Z` | `3.96 m` | `-0.40 m` | `+3.91 m` | `+0.53 m` |
| **15** | `2026-12-01T11:59:42Z` | `1.00 m` | `-0.02 m` | `-0.96 m` | `+0.27 m` |
| **20** | `2026-12-06T11:59:42Z` | `4.38 m` | `+0.51 m` | `-4.34 m` | `-0.31 m` |
| **25** | `2026-12-11T11:59:42Z` | `3.19 m` | `+1.24 m` | `-2.71 m` | `-1.15 m` |
| **30** | `2026-12-16T11:59:42Z` | **`4.71 m`** | `+1.85 m` | `+3.57 m` | `-2.47 m` |
<!-- VALIDATION_BENCHMARKS_END -->

## Installation & Setup

### Prerequisites
* **Python 3.10+**
* **Java JDK (8 / 11 / 17)** configured for `orekit` / `orekit_jpype`
* **Orekit Physical Data (`orekit-data`):** Ensure `data/orekit-data/` contains the standard Orekit physical constants, leap seconds (`tai-utc.dat`), and Earth Orientation Parameters (EOP).

### Step-by-Step Installation

```bash
# 1. Clone the repository
git clone [https://github.com/mridulgupta-1/SATELLITE_ORBIT_PREDICTION.git](https://github.com/mridulgupta-1/SATELLITE_ORBIT_PREDICTION.git)
cd SATELLITE_ORBIT_PREDICTION

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt
```

---

## Running the Mission Console

Start the Streamlit server using the included launcher script:

```bash
source .venv/bin/activate
./run_app.sh
```

Open **`http://localhost:8502`** in your browser.

---

## Step-by-Step Mission Walkthrough

1. **Select or Fetch an Orbit (Left Sidebar):**
   * Expand **Live CelesTrak TLE Fetch** to pull up-to-date TLEs for ISS, ISRO Cartosat-3, NOAA, Starlink, or any NORAD ID, **or** enter a manual state vector / upload an OEM, OPM, SP3, CSV, or TLE file.
2. **Configure Force Models & Schedule:**
   * Set **Duration (days)**, **Start After (hr)**, **Output Step (s)**, gravity degree/order, atmospheric drag, and optional **Impulsive $\Delta\text{V}$ Maneuver** parameters.
   * Click **Simulate & Launch Trajectory**.
3. **Inspect Any Epoch ($T_0 \rightarrow T$ Top Bar):**
   * Enter a target UTC date and time, click `+1h` / `+6h` / `+24h` / `End`, or drag the timeline slider to inspect `T0` vs. target **Lat/Lon**, **Altitude**, **Speed**, and **3D Displacement ($|\Delta\mathbf{r}|$)**.
4. **Explore the 3D Earth Globe:**
   * Drag to rotate smoothly around Earth, scroll/pinch to zoom into the 3D spacecraft model, double-click to reset the camera, and switch playback speed (`0.05x` to `50x`) inside the **`SIM SPEED (X)`** bar.
5. **Predict Ground-Station Passes & Eclipse Windows:**
   * Scroll below the 3D globe to view the **2D World Ground-Track Map**.
   * Choose a ground station preset (e.g., **Chennai / Thaiyur** or **ISRO ISTRAC**) or enter custom coordinates to generate the **AOS / Max El / LOS** visibility table and click **Download Passes (CSV)**.
   * Review the **Eclipse & Sunlight Power-Budget Analysis** metrics and Umbra/Penumbra window table directly below.
6. **Export Ephemeris:**
   * Download the full propagated trajectory as **CSV** or **CCSDS OEM v2.0 (`.oem`)**.

---

## Automated Testing & Code Quality

Run static linting, formatting checks, and the full 55-test `pytest` suite:

```bash
source .venv/bin/activate
python -m ruff format --check .
python -m ruff check .
python -m pytest -v
```

---

## Docker Deployment & CI

Launch the entire console (OpenJDK 17 + Python 3.10 + `orekit-data.zip` + Streamlit) with one command:

```bash
docker compose up --build
```

Every push and pull request to `main` automatically runs `.github/workflows/ci.yml` (`ruff` lint + `pytest` suite).

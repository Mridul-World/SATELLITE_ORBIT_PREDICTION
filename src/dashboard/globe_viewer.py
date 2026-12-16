"""Executive WebGL 3D Mission Console Globe & Telemetry HUD — Mridul Gupta."""

from __future__ import annotations

import json
from typing import Any


def build_mission_globe_html(
    scenes: list[dict[str, Any]],
    default_speed: float = 2.0,
    height_px: int = 690,
) -> str:
    """Render an interactive WebGL 3D Earth & live orbit telemetry viewport."""
    payload_json = json.dumps(scenes)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: #020611;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #e2e8f0;
    user-select: none;
  }}
  #canvas-container {{
    position: relative;
    width: 100%;
    height: 100%;
    background: radial-gradient(circle at 50% 48%, #0a162e 0%, #02050c 76%);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: inset 0 0 60px rgba(2, 6, 23, 0.85);
  }}
  .hud-topbar {{
    position: absolute;
    top: 14px;
    left: 16px;
    right: 16px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    pointer-events: none;
    z-index: 10;
  }}
  .hud-badge {{
    pointer-events: auto;
    background: rgba(6, 12, 26, 0.84);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 8px;
    padding: 9px 14px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55);
  }}
  .hud-title {{
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 1.6px;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 3px;
  }}
  .hud-epoch {{
    font-family: 'JetBrains Mono', 'Fira Code', monospace;
    font-size: 12.5px;
    font-weight: 600;
    color: #f8fafc;
  }}
  .hud-modes {{
    pointer-events: auto;
    display: flex;
    gap: 6px;
    align-items: center;
  }}
  .author-pill {{
    background: linear-gradient(90deg, rgba(6,182,212,0.16), rgba(14,116,144,0.16));
    border: 1px solid rgba(56, 189, 248, 0.4);
    color: #e0f2fe;
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.8px;
  }}
  .hud-btn {{
    background: rgba(11, 19, 36, 0.88);
    color: #94a3b8;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.5px;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .hud-btn:hover, .hud-btn.active {{
    background: rgba(6, 182, 212, 0.22);
    color: #38bdf8;
    border-color: #06b6d4;
  }}
  .telemetry-card {{
    position: absolute;
    top: 84px;
    right: 16px;
    width: 256px;
    background: rgba(6, 12, 26, 0.84);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(30, 41, 59, 0.95);
    border-radius: 10px;
    padding: 12px 14px;
    z-index: 10;
    pointer-events: auto;
  }}
  .telem-row {{
    display: flex;
    justify-content: space-between;
    padding: 4.5px 0;
    border-bottom: 1px solid rgba(30, 41, 59, 0.55);
    font-size: 11.5px;
  }}
  .telem-row:last-child {{ border-bottom: none; }}
  .telem-label {{ color: #94a3b8; }}
  .telem-val {{
    font-family: 'JetBrains Mono', monospace;
    color: #f1f5f9;
    font-weight: 600;
  }}
  .sat-legend {{
    position: absolute;
    top: 84px;
    left: 16px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    z-index: 10;
  }}
  .sat-pill {{
    background: rgba(6, 12, 26, 0.84);
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 11px;
    display: flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
  }}
  .sat-pill.selected {{
    border-color: #38bdf8;
    background: rgba(14, 116, 144, 0.24);
  }}
  .sat-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }}
  .speed-bar {{
    position: absolute;
    bottom: 14px;
    left: 16px;
    right: 16px;
    background: rgba(6, 12, 26, 0.88);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 10px;
    padding: 9px 14px;
    display: flex;
    align-items: center;
    gap: 12px;
    z-index: 10;
  }}
  .ctrl-tag {{
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.1px;
    color: #38bdf8;
    text-transform: uppercase;
    white-space: nowrap;
  }}
  #scrubber {{
    flex: 1.4;
    accent-color: #06b6d4;
    cursor: pointer;
  }}
  #speed-slider {{
    width: 115px;
    accent-color: #38bdf8;
    cursor: pointer;
  }}
  #speed-input {{
    width: 66px;
    background: #0b1324;
    color: #38bdf8;
    border: 1px solid #1e293b;
    border-radius: 5px;
    padding: 4px 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 700;
    text-align: center;
  }}
  .step-counter {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #94a3b8;
    min-width: 78px;
    text-align: right;
  }}

  html, body, #globe-container, canvas {{
    touch-action: none !important;
    -webkit-user-select: none;
    user-select: none;
    overscroll-behavior: none;
  }}
  canvas {{ cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
</style>
</head>
<body>
<div id="canvas-container">
  <div class="hud-topbar">
    <div class="hud-badge">
      <div class="hud-title">UTC MISSION TELEMETRY // OREKIT JVM</div>
      <div class="hud-epoch" id="hud-epoch">STANDBY — LAUNCH TRAJECTORY FROM CONSOLE</div>
    </div>
    <div class="hud-modes">
      <span class="author-pill">MRIDUL GUPTA · ASTRODYNAMICS</span>
      <button class="hud-btn active" id="btn-realistic">BLUE MARBLE</button>
      <button class="hud-btn" id="btn-tactical">TACTICAL DARK</button>
      <button class="hud-btn" id="btn-wire">CAD WIREFRAME</button>
      <button class="hud-btn" id="btn-cam">FOLLOW SAT</button>
    </div>
  </div>

  <div class="sat-legend" id="sat-legend"></div>

  <div class="telemetry-card">
    <div class="hud-title" id="telem-sat-name">ORBITAL STATE TELEMETRY</div>
    <div class="telem-row">
      <span class="telem-label">Reference Frame</span>
      <span class="telem-val" id="t-frame">GCRF</span>
    </div>
    <div class="telem-row">
      <span class="telem-label">Geodetic Altitude</span>
      <span class="telem-val" id="t-alt">-- km</span>
    </div>
    <div class="telem-row">
      <span class="telem-label">Orbital Speed</span>
      <span class="telem-val" id="t-vel">-- km/s</span>
    </div>
    <div class="telem-row">
      <span class="telem-label">Semi-Major Axis</span>
      <span class="telem-val" id="t-sma">-- km</span>
    </div>
    <div class="telem-row">
      <span class="telem-label">Inclination</span>
      <span class="telem-val" id="t-inc">-- °</span>
    </div>
    <div class="telem-row">
      <span class="telem-label">Eccentricity</span>
      <span class="telem-val" id="t-ecc">--</span>
    </div>
    <div class="telem-row">
      <span class="telem-label">State Vector</span>
      <span class="telem-val" id="t-pos" style="font-size:10px;">--</span>
    </div>
  </div>

  <div class="speed-bar">
    <span class="ctrl-tag">EPOCH SCRUB</span>
    <input type="range" id="scrubber" min="0" max="100" value="0" step="1" />
    <span class="ctrl-tag">SIM SPEED (x)</span>
    <input
      type="range"
      id="speed-slider"
      min="0"
      max="120"
      step="0.5"
      value="{default_speed}"
    />
    <input
      type="number"
      id="speed-input"
      min="0"
      max="500"
      step="0.5"
      value="{default_speed}"
      title="Enter any custom simulation speed multiplier (0 to 500x)"
    />
    <button class="hud-btn" data-spd="1">1x</button>
    <button class="hud-btn" data-spd="10">10x</button>
    <button class="hud-btn" data-spd="50">50x</button>
    <span class="step-counter" id="step-counter">0 / 0</span>
  </div>
</div>

<script type="importmap">
{{
  "imports": {{
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
  }}
}}
</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

const SCENES = {payload_json};
const container = document.getElementById('canvas-container');
const width = container.clientWidth;
const height = container.clientHeight;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, width / height, 100, 1200000);
camera.position.set(10500, 6200, 12200);

const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
renderer.setSize(width, height);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
// [NASA_ULTRA_SMOOTH_START]
controls.enableDamping = true;
controls.dampingFactor = 0.04;
controls.rotateSpeed = 0.28;
controls.zoomSpeed = 0.35;
controls.panSpeed = 0.42;
controls.screenSpacePanning = true;
controls.minDistance = 7100;
controls.maxDistance = 260000;
controls.autoRotate = false;
if (THREE.TOUCH) {{
  controls.touches = {{ ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_ROTATE }};
}}

// Velocity-eased scroll zoom (scroll up -> Earth smoothly increases in size)
let __smoothZoomVel = 0.0;
const __zoomDir = new THREE.Vector3();
let __lastZoomTs = performance.now();

renderer.domElement.style.touchAction = 'none';
renderer.domElement.addEventListener(
  'wheel',
  (ev) => {{
    ev.preventDefault();
    ev.stopImmediatePropagation();
    let dy = ev.deltaY;
    if (ev.deltaMode === 1) dy *= 28;
    else if (ev.deltaMode === 2) dy *= 240;
    const clamped = Math.max(-80, Math.min(80, dy));
    __smoothZoomVel = Math.max(-1.8, Math.min(1.8, __smoothZoomVel + clamped * 0.0038));
  }},
  {{ passive: false, capture: true }}
);

renderer.domElement.addEventListener('dblclick', () => {{
  __smoothZoomVel = 0.0;
  controls.target.set(0, 0, 0);
  camera.position.set(10500, 6200, 12200);
  controls.update();
}});

function __nasaSmoothCameraTick(now) {{
  requestAnimationFrame(__nasaSmoothCameraTick);
  const dt = Math.min(0.05, Math.max(0.001, (now - __lastZoomTs) / 1000));
  __lastZoomTs = now;

  const dist = camera.position.distanceTo(controls.target);
  // Distance-adaptive rotation: gentle up close, smooth & controlled far away
  const altRatio = Math.min(1.0, Math.max(0.0, (dist - 7100) / 22000));
  controls.rotateSpeed = 0.12 + 0.24 * altRatio;

  if (Math.abs(__smoothZoomVel) > 0.0004) {{
    __zoomDir.subVectors(camera.position, controls.target);
    const curDist = __zoomDir.length();
    if (curDist > 1.0) {{
      const nextDist = Math.max(
        controls.minDistance,
        Math.min(controls.maxDistance, curDist * Math.exp(__smoothZoomVel * dt * 3.5))
      );
      __zoomDir.multiplyScalar(nextDist / curDist);
      camera.position.copy(controls.target).add(__zoomDir);
    }}
    __smoothZoomVel *= Math.exp(-7.0 * dt);
  }} else {{
    __smoothZoomVel = 0.0;
  }}
}}
requestAnimationFrame(__nasaSmoothCameraTick);
// [NASA_ULTRA_SMOOTH_END]


scene.add(new THREE.AmbientLight(0x94a3b8, 0.88));
const sunLight = new THREE.DirectionalLight(0xffffff, 2.35);
sunLight.position.set(45000, 22000, 35000);
scene.add(sunLight);

const starCount = 3400;
const starPos = new Float32Array(starCount * 3);
for (let i = 0; i < starCount; i++) {{
  const r = 180000 + Math.random() * 240000;
  const theta = Math.random() * Math.PI * 2;
  const phi = Math.acos(2 * Math.random() - 1);
  starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
  starPos[i * 3 + 1] = r * Math.cos(phi);
  starPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
}}
const starGeo = new THREE.BufferGeometry();
starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
scene.add(new THREE.Points(
  starGeo,
  new THREE.PointsMaterial({{ color: 0xe2e8f0, size: 250, transparent: true, opacity: 0.85 }})
));

function orbitToThree(xKm, yKm, zKm) {{
  return new THREE.Vector3(xKm, zKm, -yKm);
}}

const R_EARTH = 6378.137;
const earthGroup = new THREE.Group();
scene.add(earthGroup);

const sphereGeo = new THREE.SphereGeometry(R_EARTH, 64, 64);
const texLoader = new THREE.TextureLoader();
texLoader.setCrossOrigin('anonymous');

const blueMarbleMat = new THREE.MeshPhongMaterial({{
  color: 0xffffff,
  specular: new THREE.Color(0x1e3a5f),
  shininess: 18
}});
texLoader.load(
  'https://unpkg.com/three-globe@2.31.0/example/img/earth-blue-marble.jpg',
  (tex) => {{ blueMarbleMat.map = tex; blueMarbleMat.needsUpdate = true; }}
);
texLoader.load(
  'https://unpkg.com/three-globe@2.31.0/example/img/earth-topology.png',
  (bump) => {{
    blueMarbleMat.bumpMap = bump;
    blueMarbleMat.bumpScale = 32;
    blueMarbleMat.needsUpdate = true;
  }}
);

const tacticalMat = new THREE.MeshPhongMaterial({{
  color: 0x0f172a,
  emissive: 0x082f49,
  emissiveIntensity: 0.35,
  specular: 0x38bdf8,
  shininess: 25
}});
texLoader.load(
  'https://unpkg.com/three-globe@2.31.0/example/img/earth-night.jpg',
  (tex) => {{
    tacticalMat.map = tex;
    tacticalMat.color.setHex(0xffffff);
    tacticalMat.needsUpdate = true;
  }}
);

const cadCoreMat = new THREE.MeshBasicMaterial({{
  color: 0x071022,
  transparent: true,
  opacity: 0.95
}});

const earthMesh = new THREE.Mesh(sphereGeo, blueMarbleMat);
earthGroup.add(earthMesh);

const atmoGeo = new THREE.SphereGeometry(R_EARTH * 1.028, 64, 64);
const atmoMat = new THREE.ShaderMaterial({{
  transparent: true,
  side: THREE.BackSide,
  blending: THREE.AdditiveBlending,
  uniforms: {{ glowColor: {{ value: new THREE.Color(0x38bdf8) }} }},
  vertexShader: `
    varying vec3 vNormal;
    varying vec3 vPositionNormal;
    void main() {{
      vNormal = normalize(normalMatrix * normal);
      vPositionNormal = normalize((modelViewMatrix * vec4(position, 1.0)).xyz);
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }}
  `,
  fragmentShader: `
    uniform vec3 glowColor;
    varying vec3 vNormal;
    varying vec3 vPositionNormal;
    void main() {{
      float intensity = pow(0.68 - dot(vNormal, vPositionNormal), 3.2);
      gl_FragColor = vec4(glowColor, 1.0) * intensity * 0.85;
    }}
  `
}});
const atmoMesh = new THREE.Mesh(atmoGeo, atmoMat);
earthGroup.add(atmoMesh);

const gridGroup = new THREE.Group();
const gridMat = new THREE.LineBasicMaterial({{
  color: 0x38bdf8,
  transparent: true,
  opacity: 0.28
}});
for (let lat = -60; lat <= 60; lat += 30) {{
  const pts = [];
  const latRad = (lat * Math.PI) / 180;
  const r = (R_EARTH + 12) * Math.cos(latRad);
  const y = (R_EARTH + 12) * Math.sin(latRad);
  for (let lon = 0; lon <= 360; lon += 4) {{
    const lonRad = (lon * Math.PI) / 180;
    pts.push(new THREE.Vector3(r * Math.cos(lonRad), y, -r * Math.sin(lonRad)));
  }}
  const mat = lat === 0
    ? new THREE.LineBasicMaterial({{
        color: 0x06b6d4, transparent: true, opacity: 0.68
      }})
    : gridMat;
  gridGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat));
}}
for (let lon = 0; lon < 180; lon += 30) {{
  const pts = [];
  const lonRad = (lon * Math.PI) / 180;
  for (let ang = 0; ang <= 360; ang += 4) {{
    const aRad = (ang * Math.PI) / 180;
    const x = (R_EARTH + 12) * Math.cos(aRad) * Math.cos(lonRad);
    const y = (R_EARTH + 12) * Math.sin(aRad);
    const z = -(R_EARTH + 12) * Math.cos(aRad) * Math.sin(lonRad);
    pts.push(new THREE.Vector3(x, y, z));
  }}
  gridGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), gridMat));
}}
gridGroup.visible = false;
earthGroup.add(gridGroup);

const satObjects = [];
const legendEl = document.getElementById('sat-legend');
let selectedSatIdx = Math.max(0, SCENES.length - 1);

SCENES.forEach((sat, idx) => {{
  const color = new THREE.Color(sat.color || '#06b6d4');
  const pts = sat.states.map(s => orbitToThree(s.x_km, s.y_km, s.z_km));

  scene.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({{ color: color, transparent: true, opacity: 0.86 }})
  ));

  const markerGroup = new THREE.Group();
  markerGroup.add(new THREE.Mesh(
    new THREE.SphereGeometry(130, 20, 20),
    new THREE.MeshBasicMaterial({{ color: 0xffffff }})
  ));
  markerGroup.add(new THREE.Mesh(
    new THREE.SphereGeometry(265, 20, 20),
    new THREE.MeshBasicMaterial({{ color: color, transparent: true, opacity: 0.42 }})
  ));
  scene.add(markerGroup);

  const nadirLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({{ color: color, transparent: true, opacity: 0.5 }})
  );
  scene.add(nadirLine);

  satObjects.push({{ data: sat, pts, markerGroup, nadirLine }});

  const pill = document.createElement('div');
  pill.className = 'sat-pill' + (idx === selectedSatIdx ? ' selected' : '');
  pill.innerHTML = `<span class="sat-dot" style="background:${{sat.color}}"></span>`
    + `<span>${{sat.name}} · ${{sat.engine_short}}</span>`;
  pill.onclick = () => {{
    selectedSatIdx = idx;
    document.querySelectorAll('.sat-pill').forEach((el, i) => {{
      el.classList.toggle('selected', i === idx);
    }});
    syncScrubberRange();
    updateTelemetryUI();
  }};
  legendEl.appendChild(pill);
}});

const scrubber = document.getElementById('scrubber');
const speedSlider = document.getElementById('speed-slider');
const speedInput = document.getElementById('speed-input');
let currentStep = 0;
let simSpeed = Math.max(0, Number(speedInput.value) || {default_speed});
let followSat = false;

function setSimSpeed(val) {{
  const clean = Math.max(0, Math.min(500, Number(val) || 0));
  simSpeed = clean;
  speedInput.value = clean;
  speedSlider.value = Math.min(120, clean);
}}

speedSlider.addEventListener('input', (e) => setSimSpeed(e.target.value));
speedInput.addEventListener('input', (e) => setSimSpeed(e.target.value));
document.querySelectorAll('[data-spd]').forEach((btn) => {{
  btn.onclick = () => setSimSpeed(btn.getAttribute('data-spd'));
}});

function syncScrubberRange() {{
  if (!satObjects.length) return;
  const states = satObjects[selectedSatIdx].data.states;
  scrubber.max = Math.max(0, states.length - 1);
  if (currentStep > states.length - 1) currentStep = 0;
}}
syncScrubberRange();

function updateTelemetryUI() {{
  if (!satObjects.length) return;
  satObjects.forEach((obj) => {{
    const sIdx = Math.min(Math.floor(currentStep), obj.pts.length - 1);
    const pos = obj.pts[sIdx];
    obj.markerGroup.position.copy(pos);

    const surf = pos.clone().normalize().multiplyScalar(R_EARTH);
    const posAttr = obj.nadirLine.geometry.attributes.position;
    posAttr.setXYZ(0, surf.x, surf.y, surf.z);
    posAttr.setXYZ(1, pos.x, pos.y, pos.z);
    posAttr.needsUpdate = true;
  }});

  const active = satObjects[selectedSatIdx];
  const idx = Math.min(Math.floor(currentStep), active.data.states.length - 1);
  const st = active.data.states[idx];

  document.getElementById('hud-epoch').textContent = st.epoch;
  document.getElementById('telem-sat-name').textContent = active.data.name;
  document.getElementById('t-frame').textContent = active.data.frame;
  document.getElementById('t-alt').textContent = st.alt_km.toFixed(2) + ' km';
  document.getElementById('t-vel').textContent = st.speed_km_s.toFixed(3) + ' km/s';
  document.getElementById('t-sma').textContent = st.sma_km.toFixed(2) + ' km';
  document.getElementById('t-inc').textContent = st.inc_deg.toFixed(3) + '°';
  document.getElementById('t-ecc').textContent = st.ecc.toFixed(6);
  document.getElementById('t-pos').textContent =
    `${{st.x_km.toFixed(0)}}, ${{st.y_km.toFixed(0)}}, ${{st.z_km.toFixed(0)}} km`;

  scrubber.value = idx;
  document.getElementById('step-counter').textContent =
    `${{idx + 1}} / ${{active.data.states.length}}`;

  if (followSat) {{
    controls.target.copy(active.pts[idx]);
  }}
}}

scrubber.addEventListener('input', (e) => {{
  currentStep = Number(e.target.value);
  updateTelemetryUI();
}});

const btnCam = document.getElementById('btn-cam');
btnCam.onclick = () => {{
  followSat = !followSat;
  btnCam.classList.toggle('active', followSat);
  if (!followSat) controls.target.set(0, 0, 0);
}};

function setGlobeMode(mode) {{
  document.getElementById('btn-realistic').classList.toggle('active', mode === 'real');
  document.getElementById('btn-tactical').classList.toggle('active', mode === 'tac');
  document.getElementById('btn-wire').classList.toggle('active', mode === 'wire');

  if (mode === 'real') {{
    earthMesh.material = blueMarbleMat;
    gridGroup.visible = false;
    atmoMesh.visible = true;
  }} else if (mode === 'tac') {{
    earthMesh.material = tacticalMat;
    gridGroup.visible = true;
    atmoMesh.visible = true;
  }} else {{
    earthMesh.material = cadCoreMat;
    gridGroup.visible = true;
    atmoMesh.visible = false;
  }}
}}
document.getElementById('btn-realistic').onclick = () => setGlobeMode('real');
document.getElementById('btn-tactical').onclick = () => setGlobeMode('tac');
document.getElementById('btn-wire').onclick = () => setGlobeMode('wire');

updateTelemetryUI();

function animate() {{
  requestAnimationFrame(animate);
  if (satObjects.length && simSpeed > 0) {{
    const maxLen = satObjects[selectedSatIdx].data.states.length;
    currentStep += 0.18 * simSpeed;
    if (currentStep >= maxLen) currentStep = 0;
    updateTelemetryUI();
  }} else if (!satObjects.length) {{
    earthMesh.rotation.y += 0.0007;
  }}
  const isInertial = satObjects.length
    && satObjects[selectedSatIdx].data.frame !== 'ITRF';
  if (isInertial && simSpeed > 0) {{
    earthMesh.rotation.y += 0.00022 * simSpeed;
  }}
  controls.update();
  renderer.render(scene, camera);
}}
animate();

window.addEventListener('resize', () => {{
  const w = container.clientWidth;
  const h = container.clientHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}});
// [NASA_EPOCH_MARKERS_START]
(() => {{
  if (typeof THREE === 'undefined' || typeof scene === 'undefined') return;

  // 1. Add slow speeds (0.05x, 0.1x, 0.25x, 0.5x) inside the EXISTING SIM SPEED (X) bar
  let __simSpeedVal = 0.25;
  let __scrubInputEl = null;

  function __wireExistingSpeedBar() {{
    const allBtns = Array.from(document.querySelectorAll('button'));
    const btn1x = allBtns.find(
      (b) => b.textContent && b.textContent.trim().toLowerCase() === '1x'
    );
    const rangeInputs = Array.from(document.querySelectorAll('input[type="range"]'));
    const numInputs = Array.from(document.querySelectorAll('input[type="number"]'));

    if (rangeInputs.length >= 1) {{
      __scrubInputEl = rangeInputs[0];
    }}
    const speedRange = rangeInputs.length >= 2 ? rangeInputs[rangeInputs.length - 1] : null;
    const speedNum = numInputs.length >= 1 ? numInputs[numInputs.length - 1] : null;

    function applySimSpeed(val) {{
      const clamped = Math.max(0.05, Math.min(200, Number(val) || 0.25));
      __simSpeedVal = clamped;
      if (speedRange) {{
        speedRange.min = '0.05';
        speedRange.step = '0.05';
        speedRange.value = String(clamped);
        speedRange.dispatchEvent(new Event('input', {{ bubbles: true }}));
        speedRange.dispatchEvent(new Event('change', {{ bubbles: true }}));
      }}
      if (speedNum) {{
        speedNum.min = '0.05';
        speedNum.step = '0.05';
        speedNum.value = String(clamped);
        speedNum.dispatchEvent(new Event('input', {{ bubbles: true }}));
        speedNum.dispatchEvent(new Event('change', {{ bubbles: true }}));
      }}
    }}

    if (speedRange) {{
      speedRange.min = '0.05';
      speedRange.step = '0.05';
      speedRange.addEventListener('input', () => {{
        __simSpeedVal = Math.max(0.05, Number(speedRange.value) || 0.25);
        if (speedNum) speedNum.value = String(__simSpeedVal);
      }});
    }}
    if (speedNum) {{
      speedNum.min = '0.05';
      speedNum.step = '0.05';
      speedNum.addEventListener('input', () => {{
        __simSpeedVal = Math.max(0.05, Number(speedNum.value) || 0.25);
        if (speedRange) speedRange.value = String(__simSpeedVal);
      }});
    }}

    if (btn1x && btn1x.parentElement && !document.getElementById('nasa-spd-005')) {{
      const slowPresets = [
        {{ id: 'nasa-spd-005', label: '0.05x', val: 0.05 }},
        {{ id: 'nasa-spd-010', label: '0.1x', val: 0.1 }},
        {{ id: 'nasa-spd-025', label: '0.25x', val: 0.25 }},
        {{ id: 'nasa-spd-050', label: '0.5x', val: 0.5 }},
      ];
      slowPresets.forEach((sp) => {{
        const b = document.createElement('button');
        b.id = sp.id;
        b.type = 'button';
        b.className = btn1x.className;
        b.textContent = sp.label;
        b.style.cssText = btn1x.style.cssText;
        b.addEventListener('click', () => applySimSpeed(sp.val));
        btn1x.parentElement.insertBefore(b, btn1x);
      }});
      allBtns.forEach((b) => {{
        const m = (b.textContent || '').trim().match(/^([0-9.]+)x$/i);
        if (m) {{
          const v = parseFloat(m[1]);
          b.addEventListener('click', () => {{
            __simSpeedVal = v;
          }});
        }}
      }});
      applySimSpeed(0.25);
    }}
  }}
  __wireExistingSpeedBar();

  // 2. Smooth continuous orbit line; hide orbital dots/spokes
  let earthRadius = 6378.137;
  let primaryOrbitLine = null;
  let maxOrbitPts = 0;

  scene.traverse((obj) => {{
    if (
      obj.isMesh &&
      obj.geometry &&
      obj.geometry.type === 'SphereGeometry' &&
      obj.geometry.parameters &&
      obj.geometry.parameters.radius > 0
    ) {{
      const r = obj.geometry.parameters.radius;
      if (r > earthRadius * 0.5 || earthRadius === 6378.137) {{
        earthRadius = r;
      }}
    }}
  }});

  scene.traverse((obj) => {{
    if (obj.isPoints && obj.geometry && obj.geometry.attributes && obj.geometry.attributes.position) {{
      obj.geometry.computeBoundingSphere();
      const bs = obj.geometry.boundingSphere;
      if (bs && bs.radius > earthRadius * 0.9 && bs.radius < earthRadius * 12) {{
        obj.visible = false;
      }}
    }}
    if (
      obj.isLine &&
      obj.geometry &&
      obj.geometry.attributes &&
      obj.geometry.attributes.position
    ) {{
      const posAttr = obj.geometry.attributes.position;
      const cnt = posAttr.count;
      if (cnt >= 10) {{
        const r0 = Math.hypot(posAttr.getX(0), posAttr.getY(0), posAttr.getZ(0));
        if (r0 > earthRadius * 1.015 && cnt > maxOrbitPts) {{
          maxOrbitPts = cnt;
          primaryOrbitLine = obj;
        }}
      }}
    }}
  }});

  let orbitPoints = [];
  if (primaryOrbitLine) {{
    const pa = primaryOrbitLine.geometry.attributes.position;
    for (let i = 0; i < pa.count; i++) {{
      orbitPoints.push(new THREE.Vector3(pa.getX(i), pa.getY(i), pa.getZ(i)));
    }}
    if (orbitPoints.length >= 4 && orbitPoints.length < 400) {{
      const curve = new THREE.CatmullRomCurve3(orbitPoints, false, 'centripetal');
      const smoothPts = curve.getPoints(Math.min(1200, orbitPoints.length * 6));
      primaryOrbitLine.geometry.dispose();
      primaryOrbitLine.geometry = new THREE.BufferGeometry().setFromPoints(smoothPts);
      orbitPoints = smoothPts;
    }}
    if (primaryOrbitLine.material) {{
      primaryOrbitLine.material.transparent = true;
      primaryOrbitLine.material.opacity = 0.88;
      if (primaryOrbitLine.material.color) {{
        primaryOrbitLine.material.color.setHex(0x38bdf8);
      }}
      primaryOrbitLine.material.needsUpdate = true;
    }}
  }}

  // 3. Crisp 3D Satellite Model synced to the existing EPOCH SCRUB & SIM SPEED bar
  function createSatelliteModel(scaleUnit) {{
    const satGrp = new THREE.Group();
    const u = Math.max(scaleUnit * 0.022, 0.018);

    const bus = new THREE.Mesh(
      new THREE.BoxGeometry(u * 1.35, u * 1.15, u * 1.35),
      new THREE.MeshStandardMaterial({{
        color: 0xfbbf24,
        metalness: 0.65,
        roughness: 0.28,
        emissive: 0x78350f,
        emissiveIntensity: 0.35,
      }})
    );
    satGrp.add(bus);

    const wingMat = new THREE.MeshStandardMaterial({{
      color: 0x1d4ed8,
      metalness: 0.5,
      roughness: 0.25,
      emissive: 0x1e40af,
      emissiveIntensity: 0.45,
      side: THREE.DoubleSide,
    }});
    const wingGeo = new THREE.BoxGeometry(u * 3.4, u * 0.08, u * 1.15);
    const leftWing = new THREE.Mesh(wingGeo, wingMat);
    leftWing.position.set(-u * 2.55, 0, 0);
    const rightWing = new THREE.Mesh(wingGeo, wingMat);
    rightWing.position.set(u * 2.55, 0, 0);
    satGrp.add(leftWing, rightWing);

    const beacon = new THREE.Mesh(
      new THREE.SphereGeometry(u * 0.55, 16, 16),
      new THREE.MeshBasicMaterial({{ color: 0xe0f2fe }})
    );
    beacon.position.set(0, u * 0.85, 0);
    satGrp.add(beacon);

    const halo = new THREE.Mesh(
      new THREE.SphereGeometry(u * 1.9, 20, 20),
      new THREE.MeshBasicMaterial({{
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
      }})
    );
    satGrp.add(halo);
    return satGrp;
  }}

  scene.add(new THREE.AmbientLight(0xffffff, 0.55));

  if (orbitPoints.length >= 2) {{
    const satMesh = createSatelliteModel(earthRadius);
    satMesh.position.copy(orbitPoints[0]);
    scene.add(satMesh);

    const trailMax = Math.min(orbitPoints.length, 240);
    const trailLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(
        orbitPoints.slice(0, Math.max(2, trailMax))
      ),
      new THREE.LineBasicMaterial({{
        color: 0x7dd3fc,
        transparent: true,
        opacity: 0.95,
      }})
    );
    scene.add(trailLine);

    let __orbitFrac = 0.0;
    let __lastAnimTs = performance.now();

    function __tickSmoothSatellite(now) {{
      requestAnimationFrame(__tickSmoothSatellite);
      const dt = Math.min(0.05, Math.max(0.001, (now - __lastAnimTs) / 1000));
      __lastAnimTs = now;

      if (__scrubInputEl && (parseFloat(__scrubInputEl.max) || 0) > 0) {{
        const mx = parseFloat(__scrubInputEl.max);
        const mn = parseFloat(__scrubInputEl.min) || 0;
        __orbitFrac = Math.min(
          1,
          Math.max(0, (parseFloat(__scrubInputEl.value) - mn) / Math.max(1e-6, mx - mn))
        );
      }} else {{
        __orbitFrac = (__orbitFrac + (dt * __simSpeedVal) / 90.0) % 1.0;
      }}

      const fIdx = __orbitFrac * (orbitPoints.length - 1);
      const i0 = Math.floor(fIdx);
      const i1 = Math.min(orbitPoints.length - 1, i0 + 1);
      const alpha = fIdx - i0;
      satMesh.position.lerpVectors(orbitPoints[i0], orbitPoints[i1], alpha);
      satMesh.lookAt(0, 0, 0);

      const startI = Math.max(0, i0 - trailMax);
      const segPts = orbitPoints.slice(startI, i0 + 1);
      segPts.push(satMesh.position.clone());
      if (segPts.length >= 2) {{
        trailLine.geometry.setFromPoints(segPts);
      }}
    }}
    requestAnimationFrame(__tickSmoothSatellite);
  }}

  // 4. Clean Initial (T0) & After-Epoch (T) Orbit Nodes (NO spokes)
  const __epochData = /*__NASA_EPOCH_MARKERS_JSON__*/null;
  if (!__epochData || !__epochData.init || !__epochData.target) return;

  const refV0 = orbitPoints.length > 0 ? orbitPoints[0] : null;
  const kmScale = earthRadius / 6378.137;
  const candidates = [
    (p, s) => new THREE.Vector3(p[0] * s, p[2] * s, -p[1] * s),
    (p, s) => new THREE.Vector3(p[0] * s, p[1] * s, p[2] * s),
    (p, s) => new THREE.Vector3(p[0] * s, p[2] * s, p[1] * s),
    (p, s) => new THREE.Vector3(-p[0] * s, p[2] * s, p[1] * s),
  ];

  let mapFn = candidates[0];
  let activeScale = kmScale;
  const initRaw = __epochData.init.xyz_km;
  const initMagKm = Math.hypot(initRaw[0], initRaw[1], initRaw[2]);

  if (refV0 && initMagKm > 100) {{
    activeScale = refV0.length() / initMagKm;
    let bestErr = Infinity;
    for (const fn of candidates) {{
      const v = fn(initRaw, activeScale);
      const err = v.distanceTo(refV0);
      if (err < bestErr) {{
        bestErr = err;
        mapFn = fn;
      }}
    }}
  }}

  const pInit = mapFn(__epochData.init.xyz_km, activeScale);
  const pTarget = mapFn(__epochData.target.xyz_km, activeScale);
  const markerR = Math.max(earthRadius * 0.017, 0.014);

  function makeLabelSprite(text, bgHex, borderHex) {{
    const cvs = document.createElement('canvas');
    cvs.width = 540;
    cvs.height = 112;
    const ctx = cvs.getContext('2d');
    ctx.fillStyle = bgHex;
    ctx.strokeStyle = borderHex;
    ctx.lineWidth = 5;
    ctx.beginPath();
    if (ctx.roundRect) {{
      ctx.roundRect(10, 12, 520, 88, 20);
    }} else {{
      ctx.rect(10, 12, 520, 88);
    }}
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 28px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 270, 56);
    const tex = new THREE.CanvasTexture(cvs);
    const mat = new THREE.SpriteMaterial({{
      map: tex,
      depthTest: false,
      transparent: true,
    }});
    const spr = new THREE.Sprite(mat);
    spr.scale.set(earthRadius * 0.42, earthRadius * 0.088, 1);
    spr.renderOrder = 999;
    return spr;
  }}

  function addCleanOrbitNode(posVec, colorHex, glowHex, labelText) {{
    const grp = new THREE.Group();
    const core = new THREE.Mesh(
      new THREE.SphereGeometry(markerR, 20, 20),
      new THREE.MeshBasicMaterial({{ color: colorHex }})
    );
    core.position.copy(posVec);
    grp.add(core);

    const halo = new THREE.Mesh(
      new THREE.SphereGeometry(markerR * 2.0, 20, 20),
      new THREE.MeshBasicMaterial({{
        color: glowHex,
        transparent: true,
        opacity: 0.25,
        depthWrite: false,
      }})
    );
    halo.position.copy(posVec);
    grp.add(halo);

    const spr = makeLabelSprite(labelText, 'rgba(6, 13, 27, 0.88)', glowHex);
    const outDir = posVec.clone().normalize();
    spr.position.copy(posVec).addScaledVector(outDir, markerR * 3.8);
    grp.add(spr);

    scene.add(grp);
    return halo;
  }}

  const initTag = `T0 ${{__epochData.init.lat_str}}, ${{__epochData.init.lon_str}}`;
  const targetTag = `T+${{__epochData.target.elapsed_hr}}h ${{__epochData.target.lat_str}}, ${{__epochData.target.lon_str}}`;
  addCleanOrbitNode(pInit, 0x22c55e, '#22c55e', initTag);
  const targetHalo = addCleanOrbitNode(pTarget, 0x38bdf8, '#38bdf8', targetTag);

  function pulseTarget(now) {{
    requestAnimationFrame(pulseTarget);
    const s = 1.0 + 0.3 * Math.sin(now * 0.004);
    targetHalo.scale.set(s, s, s);
  }}
  requestAnimationFrame(pulseTarget);

  // Place Lat/Lon HUD badge at top-left so bottom EPOCH SCRUB / SIM SPEED bar stays clean
  const hud = document.createElement('div');
  hud.style.cssText = [
    'position:fixed',
    'left:14px',
    'top:54px',
    'z-index:20',
    'background:rgba(5,12,26,0.84)',
    'border:1px solid rgba(56,189,248,0.35)',
    'border-radius:10px',
    'padding:7px 11px',
    'color:#e2e8f0',
    'font:11.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace',
    'pointer-events:none',
    'backdrop-filter:blur(6px)',
  ].join(';');
  hud.innerHTML =
    `<div style="color:#22c55e;font-weight:700;">● T0 INIT: ${{__epochData.init.lat_str}}, ${{__epochData.init.lon_str}} (Alt ${{__epochData.init.alt_km}} km)</div>` +
    `<div style="color:#38bdf8;font-weight:700;">● AFTER +${{__epochData.target.elapsed_hr}}h: ${{__epochData.target.lat_str}}, ${{__epochData.target.lon_str}} (Alt ${{__epochData.target.alt_km}} km)</div>`;
  document.body.appendChild(hud);
}})();
// [NASA_EPOCH_MARKERS_END]
</script>
</body>
</html>"""

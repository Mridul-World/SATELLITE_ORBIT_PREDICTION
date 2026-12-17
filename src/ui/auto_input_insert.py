"""One-click Auto-Insert Fetch Data & Select Engine helper for Streamlit sidebar."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import streamlit as st

_MU = 398600.4418
_RE = 6378.137
_ROOT = Path(__file__).resolve().parents[2]


def _alt_from_mm(mm: float) -> float:
    n = mm * 2.0 * math.pi / 86400.0
    return (_MU / (n * n)) ** (1.0 / 3.0) - _RE if n > 0.0 else 420.0


def _regime(alt_km: float) -> str:
    if alt_km < 2000.0:
        return "LEO"
    if alt_km < 35000.0:
        return "MEO"
    return "GEO"


def _extract_raw_text(val: Any) -> str:
    """Extract raw TLE/OEM/OMM text from str, bytes, tuple, list, dict, or object."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore")
    if isinstance(val, dict):
        if "line1" in val and "line2" in val:
            nm = str(
                val.get("name")
                or val.get("object_name")
                or val.get("OBJECT_NAME")
                or "LIVE-TLE"
            )
            return f"{nm}\n{val['line1']}\n{val['line2']}"
        for k in ("raw", "text", "tle", "payload", "oem", "omm", "content"):
            if k in val and isinstance(val[k], str):
                return val[k]
        return json.dumps(val)
    if isinstance(val, (list, tuple)):
        if val and isinstance(val[0], dict):
            return json.dumps(val[0])
        strs = [str(x).strip() for x in val if isinstance(x, str) and str(x).strip()]
        return "\n".join(strs)
    for attr in ("raw", "text", "tle", "payload"):
        av = getattr(val, attr, None)
        if isinstance(av, str) and av.strip():
            return av
    return ""


def _match_opt(
    opts: list[Any], labels: dict[str, str], pats: tuple[str, ...]
) -> Any | None:
    for pat in pats:
        p_low = pat.lower()
        for o in opts:
            o_str = str(o).lower()
            l_str = str(labels.get(str(o), "")).lower()
            if p_low in o_str or (l_str and p_low in l_str):
                return o
    return None


def parse_tle(raw: str) -> dict[str, Any] | None:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if ln.startswith("1 ") and len(ln) >= 68 and i + 1 < len(lines):
            l2 = lines[i + 1]
            if l2.startswith("2 ") and len(l2) >= 68:
                name = (
                    lines[i - 1]
                    if i > 0 and not lines[i - 1].startswith(("1 ", "2 "))
                    else "LIVE-TLE"
                )
                try:
                    mm = float(l2[52:63])
                except ValueError:
                    mm = 15.0
                alt = _alt_from_mm(mm)
                return {
                    "kind": "TLE",
                    "name": name,
                    "text": f"{name}\n{ln}\n{l2}",
                    "alt_km": alt,
                    "regime": _regime(alt),
                }
    return None


def parse_oem(raw: str) -> dict[str, Any] | None:
    if "CCSDS_OEM_VERS" not in raw and "META_START" not in raw:
        return None
    meta: dict[str, Any] = {
        "kind": "OEM",
        "name": "LIVE-OEM",
        "text": raw.strip(),
        "alt_km": 20150.0,
        "regime": "MEO",
    }
    in_meta = False
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        up = s.upper()
        if up.startswith("META_START"):
            in_meta = True
            continue
        if up.startswith("META_STOP"):
            in_meta = False
            continue
        if up.startswith("COMMENT"):
            for rx, key in (
                (r"MASS\s*\(KG\)\s*=\s*([0-9.eE+-]+)", "mass_kg"),
                (r"DRAG_?AREA\s*\(M\*\*2\)\s*=\s*([0-9.eE+-]+)", "drag_area_m2"),
                (r"DRAG_?COEFF\s*=\s*([0-9.eE+-]+)", "drag_cd"),
            ):
                m = re.search(rx, s, re.IGNORECASE)
                if m:
                    meta[key] = float(m.group(1))
            continue
        if in_meta and "=" in s:
            k, v = s.split("=", 1)
            if k.strip().upper() == "OBJECT_NAME" and v.strip():
                meta["name"] = v.strip()
        elif not in_meta and s[0].isdigit():
            parts = s.split()
            if len(parts) >= 4:
                try:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    alt = max(120.0, math.sqrt(x * x + y * y + z * z) - _RE)
                    meta["alt_km"] = alt
                    meta["regime"] = _regime(alt)
                    break
                except ValueError:
                    continue
    return meta


def parse_omm(raw: str) -> dict[str, Any] | None:
    s = raw.strip()
    if not s:
        return None
    if s.startswith(("{", "[")):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return None
        rec = (
            obj[0]
            if isinstance(obj, list) and obj
            else (obj if isinstance(obj, dict) else None)
        )
        if not isinstance(rec, dict) or "MEAN_MOTION" not in rec:
            return None
        alt = _alt_from_mm(float(rec["MEAN_MOTION"]))
        return {
            "kind": "OMM",
            "name": str(rec.get("OBJECT_NAME") or "LIVE-OMM"),
            "text": s,
            "alt_km": alt,
            "regime": _regime(alt),
        }
    if "<omm" in s.lower() or "CCSDS_OMM_VERS" in s:
        m_mm = re.search(
            r"<MEAN_MOTION>\s*([0-9.eE+-]+)\s*</MEAN_MOTION>", s, re.IGNORECASE
        ) or re.search(r"MEAN_MOTION\s*=\s*([0-9.eE+-]+)", s, re.IGNORECASE)
        m_nm = re.search(
            r"<OBJECT_NAME>\s*([^<]+)\s*</OBJECT_NAME>", s, re.IGNORECASE
        ) or re.search(r"OBJECT_NAME\s*=\s*(.+)", s, re.IGNORECASE)
        alt = _alt_from_mm(float(m_mm.group(1)) if m_mm else 15.0)
        return {
            "kind": "OMM",
            "name": m_nm.group(1).strip() if m_nm else "LIVE-OMM",
            "text": s,
            "alt_km": alt,
            "regime": _regime(alt),
        }
    return None


def _track_most_recent_fetch(fetch_keys: dict[str, list[str]]) -> None:
    prev_sigs = dict(st.session_state.get("__auto_fetch_sigs__") or {})
    latest_grp = st.session_state.get("__auto_fetch_latest_grp__")
    for grp in ("tle", "non_tle"):
        for k in dict.fromkeys(fetch_keys.get(grp, [])):
            txt = _extract_raw_text(st.session_state.get(k))
            if len(txt.strip()) >= 20:
                sig = f"{len(txt)}:{txt[:90]}"
                if prev_sigs.get(k) != sig:
                    prev_sigs[k] = sig
                    latest_grp = grp
    st.session_state["__auto_fetch_sigs__"] = prev_sigs
    if latest_grp in {"tle", "non_tle"}:
        st.session_state["__auto_fetch_latest_grp__"] = latest_grp


def detect_latest_payload(
    fetch_keys: dict[str, list[str]], prefer: str = "auto"
) -> dict[str, Any] | None:
    eff = (
        prefer
        if prefer != "auto"
        else str(st.session_state.get("__auto_fetch_latest_grp__") or "auto")
    )
    cands: list[tuple[int, dict[str, Any]]] = []
    order = ("tle", "non_tle") if eff == "tle" else ("non_tle", "tle")
    for gi, grp in enumerate(order):
        for k in dict.fromkeys(fetch_keys.get(grp, [])):
            txt = _extract_raw_text(st.session_state.get(k))
            if len(txt.strip()) < 20:
                continue
            parsed = parse_oem(txt) or parse_omm(txt) or parse_tle(txt)
            if parsed is not None:
                cands.append((gi * 10, parsed))
                break
    for k, val in st.session_state.items():
        kl = str(k).lower()
        if not any(
            t in kl
            for t in ("_ct_last_tle", "live_orekit", "fetch", "tle", "oem", "omm")
        ):
            continue
        if k in {"auto_tle_text_widget", "sb_op_oem_raw", "sb_op_omm_raw"}:
            continue
        txt = _extract_raw_text(val)
        if len(txt.strip()) < 25:
            continue
        parsed = parse_oem(txt) or parse_omm(txt) or parse_tle(txt)
        if parsed is not None:
            match_p = (
                eff == "auto"
                or (eff == "tle" and parsed["kind"] == "TLE")
                or (eff == "non_tle" and parsed["kind"] != "TLE")
            )
            cands.append((25 if match_p else 70, parsed))
    if eff in {"auto", "non_tle"}:
        for pat in (
            "data/sp3_30day/*oem*.txt",
            "data/**/*oem*",
            "data/**/*omm*.json",
            "data/**/*omm*.xml",
        ):
            for fp in sorted(
                _ROOT.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True
            ):
                if fp.is_file() and fp.stat().st_size < 500_000:
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                    parsed = parse_oem(txt) or parse_omm(txt)
                    if parsed is not None:
                        cands.append((80, parsed))
                        break
    if eff in {"auto", "tle"}:
        tle_fp = _ROOT / "data" / "tle" / "live_celestrak.tle"
        if tle_fp.is_file():
            parsed = parse_tle(tle_fp.read_text(encoding="utf-8", errors="ignore"))
            if parsed is not None:
                cands.append((90, parsed))
    if not cands:
        return None
    cands.sort(key=lambda item: item[0])
    return cands[0][1]


def apply_auto_insert(
    widget_map: dict[str, dict[str, Any]],
    fetch_keys: dict[str, list[str]],
    prefer: str = "auto",
) -> None:
    payload = detect_latest_payload(fetch_keys, prefer=prefer)
    if payload is None:
        st.session_state["__auto_insert_msg__"] = (
            "warn",
            "No fetched TLE or OEM/OMM found yet. Click Fetch above first.",
        )
        return
    kind, regime, alt_km = payload["kind"], payload["regime"], float(payload["alt_km"])

    def set_choice(role: str, pats: tuple[str, ...]) -> Any | None:
        spec = widget_map.get(role)
        if not spec or not spec.get("key"):
            return None
        picked = _match_opt(spec.get("options") or [], spec.get("labels") or {}, pats)
        if picked is not None:
            st.session_state[spec["key"]] = picked
        return picked

    def set_val(role: str, val: Any) -> None:
        spec = widget_map.get(role)
        if spec and spec.get("key"):
            st.session_state[spec["key"]] = val

    if (
        "preset" in widget_map
        and widget_map["preset"].get("key") != "_gs_preset_select"
    ):
        set_choice("preset", ("custom satellite", "custom"))

    if kind == "TLE":
        chosen_eng = set_choice("engine", ("sgp4", "sdp4", "tle", "orekit numerical"))
        set_val("tle_text", payload["text"])
        eng_lbl = (
            str(chosen_eng)
            if chosen_eng is not None
            else "SGP4/SDP4 (option list missing)"
        )
        phys_lbl = "Mean Elements (SGP4)"
    else:
        chosen_eng = set_choice(
            "engine",
            ("orekit numerical", "numerical", "oem" if kind == "OEM" else "omm"),
        )
        if kind == "OEM":
            set_val("oem_text", payload["text"])
            for fk in ("mass_kg", "drag_area_m2", "drag_cd"):
                if fk in payload:
                    set_val(fk, float(payload[fk]))
        else:
            set_val("omm_text", payload["text"])
        is_leo = regime == "LEO"
        set_val("enable_drag", is_leo)
        set_val("enable_srp", True)
        set_val("enable_sun_gravity", True)
        set_val("enable_moon_gravity", True)
        set_val("enable_relativity", True)
        set_val("enable_solid_tides", True)
        set_choice("output_frame", ("gcrf", "eme2000"))
        if is_leo:
            set_choice("space_weather_source", ("sw_last5years", "cssi", "live"))
        eng_lbl = (
            str(chosen_eng)
            if chosen_eng is not None
            else "Orekit Numerical (option list missing)"
        )
        phys_lbl = "Drag ON + SW_LAST5YEARS" if is_leo else "Drag OFF + SRP/Tides/GR ON"

    st.session_state["__auto_insert_msg__"] = (
        "ok",
        f"Inserted {payload['name']} ({kind}, {regime} ~{alt_km:,.0f} km) -> {eng_lbl} · {phys_lbl}",
    )


def render_auto_insert_button(
    widget_map: dict[str, dict[str, Any]],
    fetch_keys: dict[str, list[str]],
    *,
    via_sidebar_attr: bool = False,
) -> None:
    _track_most_recent_fetch(fetch_keys)
    ui = st.sidebar if via_sidebar_attr else st
    ui.button(
        "Auto-Insert Fetch Data & Select Engine",
        key="btn_auto_insert_fetch_data",
        type="primary",
        width="stretch",
        on_click=apply_auto_insert,
        args=(widget_map, fetch_keys, "auto"),
        help="Reads latest TLE or non-TLE (OEM/OMM) fetch, fills inputs, and automatically switches Propagation Method.",
    )
    ui.caption("Reads latest TLE or OEM/OMM fetch · Auto-sets engine & forces")
    msg = st.session_state.get("__auto_insert_msg__")
    if isinstance(msg, tuple) and len(msg) == 2:
        lvl, text = msg
        (ui.success if lvl == "ok" else ui.warning)(text)

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import html
import re
from zoneinfo import ZoneInfo

import streamlit as st

CLOCK_ZONES: dict[str, tuple[str, timezone | ZoneInfo]] = {
    "IST (UTC+05:30)": ("IST", timezone(timedelta(hours=5, minutes=30), name="IST")),
    "UTC (UTC+00:00)": ("UTC", timezone.utc),
    "New York (ET)": ("ET", ZoneInfo("America/New_York")),
    "London (UK)": ("UK", ZoneInfo("Europe/London")),
    "Los Angeles (PT)": ("PT", ZoneInfo("America/Los_Angeles")),
    "Tokyo (JST)": ("JST", timezone(timedelta(hours=9), name="JST")),
}

SPAN_MODES = ["Date Range (From → To)", "Fixed Duration"]
DURATION_UNITS = {"Minutes": 60.0, "Hours": 3600.0, "Days": 86400.0}
_TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?\s*$")


@dataclass
class PropagationWindow:
    clicked: bool
    is_valid: bool
    error: str | None
    mode: str
    clock_zone_label: str
    tz_short: str
    start_utc: datetime | None
    end_utc: datetime | None
    duration_seconds: float
    playback_rate: float
    table_step_s: float
    frame_name: str


def _parse_time_str(raw: str) -> tuple[time | None, bool]:
    match = _TIME_RE.match(raw)
    if not match:
        return None, False
    hour, minute, second, frac = match.groups()
    h, m, s = int(hour), int(minute), int(second)
    if not (0 <= h <= 23 and 0 <= m <= 59 and 0 <= s <= 59):
        return None, False
    us = int(frac.ljust(6, "0")) if frac else 0
    return time(h, m, s, us), bool(frac)


def _format_dt(dt: datetime, fallback_label: str) -> str:
    fmt = "%Y-%m-%d %H:%M:%S.%f" if dt.microsecond else "%Y-%m-%d %H:%M:%S"
    return f"{dt.strftime(fmt)} {dt.tzname() or fallback_label}"


def _format_utc(dt_utc: datetime) -> str:
    fmt = "%Y-%m-%d %H:%M:%S.%f" if dt_utc.microsecond else "%Y-%m-%d %H:%M:%S"
    return f"{dt_utc.strftime(fmt)} UTC"


def _combine_local(
    d: date,
    raw_time: str,
    tz: timezone | ZoneInfo,
    preserve_us_if_match: tuple[date, str, int] | None = None,
) -> datetime | None:
    parsed, has_frac = _parse_time_str(raw_time)
    if parsed is None:
        return None
    if preserve_us_if_match and not has_frac:
        base_date, base_hms, base_us = preserve_us_if_match
        if d == base_date and parsed.strftime("%H:%M:%S") == base_hms:
            parsed = parsed.replace(microsecond=base_us)
    return datetime.combine(d, parsed, tzinfo=tz)


def to_orekit_absolute_date(dt_utc: datetime):
    from org.orekit.time import AbsoluteDate, TimeScalesFactory

    utc_scale = TimeScalesFactory.getUTC()
    sec = dt_utc.second + dt_utc.microsecond / 1_000_000.0
    return AbsoluteDate(
        dt_utc.year,
        dt_utc.month,
        dt_utc.day,
        dt_utc.hour,
        dt_utc.minute,
        sec,
        utc_scale,
    )


def render_propagation_controls(
    default_epoch_utc: datetime,
    frame_name: str = "EME2000",
    default_clock_zone: str = "IST (UTC+05:30)",
    default_duration_hours: float = 3.0,
    default_playback_rate: float = 60.0,
    default_table_step_s: float = 30.0,
    key_prefix: str = "orbit_span",
) -> PropagationWindow:
    if default_epoch_utc.tzinfo is None:
        default_epoch_utc = default_epoch_utc.replace(tzinfo=timezone.utc)
    else:
        default_epoch_utc = default_epoch_utc.astimezone(timezone.utc)

    if default_clock_zone not in CLOCK_ZONES:
        default_clock_zone = "IST (UTC+05:30)"

    k_mode = f"{key_prefix}_mode"
    k_tz = f"{key_prefix}_tz"
    k_tz_prev = f"{key_prefix}_tz_prev"
    k_from_date = f"{key_prefix}_from_date"
    k_to_date = f"{key_prefix}_to_date"
    k_from_time = f"{key_prefix}_from_time"
    k_to_time = f"{key_prefix}_to_time"
    k_dur_val = f"{key_prefix}_dur_val"
    k_dur_unit = f"{key_prefix}_dur_unit"
    k_playback = f"{key_prefix}_playback"
    k_step = f"{key_prefix}_step"
    k_epoch_sig = f"{key_prefix}_epoch_sig"
    k_base_us = f"{key_prefix}_base_us"
    k_base_date = f"{key_prefix}_base_date"
    k_base_hms = f"{key_prefix}_base_hms"

    st.session_state.setdefault(k_mode, SPAN_MODES[0])
    st.session_state.setdefault(k_tz, default_clock_zone)
    st.session_state.setdefault(k_dur_val, float(default_duration_hours))
    st.session_state.setdefault(k_dur_unit, "Hours")
    st.session_state.setdefault(k_playback, float(default_playback_rate))
    st.session_state.setdefault(k_step, float(default_table_step_s))

    active_tz_label = st.session_state[k_tz]
    tz_short, active_tz = CLOCK_ZONES[active_tz_label]
    epoch_sig = default_epoch_utc.isoformat()

    if st.session_state.get(k_epoch_sig) != epoch_sig:
        start_local = default_epoch_utc.astimezone(active_tz)
        end_local = (
            default_epoch_utc + timedelta(hours=default_duration_hours)
        ).astimezone(active_tz)
        st.session_state[k_from_date] = start_local.date()
        st.session_state[k_from_time] = start_local.strftime("%H:%M:%S")
        st.session_state[k_to_date] = end_local.date()
        st.session_state[k_to_time] = end_local.strftime("%H:%M:%S")
        st.session_state[k_tz_prev] = active_tz_label
        st.session_state[k_epoch_sig] = epoch_sig
        st.session_state[k_base_date] = start_local.date()
        st.session_state[k_base_hms] = start_local.strftime("%H:%M:%S")
        st.session_state[k_base_us] = start_local.microsecond
    elif st.session_state.get(k_tz_prev) != active_tz_label:
        prev_label = st.session_state.get(k_tz_prev, default_clock_zone)
        _, prev_tz = CLOCK_ZONES.get(prev_label, CLOCK_ZONES[default_clock_zone])
        base_meta = (
            st.session_state[k_base_date],
            st.session_state[k_base_hms],
            st.session_state[k_base_us],
        )
        old_start = _combine_local(
            st.session_state[k_from_date], st.session_state[k_from_time], prev_tz, base_meta
        )
        old_end = _combine_local(
            st.session_state[k_to_date], st.session_state[k_to_time], prev_tz
        )
        if old_start is not None:
            new_start = old_start.astimezone(active_tz)
            st.session_state[k_from_date] = new_start.date()
            st.session_state[k_from_time] = new_start.strftime("%H:%M:%S")
            st.session_state[k_base_date] = new_start.date()
            st.session_state[k_base_hms] = new_start.strftime("%H:%M:%S")
            st.session_state[k_base_us] = new_start.microsecond
        if old_end is not None:
            new_end = old_end.astimezone(active_tz)
            st.session_state[k_to_date] = new_end.date()
            st.session_state[k_to_time] = new_end.strftime("%H:%M:%S")
        st.session_state[k_tz_prev] = active_tz_label

    with st.container(border=True):
        c_mode, c_tz, c_a, c_b, c_btn = st.columns(
            [1.45, 1.35, 1.25, 1.25, 1.15], vertical_alignment="bottom"
        )
        with c_mode:
            mode = st.selectbox(
                "Propagation Span",
                options=SPAN_MODES,
                key=k_mode,
                help="Select exact From/To dates and times or propagate by a fixed duration.",
            )
        with c_tz:
            st.selectbox(
                "Clock Zone",
                options=list(CLOCK_ZONES.keys()),
                key=k_tz,
            )

        is_range_mode = mode == SPAN_MODES[0]
        if is_range_mode:
            with c_a:
                from_date = st.date_input(
                    f"From Date ({tz_short})",
                    key=k_from_date,
                    format="YYYY/MM/DD",
                )
            with c_b:
                to_date = st.date_input(
                    f"To Date ({tz_short})",
                    key=k_to_date,
                    format="YYYY/MM/DD",
                )
        else:
            with c_a:
                dur_val = st.number_input(
                    "Duration",
                    min_value=0.01,
                    step=0.5,
                    format="%.2f",
                    key=k_dur_val,
                )
            with c_b:
                dur_unit = st.selectbox(
                    "Unit",
                    options=list(DURATION_UNITS.keys()),
                    key=k_dur_unit,
                )

        with c_btn:
            raw_clicked = st.button(
                "Propagate Orbit",
                type="primary",
                use_container_width=True,
                key=f"{key_prefix}_propagate_btn",
            )

        if is_range_mode:
            t_from, t_to, _ = st.columns([1.6, 1.6, 3.2])
            with t_from:
                from_time_str = st.text_input("From Time (HH:MM:SS)", key=k_from_time)
            with t_to:
                to_time_str = st.text_input("To Time (HH:MM:SS)", key=k_to_time)

            base_meta = (
                st.session_state[k_base_date],
                st.session_state[k_base_hms],
                st.session_state[k_base_us],
            )
            start_local = _combine_local(from_date, from_time_str, active_tz, base_meta)
            end_local = _combine_local(to_date, to_time_str, active_tz)
        else:
            start_local = default_epoch_utc.astimezone(active_tz)
            end_local = start_local + timedelta(
                seconds=float(dur_val) * DURATION_UNITS[dur_unit]
            )

        error: str | None = None
        start_utc: datetime | None = None
        end_utc: datetime | None = None
        duration_seconds = 0.0

        if start_local is None:
            error = "Invalid From Time. Use HH:MM:SS (24-hour format, e.g., 21:39:46)."
        elif end_local is None:
            error = "Invalid To Time. Use HH:MM:SS (24-hour format, e.g., 00:39:46)."
        else:
            start_utc = start_local.astimezone(timezone.utc)
            end_utc = end_local.astimezone(timezone.utc)
            duration_seconds = (end_utc - start_utc).total_seconds()
            if duration_seconds <= 0:
                error = "Target date/time must be after the From date/time."

        r_info, r_play, r_step = st.columns(
            [3.8, 1.15, 1.15], vertical_alignment="bottom"
        )
        with r_info:
            if (
                error is None
                and start_local is not None
                and end_local is not None
                and start_utc is not None
                and end_utc is not None
            ):
                t0_local_txt = html.escape(_format_dt(start_local, tz_short))
                t0_utc_txt = html.escape(_format_utc(start_utc))
                tgt_local_txt = html.escape(_format_dt(end_local, tz_short))
                tgt_utc_txt = html.escape(_format_utc(end_utc))
                frame_txt = html.escape(frame_name)
                st.markdown(
                    f"""<div style="background:rgba(10,20,38,0.88);border:1px solid #1e3a5f;border-radius:8px;padding:10px 14px;font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:0.78rem;line-height:1.8;">
<div><span style="color:#64748b;">EPOCH T<sub>0</sub></span> <span style="color:#f59e0b;font-weight:600;">{t0_local_txt}</span> <span style="color:#64748b;">({t0_utc_txt})</span> <span style="color:#475569;">&rarr;</span></div>
<div><span style="color:#64748b;">TARGET</span> <span style="color:#f59e0b;font-weight:600;">{tgt_local_txt}</span> <span style="color:#64748b;">({tgt_utc_txt})</span> &nbsp;&nbsp;<span style="color:#64748b;">FRAME</span> <span style="color:#38bdf8;font-weight:600;">{frame_txt}</span></div>
</div>""",
                    unsafe_allow_html=True,
                )
            else:
                st.error(error or "Invalid propagation range.")

        with r_play:
            playback_rate = st.number_input(
                "Playback Rate (×)",
                min_value=1.0,
                step=1.0,
                format="%.2f",
                key=k_playback,
            )

        with r_step:
            table_step_s = st.number_input(
                "Table Step (s)",
                min_value=1.0,
                step=1.0,
                format="%.2f",
                key=k_step,
            )

        is_valid = error is None and start_utc is not None and end_utc is not None
        if raw_clicked and is_valid and start_utc is not None and end_utc is not None:
            st.session_state["_dr_range_active"] = True
            st.session_state["_dr_start_utc"] = start_utc
            st.session_state["_dr_end_utc"] = end_utc
            st.session_state["_dr_duration_seconds"] = duration_seconds
            st.session_state["_dr_duration_days"] = duration_seconds / 86400.0
            st.session_state["_dr_playback_rate"] = float(playback_rate)
            st.session_state["_dr_table_step_s"] = float(table_step_s)
            st.session_state["_dr_applied_summary"] = (
                f"Span saved: {duration_seconds / 3600.0:.2f} hr "
                f"({duration_seconds / 86400.0:.4f} days) | "
                f"{_format_utc(start_utc)} → {_format_utc(end_utc)}"
            )

        if st.session_state.get("_dr_applied_summary"):
            st.caption(
                f"Active range — {st.session_state['_dr_applied_summary']} "
                "(synced to Duration (days) for propagation)"
            )

    return PropagationWindow(
        clicked=bool(raw_clicked and is_valid),
        is_valid=is_valid,
        error=error,
        mode=mode,
        clock_zone_label=active_tz_label,
        tz_short=tz_short,
        start_utc=start_utc,
        end_utc=end_utc,
        duration_seconds=duration_seconds,
        playback_rate=float(playback_rate),
        table_step_s=float(table_step_s),
        frame_name=frame_name,
    )

"""Pydantic data models for orbital inputs, ephemerides, maneuvers, and covariance."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Vector3D(BaseModel):
    x: float
    y: float
    z: float


class OrbitalElements(BaseModel):
    semi_major_axis_m: float | None = None
    eccentricity: float | None = None
    inclination_deg: float | None = None
    raan_deg: float | None = None
    argument_of_perigee_deg: float | None = None
    true_anomaly_deg: float | None = None
    mean_anomaly_deg: float | None = None


class SatelliteInput(BaseModel):
    satellite_name: str | None = None
    epoch: str | None = None
    time_scale: str | None = None
    coordinate_frame: str | None = None

    position_m: Vector3D | None = None
    velocity_m_s: Vector3D | None = None

    orbital_elements: OrbitalElements = Field(default_factory=OrbitalElements)

    source_format: str
    source_file: str | None = None

    tle_line1: str | None = None
    tle_line2: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class EphemerisState(BaseModel):
    epoch: str
    position_m: Vector3D
    velocity_m_s: Vector3D
    mass_kg: float | None = None
    pos_sigma_m: Vector3D | None = None
    vel_sigma_m_s: Vector3D | None = None


class EphemerisSegment(BaseModel):
    satellite_name: str | None = None
    object_id: str | None = None
    center_name: str | None = None
    coordinate_frame: str | None = None
    time_system: str | None = None

    states: list[EphemerisState] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EphemerisSeries(BaseModel):
    source_format: str = "oem"
    source_file: str | None = None

    segments: list[EphemerisSegment] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

"""Pydantic data models shared by every stage of the pipeline."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

ObjectType = Literal["person", "vehicle", "animal", "package", "other"]
Severity = Literal["LOW", "MEDIUM", "HIGH"]


class Frame(BaseModel):
    frame_id: int
    timestamp: datetime
    zone: str
    description: str

    @field_validator("zone")
    @classmethod
    def _norm_zone(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_")


class Telemetry(BaseModel):
    timestamp: datetime
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float = Field(ge=0, le=100)
    location: Optional[str] = None


class DetectedObject(BaseModel):
    type: ObjectType
    label: str                      # finer class: truck, van, car, man, dog, package ...
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    zone: str
    activity: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)   # e.g. clothing: hoodie
    entity_id: Optional[str] = None                        # filled in by context tracking


class Detection(BaseModel):
    frame_id: int
    objects: list[DetectedObject] = Field(default_factory=list)
    activity: str = "clear"
    source: Literal["rules", "llm"] = "rules"


class LogEvent(BaseModel):
    frame_id: int
    timestamp: datetime
    message: str
    entity_id: Optional[str] = None

    def line(self, seconds: bool = False) -> str:
        return f"[LOG]   {self.timestamp:{'%H:%M:%S' if seconds else '%H:%M'}}  {self.message}"


class Alert(BaseModel):
    alert_id: str
    rule_id: str
    frame_id: int
    timestamp: datetime
    severity: Severity
    message: str
    action: str
    entity_id: Optional[str] = None
    zone: Optional[str] = None

    def line(self, seconds: bool = False) -> str:
        sev = {"MEDIUM": "MED"}.get(self.severity, self.severity)
        return f"[ALERT] {self.timestamp:{'%H:%M:%S' if seconds else '%H:%M'}}  {sev:<5} {self.message} → {self.action}"


class ProcessedFrame(BaseModel):
    """Everything the pipeline produced for one frame (streamed to the dashboard)."""
    frame: Frame
    telemetry: Optional[Telemetry] = None
    detection: Detection
    logs: list[LogEvent] = Field(default_factory=list)
    alerts: list[Alert] = Field(default_factory=list)

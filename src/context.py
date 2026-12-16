"""Entity tracking across frames.

Detections are linked into persistent entities ("vehicle-1" = blue Ford F150) by
attribute compatibility, so a second sighting is a *repeat visit* of the same
entity rather than a new one. For every entity we keep first/last seen, a list
of visits (a visit ends after `visit_gap_min` unseen) and how long it has been
in its current zone (dwell time).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from pydantic import BaseModel, Field

from .config import zones_config
from .models import DetectedObject, Detection

_GENERIC_LABELS = {"vehicle", "person", "animal", "object", "other"}


class Visit(BaseModel):
    number: int
    start: datetime
    end: datetime
    zones: list[str] = Field(default_factory=list)

    @property
    def duration_min(self) -> float:
        return (self.end - self.start).total_seconds() / 60


class Entity(BaseModel):
    entity_id: str
    type: str
    label: str
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)
    known: bool = False
    first_seen: datetime
    last_seen: datetime
    current_zone: str
    zone_since: datetime
    last_activity: Optional[str] = None
    visits: list[Visit] = Field(default_factory=list)
    frame_ids: list[int] = Field(default_factory=list)

    @property
    def name(self) -> str:
        if self.type == "vehicle":
            parts = [self.color, self.make, self.model or self.label]
            if self.model and self.label in {"van", "suv", "bus", "motorcycle"}:
                parts.append(self.label)
            text = " ".join(p for p in parts if p)
        elif self.type == "person":
            base = "Person" if self.label in {"person", "group"} else self.label
            if self.label == "group":
                base = "Group of people"
            wear = " ".join(p for p in [self.color, " ".join(self.attributes[:2])] if p)
            text = f"{base} in {wear}" if self.attributes else (
                f"{base} in {self.color}" if self.color else base)
        else:
            text = " ".join(p for p in [self.color, self.label] if p)
        return text[:1].upper() + text[1:]

    @property
    def visit_count(self) -> int:
        return len(self.visits)

    def visits_within(self, now: datetime, hours: float = 24) -> int:
        return sum(1 for v in self.visits if v.start > now - timedelta(hours=hours))

    def dwell_min(self) -> float:
        return (self.last_seen - self.zone_since).total_seconds() / 60


class Observation(BaseModel):
    """One sighting of an entity in one frame, with the context the rules need."""
    entity: Entity
    obj: DetectedObject
    new_visit: bool
    zone_changed: bool
    activity_changed: bool
    dwell_min: float
    visits_today: int


def _signature(obj: DetectedObject | Entity) -> dict[str, object]:
    sig: dict[str, object] = {"color": obj.color}
    if obj.type == "vehicle":
        sig.update(make=obj.make, model=obj.model,
                   label=None if obj.label in _GENERIC_LABELS else obj.label)
    elif obj.type == "person":
        sig["attributes"] = frozenset(obj.attributes) or None
    else:
        sig["label"] = obj.label
        if obj.type == "package":
            sig["zone"] = obj.zone if isinstance(obj, DetectedObject) else obj.current_zone
    return sig


class ContextTracker:
    def __init__(self, visit_gap_min: Optional[float] = None,
                 known_vehicles: Optional[list[dict]] = None):
        cfg = zones_config()
        self.visit_gap = timedelta(minutes=visit_gap_min if visit_gap_min is not None
                                   else cfg.get("tracking", {}).get("visit_gap_min", 30))
        self.known_vehicles = known_vehicles if known_vehicles is not None else cfg.get("known_vehicles", [])
        self.entities: dict[str, Entity] = {}
        self._counters: dict[str, int] = {}
        self._by_type: dict[str, list[Entity]] = {}

    # ------------------------------------------------------------ matching
    def _match(self, obj: DetectedObject, ts: datetime, claimed: set[str]) -> Optional[Entity]:
        sig = _signature(obj)
        specified = {k: v for k, v in sig.items() if v is not None}
        best, best_key = None, None
        for ent in self._by_type.get(obj.type, []):
            if ent.entity_id in claimed:
                continue
            esig = _signature(ent)
            if any(esig.get(k) is not None and esig[k] != v for k, v in specified.items()):
                continue  # conflicting attribute -> different entity
            score = sum(1 for k, v in specified.items() if esig.get(k) == v)
            recent = ts - ent.last_seen <= self.visit_gap
            if obj.type == "person" and ent.label not in _GENERIC_LABELS | {"group"} \
                    and obj.label not in _GENERIC_LABELS | {"group"} and ent.label != obj.label:
                continue  # "worker" vs "driver"
            if score == 0 and not recent:
                continue  # an attribute-less sighting only continues a recent entity
            key = (score, ent.last_seen)
            if best_key is None or key > best_key:
                best, best_key = ent, key
        return best

    def _is_known(self, ent: Entity) -> bool:
        if ent.type != "vehicle":
            return False
        for kv in self.known_vehicles:
            if all(str(getattr(ent, k) or "").lower() == str(v).lower() for k, v in kv.items()):
                return True
        return False

    def _new_entity(self, obj: DetectedObject, ts: datetime) -> Entity:
        n = self._counters[obj.type] = self._counters.get(obj.type, 0) + 1
        ent = Entity(entity_id=f"{obj.type}-{n}", type=obj.type, label=obj.label, color=obj.color,
                     make=obj.make, model=obj.model, attributes=list(obj.attributes),
                     first_seen=ts, last_seen=ts, current_zone=obj.zone, zone_since=ts)
        self.entities[ent.entity_id] = ent
        self._by_type.setdefault(obj.type, []).append(ent)
        return ent

    # ------------------------------------------------------------ update
    def update(self, detection: Detection, ts: datetime) -> list[Observation]:
        observations: list[Observation] = []
        claimed: set[str] = set()
        for obj in detection.objects:
            ent = self._match(obj, ts, claimed)
            is_new_entity = ent is None
            if ent is None:
                ent = self._new_entity(obj, ts)
            claimed.add(ent.entity_id)

            # merge in newly learned attributes (e.g. make seen up close)
            for attr in ("color", "make", "model"):
                if getattr(obj, attr) and not getattr(ent, attr):
                    setattr(ent, attr, getattr(obj, attr))
            if ent.label in _GENERIC_LABELS and obj.label not in _GENERIC_LABELS:
                ent.label = obj.label
            ent.attributes.extend(a for a in obj.attributes if a not in ent.attributes)
            ent.known = self._is_known(ent)

            gap = ts - ent.last_seen
            new_visit = is_new_entity or gap > self.visit_gap or not ent.visits
            zone_changed = new_visit or obj.zone != ent.current_zone
            if zone_changed:
                ent.current_zone, ent.zone_since = obj.zone, ts
            if new_visit:
                ent.visits.append(Visit(number=len(ent.visits) + 1, start=ts, end=ts, zones=[obj.zone]))
            else:
                visit = ent.visits[-1]
                visit.end = ts
                if visit.zones[-1] != obj.zone:
                    visit.zones.append(obj.zone)

            # A frame that doesn't say what the entity is doing (activity None) is not a change:
            # noisy captions would otherwise flip "parked" -> "spotted" -> "parked" every frame.
            activity_changed = obj.activity is not None and obj.activity != ent.last_activity
            if obj.activity is not None:
                ent.last_activity = obj.activity
            ent.last_seen = ts
            ent.frame_ids.append(detection.frame_id)
            obj.entity_id = ent.entity_id

            observations.append(Observation(
                entity=ent, obj=obj, new_visit=new_visit, zone_changed=zone_changed,
                activity_changed=activity_changed, dwell_min=ent.dwell_min(),
                visits_today=ent.visits_within(ts)))
        return observations

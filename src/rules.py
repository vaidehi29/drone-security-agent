"""YAML-driven alert rules.

Rules are evaluated per *observation* (an entity seen in a frame) or, for rules
that only reference `telemetry.*`, once per frame. An object rule fires at most
once per entity visit; a telemetry rule fires once per episode and re-arms when
its condition stops holding.
"""
from __future__ import annotations

import logging
import operator
from datetime import datetime, time
from typing import Any, Optional

from pydantic import BaseModel, Field

from .config import rules_config, zones_config
from .context import Observation
from .models import Alert, Frame, Severity, Telemetry

log = logging.getLogger(__name__)

_OPS = {"_gte": operator.ge, "_lte": operator.le, "_gt": operator.gt,
        "_lt": operator.lt, "_eq": operator.eq}
_SPECIAL = {"object", "zone", "activity", "known", "after_hours", "time_between"}


class Rule(BaseModel):
    id: str
    when: dict[str, Any]
    severity: Severity
    action: str
    message: Optional[str] = None

    @property
    def is_telemetry_rule(self) -> bool:
        return all(k.startswith("telemetry.") for k in self.when)


def _hhmm(value: str) -> time:
    return datetime.strptime(value, "%H:%M").time()


def in_window(t: time, start: time, end: time) -> bool:
    """True if t is in [start, end); windows may wrap past midnight."""
    return start <= t < end if start <= end else (t >= start or t < end)


def _split_op(key: str) -> tuple[str, Any]:
    for suffix, op in _OPS.items():
        if key.endswith(suffix):
            return key[: -len(suffix)], op
    return key, operator.eq


class _Formatter(dict):
    def __missing__(self, key):  # unknown placeholders render as "?" instead of raising
        return "?"


class RuleEngine:
    def __init__(self, rules: Optional[list[dict]] = None, zones: Optional[dict] = None):
        self.rules = [Rule(**r) for r in (rules if rules is not None else rules_config())]
        self.zones_cfg = zones if zones is not None else zones_config()
        hours = self.zones_cfg.get("business_hours", {"start": "07:00", "end": "21:00"})
        self.business = (_hhmm(hours["start"]), _hhmm(hours["end"]))
        self._fired: set[tuple] = set()
        self._active_telemetry: set[str] = set()
        self._count = 0

    # ------------------------------------------------------------ helpers
    def zone_type(self, zone: str) -> str:
        return self.zones_cfg.get("zones", {}).get(zone, {}).get("type", "unknown")

    def zone_label(self, zone: str) -> str:
        return self.zones_cfg.get("zones", {}).get(zone, {}).get("label", zone.replace("_", " "))

    def after_hours(self, ts: datetime) -> bool:
        return not in_window(ts.time(), *self.business)

    def _matches(self, when: dict, ctx: dict) -> bool:
        for key, expected in when.items():
            if key == "object":
                want = {expected} if isinstance(expected, str) else set(expected)
                if ctx.get("type") not in want and ctx.get("label") not in want:
                    return False
            elif key == "zone":
                want = {expected} if isinstance(expected, str) else set(expected)
                if ctx.get("zone") not in want and ctx.get("zone_type") not in want:
                    return False
            elif key == "activity":
                want = {expected} if isinstance(expected, str) else set(expected)
                if ctx.get("activity") not in want:
                    return False
            elif key == "known":
                if ctx.get("type") != "vehicle" or bool(ctx.get("known")) != bool(expected):
                    return False
            elif key == "after_hours":
                if ctx["after_hours"] != bool(expected):
                    return False
            elif key == "time_between":
                if not in_window(ctx["timestamp"].time(), _hhmm(expected[0]), _hhmm(expected[1])):
                    return False
            else:
                field, op = _split_op(key)
                value = ctx.get(field)
                if value is None or not op(value, expected):
                    return False
        return True

    def _make_alert(self, rule: Rule, frame: Frame, ctx: dict, entity_id: Optional[str]) -> Alert:
        self._count += 1
        template = rule.message or "{name}: rule " + rule.id + " at {zone_label}."
        message = template.format_map(_Formatter(ctx))
        return Alert(alert_id=f"A{self._count:04d}", rule_id=rule.id, frame_id=frame.frame_id,
                     timestamp=frame.timestamp, severity=rule.severity, message=message,
                     action=rule.action, entity_id=entity_id, zone=frame.zone)

    # ------------------------------------------------------------ evaluate
    def evaluate(self, frame: Frame, telemetry: Optional[Telemetry],
                 observations: list[Observation]) -> list[Alert]:
        alerts: list[Alert] = []
        base = {"timestamp": frame.timestamp, "time": f"{frame.timestamp:%H:%M}",
                "after_hours": self.after_hours(frame.timestamp)}

        # telemetry rules: once per episode
        if telemetry is not None:
            tctx = {**base, "zone": frame.zone, "zone_label": self.zone_label(frame.zone),
                    "name": "Drone", **telemetry.model_dump(),
                    **{f"telemetry.{k}": v for k, v in telemetry.model_dump().items()}}
            for rule in (r for r in self.rules if r.is_telemetry_rule):
                if self._matches(rule.when, tctx):
                    if rule.id not in self._active_telemetry:
                        self._active_telemetry.add(rule.id)
                        alerts.append(self._make_alert(rule, frame, tctx, None))
                else:
                    self._active_telemetry.discard(rule.id)

        # object rules: once per entity visit
        for obs in observations:
            ent, obj = obs.entity, obs.obj
            ctx = {**base, "type": ent.type, "label": ent.label, "name": ent.name,
                   "zone": obj.zone, "zone_type": self.zone_type(obj.zone),
                   "zone_label": self.zone_label(obj.zone), "activity": obj.activity,
                   "known": ent.known, "dwell_min": obs.dwell_min,
                   "visits_today": obs.visits_today, "entity_id": ent.entity_id}
            if telemetry is not None:
                ctx.update({f"telemetry.{k}": v for k, v in telemetry.model_dump().items()})
            for rule in (r for r in self.rules if not r.is_telemetry_rule):
                key = (rule.id, ent.entity_id, ent.visit_count)
                if key in self._fired or not self._matches(rule.when, ctx):
                    continue
                self._fired.add(key)
                alerts.append(self._make_alert(rule, frame, ctx, ent.entity_id))
        return alerts

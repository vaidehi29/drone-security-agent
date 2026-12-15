"""Load a scenario, validate it, and align telemetry to frames by timestamp.

Scenario timestamps are wall-clock "HH:MM:SS" strings (as a drone feed reports
them). A patrol can run past midnight, so times are placed on a timeline that
starts at `start_date` and rolls over to the next day whenever the clock goes
backwards. Full ISO datetimes are accepted too.
"""
from __future__ import annotations

import bisect
import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Optional

from pydantic import ValidationError

from .config import zones_config
from .models import Frame, Telemetry

log = logging.getLogger(__name__)


@dataclass
class Scenario:
    name: str
    start_date: date
    frames: list[Frame]
    telemetry: list[Telemetry]
    skipped: list[str] = field(default_factory=list)  # validation problems, for the UI/log


def _parse_clock(value: str) -> time:
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(value.strip(), fmt).time()
        except ValueError:
            continue
    raise ValueError(f"bad timestamp: {value!r}")


class Timeline:
    """Turns a monotonic stream of clock times into datetimes, handling midnight rollover."""

    def __init__(self, start: date):
        self.day = start
        self.last: Optional[time] = None

    def place(self, value: str | datetime) -> datetime:
        if isinstance(value, datetime):
            return value
        if "T" in value or len(value) > 8 and value[4] == "-":
            return datetime.fromisoformat(value)
        t = _parse_clock(value)
        # Clock went backwards by more than an hour -> we crossed midnight.
        if self.last is not None and (datetime.combine(self.day, t) <
                                      datetime.combine(self.day, self.last) - timedelta(hours=1)):
            self.day += timedelta(days=1)
        self.last = t
        return datetime.combine(self.day, t)


def parse_scenario(raw: dict, name: str = "scenario") -> Scenario:
    start = date.fromisoformat(raw.get("start_date", date.today().isoformat()))
    skipped: list[str] = []

    frames: list[Frame] = []
    tl = Timeline(start)
    for i, rec in enumerate(raw.get("frames", [])):
        try:
            frames.append(Frame(frame_id=rec["frame_id"], timestamp=tl.place(rec["timestamp"]),
                                zone=rec.get("zone") or "unknown",
                                description=(rec.get("description") or "").strip()))
        except (KeyError, ValueError, ValidationError) as exc:
            skipped.append(f"frame #{i}: {exc}")

    telemetry: list[Telemetry] = []
    tl = Timeline(start)
    for i, rec in enumerate(raw.get("telemetry", [])):
        try:
            telemetry.append(Telemetry(**{**rec, "timestamp": tl.place(rec["timestamp"])}))
        except (KeyError, ValueError, ValidationError) as exc:
            skipped.append(f"telemetry #{i}: {exc}")

    frames.sort(key=lambda f: f.timestamp)
    telemetry.sort(key=lambda t: t.timestamp)
    for msg in skipped:
        log.warning("Skipped invalid record: %s", msg)
    return Scenario(name=raw.get("name", name), start_date=start, frames=frames,
                    telemetry=telemetry, skipped=skipped)


def load_scenario(path: str | Path) -> Scenario:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        return parse_scenario(json.load(fh), name=path.stem)


def sync(frames: Iterable[Frame], telemetry: list[Telemetry],
         tolerance_s: Optional[float] = None) -> Iterable[tuple[Frame, Optional[Telemetry]]]:
    """Pair each frame with the nearest telemetry sample within `tolerance_s`.

    Frames with no telemetry close enough get `None` (a telemetry gap) rather than
    a stale reading, so downstream telemetry rules simply skip them.
    """
    if tolerance_s is None:
        tolerance_s = zones_config().get("tracking", {}).get("telemetry_tolerance_s", 90)
    times = [t.timestamp for t in telemetry]
    for frame in frames:
        best: Optional[Telemetry] = None
        if times:
            i = bisect.bisect_left(times, frame.timestamp)
            candidates = [telemetry[j] for j in (i - 1, i) if 0 <= j < len(telemetry)]
            best = min(candidates, key=lambda t: abs((t.timestamp - frame.timestamp).total_seconds()))
            if abs((best.timestamp - frame.timestamp).total_seconds()) > tolerance_s:
                best = None
        yield frame, best

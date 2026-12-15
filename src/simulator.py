"""Simulator + end-to-end pipeline.

    Simulator -> Ingest/Sync -> Perception -> Context -> Rules -> Index

CLI:
    python -m src.simulator --scenario data/scenario_day.json        # full pipeline
    python -m src.simulator --scenario data/scenario_day.json --delay 0.2   # "live" stream
    python -m src.simulator --generate 10000 --out data/scenario_10k.json   # synthetic data
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterator, Optional

from . import llm
from .config import ROOT, get_settings, zones_config
from .context import ContextTracker, Observation
from .indexer import FrameIndex
from .ingest import Scenario, load_scenario, parse_scenario, sync
from .models import LogEvent, ProcessedFrame
from .perception import RuleParser, get_parser
from .rules import RuleEngine

log = logging.getLogger(__name__)

_PHRASES = {
    "entering": "entered via {zone}", "leaving": "left via {zone}", "parked": "parked at {zone}",
    "standing": "standing at {zone}", "loitering": "loitering at {zone}", "moving": "moving around {zone}",
    "climbing": "climbing at {zone}", "delivering": "making a delivery at {zone}",
    "inspecting": "inspecting {zone}", "tampering": "tampering at {zone}",
    "running": "running at {zone}", "left": "left at {zone}",
}


def log_message(obs: Observation, zone_label: str, zone_type: str = "perimeter") -> str:
    activity = obs.obj.activity or ""
    template = _PHRASES.get(activity, "spotted at {zone}")
    if zone_type != "perimeter":  # "entered via the garage" reads oddly; only gates/fences are ways in
        template = {"entering": "arrived at {zone}", "leaving": "left the {zone}"}.get(activity, template)
    phrase = template.format(zone=zone_label)
    suffix = ""
    if obs.new_visit and obs.visits_today > 1:
        suffix = f" (visit #{obs.visits_today} today)"
    return f"{obs.entity.name} {phrase}{suffix}."


@dataclass
class PipelineResult:
    frames: int = 0
    logs: list[LogEvent] = field(default_factory=list)
    alerts: list = field(default_factory=list)
    summary: str = ""
    seconds: float = 0.0
    parser: str = "rules"


class Pipeline:
    def __init__(self, db_path: Optional[str | Path] = None, use_llm: Optional[bool] = None,
                 semantic: Optional[bool] = None, rules: Optional[list[dict]] = None,
                 zones: Optional[dict] = None, reset: bool = True, summarize: bool = True):
        self.zones_cfg = zones or zones_config()
        self.parser = get_parser(use_llm) if use_llm is not False else RuleParser()
        self.tracker = ContextTracker()
        self.rules = RuleEngine(rules=rules, zones=self.zones_cfg)
        self.index = FrameIndex(db_path, semantic=semantic)
        self.use_llm = use_llm
        self.summarize = summarize
        if reset:
            self.index.reset()

    def zone_label(self, zone: str) -> str:
        return self.rules.zone_label(zone)

    def iter_run(self, scenario: Scenario) -> Iterator[ProcessedFrame]:
        for frame, telemetry in sync(scenario.frames, scenario.telemetry):
            detection = self.parser.parse(frame)
            observations = self.tracker.update(detection, frame.timestamp)
            logs = [LogEvent(frame_id=frame.frame_id, timestamp=frame.timestamp,
                             message=log_message(o, self.zone_label(o.obj.zone),
                                                 self.rules.zone_type(o.obj.zone)),
                             entity_id=o.entity.entity_id)
                    for o in observations if o.new_visit or o.zone_changed or o.activity_changed]
            alerts = self.rules.evaluate(frame, telemetry, observations)
            pf = ProcessedFrame(frame=frame, telemetry=telemetry, detection=detection,
                                logs=logs, alerts=alerts)
            self.index.add(pf)
            yield pf

    def finish(self, scenario: Scenario) -> str:
        self.index.save_entities(self.tracker.entities.values())
        self.index.set_meta("scenario", scenario.name)
        self.index.set_meta("parser", self.parser.name)
        self.index.set_meta("skipped", scenario.skipped)
        self.index.commit()
        summary = ""
        if self.summarize:
            from .agent import summarize_patrol

            summary = summarize_patrol(self.index, use_llm=self.use_llm)
            self.index.set_meta("summary", summary)
        return summary

    def run(self, scenario: Scenario, on_frame: Optional[Callable[[ProcessedFrame], None]] = None,
            delay: float = 0.0) -> PipelineResult:
        t0 = time.perf_counter()
        result = PipelineResult(parser=self.parser.name)
        for pf in self.iter_run(scenario):
            result.frames += 1
            result.logs += pf.logs
            result.alerts += pf.alerts
            if on_frame:
                on_frame(pf)
            if delay:
                time.sleep(delay)
        result.summary = self.finish(scenario)
        result.seconds = time.perf_counter() - t0
        return result


# ---------------------------------------------------------------- synthetic data
_SYNTH = [
    ("main_gate", "Blue Ford F150 entering via main gate"),
    ("garage", "Blue Ford F150 parked near garage door"),
    ("driveway", "Gray Toyota Camry parked on driveway"),
    ("main_gate", "White Mercedes Sprinter van entering via main gate"),
    ("porch", "Courier in brown uniform delivering a package at porch"),
    ("backyard", "Dog walking across the backyard lawn"),
    ("fence_north", "Fox moving along the north fence line"),
    ("front_yard", "No activity, area clear"),
    ("main_gate", "Person in dark hoodie standing at main gate"),
    ("tool_shed", "Worker in orange vest walking near tool shed"),
    ("driveway", "Red Honda Civic leaving via driveway"),
    ("fence_south", "No motion detected along south fence"),
]


def generate_scenario(n_frames: int, seed: int = 7, start: str = "2026-12-14T06:00:00",
                      step_s: int = 30) -> dict:
    """Synthetic scenario of `n_frames` frames (used for scale tests)."""
    rng = random.Random(seed)
    zones = zones_config()["zones"]
    t = datetime.fromisoformat(start)
    battery = 100.0
    frames, telemetry = [], []
    for i in range(1, n_frames + 1):
        zone, desc = rng.choice(_SYNTH)
        z = zones[zone]
        frames.append({"frame_id": i, "timestamp": t.isoformat(), "zone": zone, "description": desc})
        battery = 100.0 if battery < 15 else battery - rng.uniform(0.05, 0.3)
        if rng.random() > 0.02:  # 2% telemetry dropouts
            telemetry.append({"timestamp": t.isoformat(), "lat": z["lat"], "lon": z["lon"],
                              "altitude_m": 40, "battery_pct": round(battery, 1), "location": zone})
        t += timedelta(seconds=step_s)
    return {"name": f"synthetic_{n_frames}", "start_date": start[:10], "frames": frames,
            "telemetry": telemetry}


# ---------------------------------------------------------------- CLI
def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Run the drone security pipeline on a scenario")
    p.add_argument("--scenario", default=str(ROOT / "data" / "scenario_day.json"))
    p.add_argument("--db", default=None)
    p.add_argument("--delay", type=float, default=0.0, help="seconds between frames (live feel)")
    p.add_argument("--no-llm", action="store_true", help="rule-based perception only")
    p.add_argument("--generate", type=int, help="write a synthetic scenario with N frames and exit")
    p.add_argument("--out", default=None)
    p.add_argument("--quiet", action="store_true", help="only print alerts and the summary")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.generate:
        out = Path(args.out or ROOT / "data" / f"scenario_{args.generate}.json")
        out.write_text(json.dumps(generate_scenario(args.generate), indent=1), encoding="utf-8")
        print(f"wrote {out}")
        return

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    scenario = load_scenario(args.scenario)
    use_llm = False if args.no_llm else None
    pipe = Pipeline(db_path=args.db, use_llm=use_llm)
    print(f"# scenario={scenario.name} frames={len(scenario.frames)} parser={pipe.parser.name} "
          f"semantic={pipe.index.semantic_backend} ollama={'up' if llm.available() else 'down'}")

    def show(pf: ProcessedFrame) -> None:
        if not args.quiet:
            for e in pf.logs:
                print(e.line())
        for a in pf.alerts:
            print(a.line())

    res = pipe.run(scenario, on_frame=show, delay=args.delay)
    print(f"\n# {res.frames} frames, {len(res.logs)} log events, {len(res.alerts)} alerts "
          f"in {res.seconds:.2f}s  -> {pipe.index.db_path}")
    if res.summary:
        print(f"# Summary: {res.summary}")


if __name__ == "__main__":
    main()

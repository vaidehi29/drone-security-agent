import os
import sys
from pathlib import Path

# Tests are deterministic: never call Ollama, even if it is running.
os.environ["USE_LLM"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.ingest import parse_scenario  # noqa: E402
from src.simulator import Pipeline  # noqa: E402

ZONE_LATLON = {"lat": 18.5206, "lon": 73.8565}


def make_scenario(frames, battery=80, telemetry=True, start_date="2026-12-14"):
    """frames: list of (HH:MM:SS, zone, description). Telemetry at every frame unless disabled."""
    fr = [{"frame_id": i, "timestamp": t, "zone": z, "description": d}
          for i, (t, z, d) in enumerate(frames, start=1)]
    tel = []
    if telemetry:
        for t, z, _ in frames:
            b = battery(t) if callable(battery) else battery
            tel.append({"timestamp": t, **ZONE_LATLON, "altitude_m": 40, "battery_pct": b, "location": z})
    return parse_scenario({"name": "test", "start_date": start_date, "frames": fr, "telemetry": tel})


@pytest.fixture
def run(tmp_path):
    """run(scenario) -> (pipeline, result) using rule-based perception and a temp SQLite DB."""
    def _run(scenario):
        pipe = Pipeline(db_path=tmp_path / "test.db", use_llm=False, semantic=False)
        return pipe, pipe.run(scenario)
    return _run

from conftest import make_scenario

from src.ingest import parse_scenario, sync


def test_repeat_vehicle_tracking(run):
    scenario = make_scenario([
        ("12:00:00", "garage", "Blue Ford F150 parked near garage door."),
        ("12:27:00", "main_gate", "Blue Ford F150 leaving via main gate."),
        ("14:32:00", "main_gate", "Blue Ford F150 entering via main gate."),
        ("14:35:00", "garage", "Blue F150 pickup parked at the garage."),
    ])
    pipe, res = run(scenario)

    vehicles = [e for e in pipe.tracker.entities.values() if e.type == "vehicle"]
    assert len(vehicles) == 1, "second F150 entry must not create a new entity"
    truck = vehicles[0]
    assert truck.visit_count == 2 and truck.known
    assert [v.zones for v in truck.visits] == [["garage", "main_gate"], ["main_gate", "garage"]]
    assert "Blue Ford F150 entered via main gate (visit #2 today)." in [e.message for e in res.logs]
    assert res.alerts == []  # known vehicle: no repeat-visit alert


def test_different_vehicles_stay_separate(run):
    scenario = make_scenario([
        ("12:00:00", "driveway", "Red Honda Civic parked on driveway."),
        ("12:01:00", "driveway", "Blue Honda Civic parked on driveway."),
    ])
    pipe, _ = run(scenario)
    assert len([e for e in pipe.tracker.entities.values() if e.type == "vehicle"]) == 2


def test_missing_telemetry(run):
    raw = {
        "start_date": "2026-12-14",
        "frames": [
            {"frame_id": 1, "timestamp": "21:00:00", "zone": "backyard", "description": "Fox in the backyard."},
            {"frame_id": 2, "timestamp": "21:10:00", "zone": "backyard", "description": "No activity."},
            {"frame_id": 3, "timestamp": "bad-time", "zone": "backyard", "description": "corrupt"},
            {"frame_id": 4, "timestamp": "21:20:00", "zone": "backyard", "description": "No activity."},
        ],
        "telemetry": [
            {"timestamp": "21:00:00", "lat": 18.52, "lon": 73.85, "altitude_m": 40, "battery_pct": 90},
            {"timestamp": "21:20:00", "lat": 18.52, "lon": 73.85, "altitude_m": 40},  # no battery: invalid
        ],
    }
    scenario = parse_scenario(raw)
    assert len(scenario.frames) == 3 and len(scenario.telemetry) == 1 and len(scenario.skipped) == 2

    pairs = list(sync(scenario.frames, scenario.telemetry))
    assert [t is not None for _, t in pairs] == [True, False, False]  # no stale readings reused

    pipe, res = run(scenario)  # must not crash on the gaps
    assert res.frames == 3
    assert pipe.index.stats()["telemetry_gaps"] == 2


def test_no_telemetry_at_all(run):
    scenario = make_scenario([("01:00:00", "main_gate", "Person standing at main gate.")], telemetry=False)
    _, res = run(scenario)
    assert res.frames == 1

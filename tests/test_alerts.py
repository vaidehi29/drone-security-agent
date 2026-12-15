from conftest import make_scenario


def _rules(res):
    return [a.rule_id for a in res.alerts]


def test_midnight_loitering_alert(run):
    scenario = make_scenario([
        ("23:55:00", "main_gate", "Person in dark hoodie standing at main gate."),
        ("23:57:00", "main_gate", "Person in dark hoodie looking through the main gate."),
        ("23:59:00", "main_gate", "Person in dark hoodie pacing outside the main gate."),
        ("00:01:00", "main_gate", "Person in dark hoodie still loitering at main gate."),
        ("00:03:00", "main_gate", "Person in dark hoodie still at main gate."),
    ])
    _, res = run(scenario)
    assert _rules(res) == ["night_loitering"]          # fires once per visit, not every frame
    alert = res.alerts[0]
    assert alert.severity == "HIGH"
    assert f"{alert.timestamp:%H:%M}" == "00:01"
    assert alert.timestamp.day == 15                    # crossed midnight onto the next day
    assert "6 min" in alert.message
    assert alert.line().startswith("[ALERT] 00:01  HIGH  Person in dark hoodie loitering at main gate")


def test_no_false_alert_daytime(run):
    scenario = make_scenario([
        ("08:10:00", "porch", "Courier in brown uniform delivering a package at the porch."),
        ("10:15:00", "tool_shed", "Worker in orange vest opening the tool shed door."),
        ("12:00:00", "garage", "Blue Ford F150 parked near garage door."),
        ("14:32:00", "main_gate", "Blue Ford F150 entering via main gate."),     # known vehicle, visit 2
        ("17:36:00", "main_gate", "Person in red jacket standing at the main gate."),
        ("17:50:00", "main_gate", "Person in red jacket still waiting at the main gate."),  # 14 min, daytime
        ("18:00:00", "backyard", "Dog running across the backyard."),
    ])
    _, res = run(scenario)
    assert res.alerts == []


def test_repeat_unknown_vehicle_alert(run):
    scenario = make_scenario([
        ("11:10:00", "main_gate", "White Mercedes Sprinter van entering via main gate."),
        ("11:25:00", "main_gate", "White Mercedes Sprinter van leaving via main gate."),
        ("15:50:00", "main_gate", "White van entering via main gate."),
    ])
    _, res = run(scenario)
    assert _rules(res) == ["repeat_unknown_vehicle"]
    assert res.alerts[0].severity == "MEDIUM" and "visit #2" in res.alerts[0].message


def test_restricted_zone_after_hours(run):
    scenario = make_scenario([
        ("01:30:00", "tool_shed", "Person in dark hoodie trying the tool shed door."),
    ])
    _, res = run(scenario)
    assert _rules(res) == ["restricted_zone_entry"]


def test_low_battery_fires_once_per_episode(run):
    levels = {"03:00:00": 25, "03:15:00": 18, "03:20:00": 16, "04:30:00": 100, "05:00:00": 19}
    scenario = make_scenario([(t, "front_yard", "No activity, area clear.") for t in levels],
                             battery=lambda t: levels[t])
    _, res = run(scenario)
    assert [f"{a.timestamp:%H:%M}" for a in res.alerts] == ["03:15", "05:00"]
    assert res.alerts[0].line() == "[ALERT] 03:15  MED   Drone battery at 18% during patrol. → Return drone to dock"

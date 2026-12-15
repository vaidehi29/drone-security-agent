from datetime import datetime

from conftest import make_scenario

from src.models import Frame
from src.perception import RuleParser


def _frame(desc, zone="garage"):
    return Frame(frame_id=1, timestamp=datetime(2026, 12, 14, 12, 0), zone=zone, description=desc)


def test_parser_vehicle_attributes():
    det = RuleParser().parse(_frame("Blue Ford F150 parked near garage door"))
    assert len(det.objects) == 1
    o = det.objects[0]
    assert (o.type, o.label, o.color, o.make, o.model, o.activity) == \
           ("vehicle", "truck", "blue", "Ford", "F150", "parked")


def test_parser_multiple_objects_and_clothing():
    det = RuleParser().parse(_frame("White van parked on driveway, man in grey jacket walking to porch"))
    types = {o.type: o for o in det.objects}
    assert types["vehicle"].color == "white" and types["vehicle"].label == "van"
    assert types["person"].color == "gray" and "jacket" in types["person"].attributes
    assert types["person"].activity == "moving"


def test_parser_empty_frame():
    det = RuleParser().parse(_frame("No activity, area clear."))
    assert det.objects == [] and det.activity == "clear"


def test_truck_logged_correctly(run):
    scenario = make_scenario([
        ("11:58:00", "front_yard", "No activity, area clear."),
        ("12:00:00", "garage", "Blue Ford F150 parked near garage door."),
    ])
    pipe, res = run(scenario)

    assert [e.message for e in res.logs] == ["Blue Ford F150 parked at garage."]
    assert res.logs[0].line() == "[LOG]   12:00  Blue Ford F150 parked at garage."
    assert res.alerts == []

    rows = pipe.index.by_object("truck")
    assert [r["frame_id"] for r in rows] == [2]
    obj = rows[0]["objects"][0]
    assert (obj["make"], obj["model"], obj["color"], obj["zone"]) == ("ford", "f150", "blue", "garage")

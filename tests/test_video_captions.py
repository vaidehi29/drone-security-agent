"""Real-video mode, using captions recorded from moondream on two aerial clips (no Ollama needed)."""
from datetime import datetime

import pytest

from src import agent
from src.models import Frame
from src.perception import LLMParser, RuleParser, strip_negated
from src.vlm_captioner import caption_problem, clean_caption
from tests.conftest import make_scenario

EMPTY_LOT = "There are no people, vehicles, animals or packages visible in this frame."
EMPTY_LOT_LONG = ("There are no people, vehicles, animals or packages visible in this frame. The image shows "
                  "an aerial view of a large building with a parking lot and a few cars parked in it.")
STREET = "People walking on the sidewalk, cars parked on the street, and a truck driving down the street."


def _objects(description, parser=None):
    frame = Frame(frame_id=1, timestamp=datetime(2026, 12, 16, 12), zone="driveway", description=description)
    return [(o.label, o.activity) for o in (parser or RuleParser()).parse(frame).objects]


# ------------------------------------------------------------ negation
def test_negated_objects_are_not_detected():
    assert _objects(EMPTY_LOT) == []
    assert _objects("There are no people, vehicles or animals visible in the image.") == []


def test_negation_ends_at_the_list():
    # "no people ..." is negated; the cars in the next sentence are real
    assert _objects(EMPTY_LOT_LONG) == [("car", "parked")]
    assert "cars" in strip_negated(EMPTY_LOT_LONG)


def test_parking_lot_is_not_parked_activity():
    # "parking lot" used to give the previous object the activity "parked"
    assert _objects("A person walking near the parking lot") == [("person", "moving")]


def test_llm_cannot_ground_negated_objects():
    parser = LLMParser()
    parser._ask = lambda _d: [{"type": "person", "label": "people"}, {"type": "vehicle", "label": "vehicle"}]
    assert _objects(EMPTY_LOT, parser) == []


# ------------------------------------------------------------ plurals / driving
def test_plurals_and_driving():
    assert _objects(STREET) == [("group", "moving"), ("car", "parked"), ("truck", "moving")]


def test_group_of_people_is_one_object():
    assert _objects("A group of people are walking on a street") == [("group", "moving")]


def test_park_is_a_place_not_parked():
    park = "A group of people are walking around a park. There are also a few birds flying around the park."
    assert _objects(park) == [("group", "moving"), ("bird", "moving")]


def _llm(description, proposals):
    parser = LLMParser()
    parser._ask = lambda _d: proposals
    return sorted(_objects(description, parser))


def test_llm_merge_does_not_duplicate_cars():
    # recorded from qwen2.5:3b on a moondream caption of an airport car park
    desc = ("There are several cars and trucks in the parking lot, including a yellow car, a green car, "
            "and a black car. A person is standing in the parking lot.")
    llm = [{"type": "vehicle", "label": "car", "color": c} for c in ("yellow", "green", "black")] + \
          [{"type": "person", "label": "person", "activity": "standing"}]
    labels = [(l, a) for l, a in _llm(desc, llm)]
    assert labels.count(("car", None)) == 3          # yellow, green, black - no extra generic car
    assert ("truck", None) in labels and ("person", "standing") in labels


def test_llm_people_in_a_group_stay_one_group():
    desc = "A group of people are sitting on the grass near a fence, with cars and a truck parked nearby."
    llm = [{"type": "person", "label": "person", "activity": "standing"}] * 4 + \
          [{"type": "vehicle", "label": "car", "activity": "parked"}] * 3 + \
          [{"type": "vehicle", "label": "truck", "activity": "parked"}]
    assert _llm(desc, llm) == [("car", "parked"), ("group", "standing"), ("truck", "parked")]


# ------------------------------------------------------------ caption validation
@pytest.mark.parametrize("reply, problem", [
    ("[0.42, 0.43, 0.99, 0.56]", "bounding box"),
    ("People: 2, 2, 1, " + "1, " * 200, "repetitive"),
    ("", "empty"),
    ("Street.", "too few words"),
    ("iced pool area, beach, and amusement park with blue and white structures.", "fragment"),
])
def test_bad_captions_are_rejected(reply, problem):
    assert caption_problem(reply) == problem


def test_good_captions_pass():
    assert caption_problem(STREET) is None
    assert caption_problem(EMPTY_LOT) is None
    assert caption_problem("No activity, area clear") is None


def test_long_captions_are_cut_at_a_sentence():
    long = ("The image shows an aerial view of a street with a crosswalk, trees, and parked cars. " * 5).strip()
    out = clean_caption(long)
    assert len(out) <= 300 and out.endswith(".")


# ------------------------------------------------------------ pipeline + summary
def test_empty_lot_video_logs_nothing(run):
    scenario = make_scenario([(f"12:00:{s:02d}", "driveway", EMPTY_LOT) for s in range(5)])
    _, res = run(scenario)
    assert res.logs == [] and res.alerts == []


def test_noisy_captions_do_not_flip_flop(run):
    # a caption that doesn't say what the truck is doing is not an activity change
    caps = [STREET, "People walking on the sidewalk, cars parked in a lot, and a truck on the street.", STREET]
    _, res = run(make_scenario([(f"12:00:{s:02d}", "driveway", c) for s, c in enumerate(caps)]))
    truck_logs = [l.message for l in res.logs if "Truck" in l.message]
    assert truck_logs == ["Truck moving around driveway."]


def test_log_line_with_seconds(run):
    _, res = run(make_scenario([("12:00:07", "driveway", STREET)]))
    assert res.logs[0].line(seconds=True).startswith("[LOG]   12:00:07")
    assert res.logs[0].line().startswith("[LOG]   12:00  ")


NO_ALERT_STATS = {"alerts_by_severity": {}, "alerts": []}


@pytest.mark.parametrize("text", [
    "At 12:00, high alert for a group of people; at 12:00, a car.",     # recorded from qwen2.5:3b
    "At 12:00, high alert for 14 frames.",
    "A HIGH-severity event occurred at 12:00.",
])
def test_summary_with_invented_alerts_is_rejected(text):
    assert agent._invented_alerts(text, NO_ALERT_STATS)


def test_summary_without_alerts_is_kept():
    ok = "The 12:00 patrol saw people walking, parked cars and a truck; no alerts were raised."
    assert agent._invented_alerts(ok, NO_ALERT_STATS) is None
    stats = {"alerts_by_severity": {"HIGH": 1}, "alerts": [{"clock": "01:35", "severity": "HIGH"}]}
    assert agent._invented_alerts("High alert at 01:35: person climbing the south fence.", stats) is None
    assert agent._invented_alerts("High alert at 01:35, and a medium alert at 02:00.", stats)

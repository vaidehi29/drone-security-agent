"""LLM perception grounding, using hallucinations recorded from qwen2.5:3b (no Ollama needed)."""
from datetime import datetime

from src.models import Frame
from src.perception import LLMParser


def _parse(description, llm_objects, zone="main_gate"):
    parser = LLMParser()
    parser._ask = lambda _desc: llm_objects  # stand-in for the model's reply
    frame = Frame(frame_id=1, timestamp=datetime(2026, 12, 15, 0, 1), zone=zone, description=description)
    return parser.parse(frame).objects


def test_places_are_not_objects():
    objs = _parse("Blue Ford F150 leaving the garage toward the main gate.", [
        {"type": "vehicle", "label": "truck", "make": "Ford", "model": "F150", "activity": "leaving"},
        {"type": "other", "label": "garage"},
        {"type": "vehicle", "label": "main gate"},
    ], zone="garage")
    assert len(objs) == 1
    truck = objs[0]
    # colour the LLM dropped is restored from the rule parser, so the known truck stays known
    assert (truck.label, truck.color, truck.make, truck.model) == ("truck", "blue", "Ford", "F150")


def test_invented_details_are_dropped():
    objs = _parse("Person in dark hoodie still loitering at main gate.", [
        {"type": "person", "label": "woman", "color": "black", "attributes": ["dark_hoodie", "gloves"],
         "activity": "lurking"},
    ])
    assert len(objs) == 1
    p = objs[0]
    assert p.label == "person"            # "woman" isn't in the text
    assert p.color == "dark"              # "black" isn't in the text; rules supply "dark"
    assert p.attributes == ["hoodie"]     # "dark_hoodie" normalised, "gloves" invented
    assert p.activity == "loitering"      # "lurking" isn't an allowed activity


def test_llm_misses_are_filled_by_rules():
    objs = _parse("White van parked on driveway, man in grey jacket walking to porch.", [
        {"type": "vehicle", "label": "van", "color": "white", "activity": "parked"},
    ], zone="driveway")
    assert sorted(o.type for o in objs) == ["person", "vehicle"]


def test_llm_duplicate_objects_collapse():
    objs = _parse("Ford F150 parked at garage.", [
        {"type": "vehicle", "label": "truck", "make": "Ford", "model": "F150"},
        {"type": "vehicle", "label": "truck", "make": "Ford", "model": "F150"},
    ], zone="garage")
    assert len(objs) == 1


def test_bad_llm_output_falls_back_to_rules():
    parser = LLMParser()

    def boom(_desc):
        raise ValueError("not JSON")

    parser._ask = boom
    frame = Frame(frame_id=1, timestamp=datetime(2026, 12, 14, 12), zone="garage",
                  description="Blue Ford F150 parked near garage door.")
    det = parser.parse(frame)
    assert det.source == "rules" and det.objects[0].model == "F150"

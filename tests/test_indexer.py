from pathlib import Path

import pytest

from src.agent import SecurityAgent
from src.ingest import load_scenario

SCENARIO = Path(__file__).resolve().parent.parent / "data" / "scenario_day.json"


@pytest.fixture
def day(run):
    pipe, res = run(load_scenario(SCENARIO))
    return pipe.index, res


def _ids(rows):
    return [r["frame_id"] for r in rows]


def test_query_by_time_and_object(day):
    idx, _ = day
    truck = idx.by_object("truck")
    assert truck and all(any(o["label"] == "truck" for o in r["objects"]) for r in truck)
    assert [r["clock"][:5] for r in truck] == ["12:00", "12:25", "12:27", "14:32", "14:35"]

    # time window wrapping midnight
    night = idx.by_time("23:00", "02:00")
    clocks = [r["clock"][:5] for r in night]
    assert clocks and all(c >= "23:00" or c <= "02:00" for c in clocks)
    assert "00:01" in clocks and "12:00" not in clocks

    gate = idx.by_zone("main gate")
    assert gate and {r["zone"] for r in gate} == {"main_gate"}

    combined = idx.query_frames(object="person", zone="main_gate", time_from="22:00", time_to="05:00")
    assert [r["clock"][:5] for r in combined] == ["23:55", "23:57", "23:59", "00:01", "00:04"]

    assert idx.by_object("blue f150") == truck
    assert idx.by_object("van") and not idx.by_object("motorcycle")


def test_semantic_search_fallback(day):
    idx, _ = day
    assert idx.semantic_backend == "lexical"
    rows = idx.semantic("suspicious activity near the fence", k=3)
    assert rows[0]["description"].startswith("Person in dark hoodie climbing")


def test_search_router(day):
    idx, _ = day
    assert idx.search("show all truck events")["kind"] == "frames"
    res = idx.search("frames between 00:00 and 06:00")
    assert res["kind"] == "frames" and all(r["clock"] <= "06:00:59" for r in res["rows"])
    assert idx.search("everything at main_gate")["explain"] == "zone=main_gate"
    hist = idx.search("history of blue F150")
    assert hist["kind"] == "entity" and hist["rows"][0]["visit_count"] == 2
    assert idx.search("high alerts")["kind"] == "alerts"
    # "after 22:00" on an overnight patrol continues past midnight
    late = idx.search("main gate after 22:00")["rows"]
    assert [r["clock"][:5] for r in late] == ["23:55", "23:57", "23:59", "00:01", "00:04"]


def test_agent_fallback_answers(day):
    idx, _ = day
    agent = SecurityAgent(idx, use_llm=False)
    assert "Blue Ford F150" in agent.ask("What objects were in the video?")
    answer = agent.ask("When did the truck enter?")
    assert "14:32" in answer and "12:00" not in answer
    assert "loitering" in agent.ask("show high alerts")

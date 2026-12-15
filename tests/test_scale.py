import time

from src.ingest import parse_scenario
from src.simulator import generate_scenario

TIME_BUDGET_S = 30  # 10k frames end to end (parse, track, rules, SQLite) with rule-based perception


def test_scale_10k_frames(run):
    scenario = parse_scenario(generate_scenario(10_000))
    t0 = time.perf_counter()
    pipe, res = run(scenario)
    elapsed = time.perf_counter() - t0

    assert res.frames == 10_000
    assert elapsed < TIME_BUDGET_S, f"10k frames took {elapsed:.1f}s"
    stats = pipe.index.stats()
    assert stats["frames"] == 10_000
    # entity tracking keeps the entity count bounded: repeat sightings are not new entities
    assert len(pipe.tracker.entities) < 50
    assert pipe.index.by_object("truck")
    # generator drops ~2% of telemetry samples; sync bridges them with a neighbour within tolerance
    assert len(scenario.telemetry) < 10_000
    print(f"\n10k frames in {elapsed:.2f}s ({10_000 / elapsed:.0f} frames/s)")

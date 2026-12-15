"""Precompute a patrol locally (with Ollama) for the hosted demo.

    python -m src.precompute                       # day scenario, LLM if available
    python -m src.precompute --no-llm              # rule-based only

Writes data/precomputed/:
    index.db       - the full SQLite index (frames, detections, entities, alerts, logs, summary)
    results.json   - the same alerts / logs / entities / summary as plain JSON
    manifest.json  - how it was produced (models, parser, timings)

The hosted app runs with DEMO_MODE=true and serves these files, because free CPU
hosts can't run the models at a usable speed.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import llm
from .config import ROOT, get_settings
from .ingest import load_scenario
from .simulator import Pipeline


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Precompute results for the hosted demo")
    p.add_argument("--scenario", default=str(ROOT / "data" / "scenario_day.json"))
    p.add_argument("--out", default=None, help="output folder (default: PRECOMPUTED_DIR)")
    p.add_argument("--no-llm", action="store_true")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = get_settings()
    out = Path(args.out) if args.out else settings.precomputed_dir
    out.mkdir(parents=True, exist_ok=True)
    db = out / "index.db"
    if db.exists():
        db.unlink()

    use_llm = False if args.no_llm else None
    if use_llm is None and not llm.available(settings.llm_model):
        print(f"! {settings.llm_model} not available in Ollama - precomputing with rule-based perception")

    scenario = load_scenario(args.scenario)
    # semantic=False: the hosted app has no embedding model, so it uses lexical search
    pipe = Pipeline(db_path=db, use_llm=use_llm, semantic=False)
    print(f"Precomputing {scenario.name}: {len(scenario.frames)} frames, perception={pipe.parser.name}")
    res = pipe.run(scenario, on_frame=lambda pf: [print(x.line()) for x in pf.alerts])

    idx = pipe.index
    results = {
        "summary": res.summary,
        "stats": idx.stats(),
        "alerts": idx.alerts(),
        "logs": idx.logs(),
        "entities": idx.entities(),
    }
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    manifest = {
        "scenario": scenario.name,
        "frames": res.frames,
        "parser": pipe.parser.name,
        "llm_model": settings.llm_model if pipe.parser.name == "llm" else None,
        "seconds": round(res.seconds, 1),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "machine": f"{platform.system()} {platform.machine()}",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    idx.conn.close()
    print(f"\n{res.frames} frames, {len(res.alerts)} alerts in {res.seconds:.0f}s")
    print(f"Summary: {res.summary}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

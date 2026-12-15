"""Real-video mode: sample frames with OpenCV, caption them with a local VLM,
and feed the captions through the same pipeline as simulated frames.

    python -m src.vlm_captioner --video data/videos/sample.mp4 --fps 1 --zone driveway

Captions are cached in CACHE_DIR keyed by (video hash, fps, model), so a video is
only captioned once. The output scenario JSON is also written next to the cache
so it can be replayed with `python -m src.simulator --scenario <file>`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from . import llm
from .config import get_settings, zones_config

log = logging.getLogger(__name__)

PROMPT = ("You are a security camera analyst. In ONE sentence, describe the people, vehicles "
          "(with colour, make and model if visible), animals and packages in this frame and what "
          "they are doing. If nothing notable is visible, say 'No activity, area clear'.")


def _file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def sample_frames(video: Path, fps: float):
    """Yield (offset_seconds, jpeg_bytes) sampled at `fps` frames per second."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(native / fps)), 1)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                h, w = frame.shape[:2]
                if max(h, w) > 768:  # keep VLM input small: faster on CPU
                    scale = 768 / max(h, w)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    yield i / native, buf.tobytes()
            i += 1
    finally:
        cap.release()


def caption(image: bytes, model: Optional[str] = None) -> str:
    msg = llm.chat([{"role": "user", "content": PROMPT, "images": [image]}],
                   model=model or get_settings().vlm_model, temperature=0.1)
    return (msg.get("content") or "").strip().replace("\n", " ")


def caption_video(video: str | Path, fps: float = 1.0, zone: str = "driveway",
                  start: str = "12:00:00", start_date: Optional[str] = None,
                  model: Optional[str] = None) -> dict:
    video = Path(video)
    settings = get_settings()
    model = model or settings.vlm_model
    cache_dir = settings.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{video.stem}_{_file_hash(video)}_{fps}_{model.replace(':', '-')}.json"

    if cache_file.exists():
        captions = json.loads(cache_file.read_text(encoding="utf-8"))
        log.info("using cached captions %s", cache_file)
    else:
        if not llm.available(model):
            raise RuntimeError(f"VLM '{model}' is not available in Ollama - run `ollama pull {model}`")
        captions = []
        for n, (offset, jpg) in enumerate(sample_frames(video, fps), start=1):
            text = caption(jpg, model)
            captions.append({"offset_s": round(offset, 2), "caption": text})
            print(f"  [{offset:7.1f}s] {text}", flush=True)
        cache_file.write_text(json.dumps(captions, indent=1), encoding="utf-8")

    day = start_date or datetime.now().date().isoformat()
    t0 = datetime.fromisoformat(f"{day}T{start}")
    z = zones_config()["zones"].get(zone, {"lat": 0.0, "lon": 0.0})
    frames, telemetry = [], []
    for i, c in enumerate(captions, start=1):
        ts = (t0 + timedelta(seconds=c["offset_s"])).isoformat()
        frames.append({"frame_id": i, "timestamp": ts, "zone": zone, "description": c["caption"]})
        telemetry.append({"timestamp": ts, "lat": z["lat"], "lon": z["lon"], "altitude_m": 35,
                          "battery_pct": 90, "location": zone})
    scenario = {"name": f"video_{video.stem}", "start_date": day, "frames": frames, "telemetry": telemetry}
    (cache_dir / f"scenario_{video.stem}.json").write_text(json.dumps(scenario, indent=1), encoding="utf-8")
    return scenario


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Caption a real video with a local VLM and run the pipeline")
    p.add_argument("--video", required=True)
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--zone", default="driveway", help="zone the camera is watching")
    p.add_argument("--start", default="12:00:00", help="wall-clock time of the first frame")
    p.add_argument("--model", default=None)
    p.add_argument("--db", default=None)
    p.add_argument("--no-run", action="store_true", help="only caption, don't run the pipeline")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    scenario = caption_video(args.video, fps=args.fps, zone=args.zone, start=args.start, model=args.model)
    print(f"# {len(scenario['frames'])} captioned frames")
    if args.no_run:
        return

    from .ingest import parse_scenario
    from .simulator import Pipeline

    pipe = Pipeline(db_path=args.db)
    res = pipe.run(parse_scenario(scenario),
                   on_frame=lambda pf: [print(x.line()) for x in (*pf.logs, *pf.alerts)])
    print(f"\n# {res.frames} frames, {len(res.alerts)} alerts. Summary: {res.summary}")


if __name__ == "__main__":
    main()

# 🛰️ Drone Security Analyst Agent

An AI agent that monitors a fixed property through a docked drone. It takes in drone **telemetry** and **video frames**, recognises objects and activity, keeps context across the whole patrol, raises **real-time security and safety alerts**, and indexes every frame so you can query it by time, object, zone or plain-language question.

> **Live demo:** [drone-security-agent.streamlit.app](https://drone-security-agent-4yoebwvazuipikvx3p2vgc.streamlit.app/) (runs in demo mode with precomputed results; see the [deployment note](#deployment-note))

---

## ✨ Features

| Capability | What it does |
|---|---|
| **Telemetry + video ingest** | Reads simulated frames (text descriptions) and telemetry (time, position, altitude, battery) and syncs them by timestamp, including patrols that run past midnight. Optional real-video mode captions sampled frames with a VLM. |
| **Object & event detection** | Turns each frame into structured detections: type, label, colour, make, model, clothing, zone and activity. |
| **Context tracking** | Links detections across frames into entities, so a repeat visit shows up as *"Blue Ford F150 entered via main gate (visit #2 today)"* and not as a new vehicle. Also tracks first/last seen, the path through zones, and how long something stays in one place. |
| **Rule-based alerts** | Rules are defined in YAML (night loitering, perimeter climbing, restricted zones after hours, repeat unknown vehicles, low battery). Each alert has a severity and a recommended action, and fires once per visit rather than every frame. |
| **Frame-by-frame index** | SQLite for structured queries (time, object, zone, entity) plus a Chroma vector index for semantic search. |
| **Agent Q&A** | An LLM agent with tools answers follow-up questions such as *"What objects were in the video?"* or *"When did the truck enter?"* |
| **Video summary** | A one-sentence AI summary of the whole patrol. |
| **Dashboard** | Live stream view, alert feed, event log, frame search, timeline, drone map, entity table and an agent chat panel. |
| **Works without a model** | Every LLM step has a deterministic fallback, so the pipeline, tests and dashboard still run when Ollama is down. |

### Sample output

Real output from `python -m src.simulator` on `data/scenario_day.json`:

```text
[LOG]   12:00  Blue Ford F150 parked at garage.
[LOG]   14:32  Blue Ford F150 entered via main gate (visit #2 today).
[ALERT] 15:50  MED   Unknown White Mercedes Sprinter van back on property (visit #2 today). → Flag plate for review
[ALERT] 00:01  HIGH  Person in dark hoodie loitering at main gate (6 min). → Dispatch security and trigger floodlight
[ALERT] 01:30  HIGH  Person in dark hoodie in restricted zone (tool shed) after hours. → Notify owner immediately
[ALERT] 01:35  HIGH  Person in dark hoodie climbing at south fence. → Dispatch security and sound siren
[ALERT] 03:15  MED   Drone battery at 18% during patrol. → Return drone to dock
```

```text
> python -m src.indexer --query-object truck
frame_0013  12:00  garage       Blue Ford F150 parked near garage door.
frame_0014  12:25  garage       Blue Ford F150 leaving the garage toward the main gate.
frame_0015  12:27  main_gate    Blue Ford F150 leaving via main gate.
frame_0017  14:32  main_gate    Blue Ford F150 entering via main gate.
frame_0018  14:35  garage       Blue Ford F150 parked at the garage.
```

---

## 🏗️ Architecture

```
┌────────────────┐    ┌───────────────┐    ┌─────────────────┐    ┌────────────────┐
│   Simulator    │───▶│ Ingest / Sync │───▶│   Perception    │───▶│ Context Store  │
│ frames +       │    │ (align by     │    │ (LLM proposes → │    │ (entity        │
│ telemetry      │    │  timestamp)   │    │  grounded in    │    │  tracking,     │
└────────────────┘    └───────────────┘    │  the text)      │    │  visits, dwell)│
                                           └─────────────────┘    └───────┬────────┘
                                                                          ▼
┌────────────────┐    ┌──────────────────────────────┐          ┌────────────────┐
│   Dashboard    │◀───│  Agent (LLM + tools)         │◀─────────│  Rule Engine   │──▶ Alerts
│  (Streamlit)   │    │  query_frames, get_alerts,   │          │  (YAML rules)  │
└────────────────┘    │  semantic_search,            │          └────────────────┘
                      │  get_entity_history, stats   │
                      └──────────────┬───────────────┘
                                     ▼
                      ┌──────────────────────────────┐
                      │ Frame Index                  │
                      │ SQLite (structured) +        │
                      │ Chroma (semantic)            │
                      └──────────────────────────────┘
```

### Design choices

- **Grounded perception.** Small local models hallucinate: in testing, `qwen2.5:3b` called a "person" a "woman", dropped colours (which turned the owner's truck into an "unknown vehicle"), and listed places like "garage" as objects. So the LLM *proposes* objects and each one is checked against the frame text. A label or attribute that isn't in the description is dropped, and the rule-based parser fills in anything the LLM missed. These cases are covered by `tests/test_llm_grounding.py`.
- **Deterministic fallbacks.** Perception falls back to a vocabulary parser, semantic search to lexical scoring, the agent to an intent router and the summary to a template. Tests run with no model at all.
- **Agent safeguards for small models.** The agent gets a short briefing of the alerts and entities up front. The question is also run through the deterministic query parser first, and the results are handed to the model as evidence. Misnamed tool arguments are mapped back to the right ones. An LLM summary is rejected if it cites a time that isn't in the data or leaves out a HIGH alert.
- **Alerts fire once per visit.** A person loitering for 10 minutes raises one alert, not five. Telemetry alerts fire once per episode and re-arm when the condition clears.

---

## 📁 Project structure

```
drone-security-agent/
├── app.py                  # Streamlit dashboard (entry point)
├── config/
│   ├── rules.yaml          # Alert rules
│   └── zones.yaml          # Property zones, business hours, known vehicles
├── data/
│   ├── scenario_day.json   # Simulated frames + telemetry (06:00 → 05:30 next day)
│   ├── precomputed/        # Results precomputed with Ollama, for the hosted demo
│   └── videos/             # Optional real clips for VLM mode
├── src/
│   ├── simulator.py        # Pipeline + scenario streaming / synthetic data generator
│   ├── ingest.py           # Timestamp parsing (midnight rollover), validation, sync
│   ├── perception.py       # Frame description → structured detections (rules + grounded LLM)
│   ├── vlm_captioner.py    # Real-video mode: frame sampling + captioning
│   ├── context.py          # Entity tracking across frames (visits, dwell time)
│   ├── rules.py            # Rule engine & alert generation
│   ├── indexer.py          # SQLite + Chroma index, query router, CLI
│   ├── agent.py            # LLM agent, tool definitions, fallback agent, summary
│   ├── precompute.py       # Builds data/precomputed/ for DEMO_MODE
│   ├── llm.py              # Ollama client wrapper (availability checks)
│   ├── config.py           # .env settings + YAML loading
│   └── models.py           # Pydantic data models
├── tests/
│   ├── test_detection.py
│   ├── test_alerts.py
│   ├── test_context.py
│   ├── test_indexer.py
│   ├── test_llm_grounding.py
│   ├── test_scale.py
│   └── test_video_captions.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Getting started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running. All models run locally, so you don't need an API key. (Optional: without Ollama everything runs on the rule-based fallbacks.)
- 16 GB RAM. The 3B models run acceptably on CPU; the 7B models are better but much slower without a GPU.

### Pull the local models

```bash
ollama pull qwen2.5:3b          # agent + frame parsing (supports tool calling)
ollama pull nomic-embed-text    # embeddings for semantic search
ollama pull moondream           # vision: captions real video frames
```

> **Have a GPU (8 GB+ VRAM)?** Use `qwen2.5:7b` and `qwen2.5vl:7b` instead for better answers, and update `.env` to match.

### Install

macOS / Linux:
```bash
git clone https://github.com/vaidehi29/drone-security-agent.git
cd drone-security-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then set the model names you pulled
```

Windows (PowerShell):
```powershell
git clone https://github.com/vaidehi29/drone-security-agent.git
cd drone-security-agent
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # then set the model names you pulled
```

Ollama runs in the background after installation. If it isn't running, start it with `ollama serve`.

### Run the dashboard

```bash
streamlit run app.py
```

Click **▶ Run simulation** to stream the scenario. Alerts, logs and indexed frames fill in live. The sidebar shows whether Ollama is connected and lets you choose LLM or rule-based perception.

### Run from the command line

```bash
python -m src.simulator --scenario data/scenario_day.json   # run full pipeline
python -m src.simulator --no-llm                            # rule-based perception only
python -m src.indexer --query-object truck                  # query by object
python -m src.indexer --from 00:00 --to 06:00               # query by time
python -m src.indexer --search "suspicious activity near the fence"
python -m src.indexer --history "blue F150"                 # entity history
python -m src.agent "What objects were seen near the gate?" # ask the agent
python -m src.simulator --generate 10000                    # write a synthetic 10k-frame scenario
```

### Real-video mode (optional)

```bash
python -m src.vlm_captioner --video data/videos/sample.mp4 --fps 1 --zone driveway
```

This samples one frame per second with OpenCV, captions each one with the local VLM (`VLM_MODEL`) and sends the captions through the same pipeline. Captions are cached in `data/cache/`, so each video is only captioned once. The captioned scenario also appears in the dashboard's scenario list.

VLM replies are checked before they are used. A reply that is bounding-box coordinates, a repeated token or too short gets one retry with a simpler prompt. If the retry also fails, the frame is skipped. Bad captions already in the cache are captioned again on the next run.

#### Real-video test results

Four aerial clips were captioned at 1 frame per second with `moondream` and run through the pipeline (`--zone driveway`). Timings are for the first, uncached run on CPU, before the retry prompt was changed.

| Clip | Scene | Frames | Captioning time (CPU, first run) | Output |
|---|---|---|---|---|
| `4765988-uhd_3840_2160_24fps.mp4` (18 s) | Daytime, top-down view of a street with pedestrians, a parking lot and a truck | 19 | 6 min 47 s | Group of people, parked cars (one black, one red), a truck, 12 log lines, 0 alerts |
| `5607777-uhd_3840_2160_30fps.mp4` (14 s) | Dusk, oblique view of a large commercial building and its parking lot | 14 | 3 min 4 s | 1 parked car, 1 log line, 0 alerts |
| `15226084-hd_1920_1080_24fps.mp4` (25 s, 1080p) | Daytime, oblique view of an airport terminal, control tower, runway and a busy car park | 26 | ~7.5 min | Groups of people, coloured cars and trucks (yellow, black, green, white, red, blue), 24 log lines, 0 alerts |
| `9100637-uhd_3840_2160_24fps.mp4` (21 s) | Sunny park with people on a lawn and footpath, a splash pool and a full car park | 21 | ~7.5 min | A group of people sitting or walking, parked cars and a truck, 16 log lines, 0 alerts |

Sample output for the street clip:

```text
[LOG]   12:00:00  Group of people moving around driveway.
[LOG]   12:00:00  Car parked at driveway.
[LOG]   12:00:00  Truck moving around driveway.
[LOG]   12:00:01  Red car spotted at driveway.
[LOG]   12:00:03  Black car parked at driveway.
Summary: At 12:00, a group of people and a black car were detected; no alerts triggered.
```

Running these clips found problems in our code. These are now fixed and covered by `tests/test_video_captions.py`:

| Problem | Before | After |
|---|---|---|
| Negated captions ("There are **no** people, vehicles…") were read as detections | Empty parking lot logged "Group of people parked" ×6 | No detections |
| "parking lot" tagged the nearest object as `parked` | People "parked" | Ignored |
| Plurals ("cars") and "driving" weren't recognised | Most parked cars missed; trucks only "spotted" | Cars detected; truck `moving` |
| VLM replied with bounding boxes or a run of repeated "1, 1, 1…" | Used as captions (5 in the first two clips) | Rejected and captioned again |
| Frames with no stated activity counted as an activity change ("parked → spotted → parked") | 21 log lines for the street clip | 12 (with all fixes applied) |
| The noun "park" counted as `parked` ("walking around a park") | "Group of people parked", "Bird parked" | People `moving`; birds `moving` ("flying") |
| Merging LLM and rule detections paired a "car" with a truck, or a "yellow car" with a generic "cars" | Same car logged twice in one frame ("Yellow car spotted" ×2) | One object per mention |
| The LLM listed one "person" per person in "a group of people" | A group plus a separate person | One group |
| Retry prompts ending "in one sentence" made `moondream` start mid-word | "iced pool area…", "urns and benches…" | New retry prompt; replies starting mid-word are rejected |
| LLM summary invented alerts | "At 12:00, high alert for a group of people" (0 alerts raised) | Rejected; the model is told there were no alerts |
| Dashboard crashed on 29.97 fps timestamps (`12:00:01.010000`) | `ValueError` in the dashboard | Parsed |

The alert count is correct for all four clips: they show public places in daylight or at dusk, and no rule should fire. With these fixes the day scenario still raises the same 5 alerts with LLM perception.

**Known limits of `moondream`.** These come from the model, not the pipeline. It rarely names colours, so vehicles can't be matched to known ones. It reports "birds in the sky" in top-down shots. It describes the full mall parking lot as empty. It switches between calling the same truck "parked" and "driving", and people "sitting" and "walking", which accounts for most of the remaining log lines. On the airport and park clips it adds dogs and packages that aren't there. About one frame in seven (11 of 80) needed the retry prompt. A stronger VLM such as `qwen2.5vl:7b` (the `.env.example` default) should do better but is slower on CPU. The clips themselves are not in the repo (`data/videos/` is git-ignored).

### Performance (CPU only, 16 GB RAM, `qwen2.5:3b`)

| Step | Time |
|---|---|
| Day scenario, rule-based perception (42 frames) | 0.06 s |
| Day scenario, LLM perception (42 frames) | ~2.5 min |
| 10,000 frames, rule-based | ~4 s |
| Agent answer | 15–40 s |

---

## 🧾 Data format

**Frame**
```json
{ "frame_id": 13, "timestamp": "12:00:00", "zone": "garage",
  "description": "Blue Ford F150 parked near garage door." }
```

**Telemetry**
```json
{ "timestamp": "12:00:00", "lat": 18.52049, "lon": 73.85681,
  "altitude_m": 40, "battery_pct": 100, "location": "garage" }
```

Timestamps are wall-clock `HH:MM:SS` strings, placed on a timeline that starts at the scenario's `start_date` and rolls over to the next day at midnight. ISO datetimes also work. Telemetry is matched to the nearest frame within 90 s. A frame with no telemetry that close gets none, rather than a stale reading.

**Detection (perception output)**
```json
{ "frame_id": 13, "objects": [
    { "type": "vehicle", "label": "truck", "color": "blue", "make": "Ford", "model": "F150",
      "zone": "garage", "activity": "parked", "entity_id": "vehicle-3" }
  ], "activity": "parked" }
```

---

## 🚨 Alert rules

Rules live in `config/rules.yaml`, so you can add or change them without touching code. Zones, business hours and known vehicles live in `config/zones.yaml`.

```yaml
- id: night_loitering
  when: { object: person, zone: main_gate, dwell_min_gte: 5, time_between: ["22:00", "05:00"] }
  severity: HIGH
  message: "{name} loitering at {zone_label} ({dwell_min:.0f} min)."
  action: "Dispatch security and trigger floodlight"

- id: perimeter_climb
  when: { object: person, zone: perimeter, activity: climbing }
  severity: HIGH
  action: "Dispatch security and sound siren"

- id: repeat_unknown_vehicle
  when: { object: vehicle, known: false, visits_today_gte: 2 }
  severity: MEDIUM
  action: "Flag plate for review"

- id: restricted_zone_entry
  when: { zone: restricted, after_hours: true }
  severity: HIGH
  action: "Notify owner immediately"

- id: low_battery
  when: { telemetry.battery_pct_lt: 20 }
  severity: MEDIUM
  action: "Return drone to dock"
```

Conditions: `object`, `zone` (a zone name or a zone type such as `restricted` / `perimeter`), `activity`, `known`, `after_hours`, `time_between` (wraps past midnight), and numeric comparisons with `_gte/_gt/_lte/_lt/_eq` on `dwell_min`, `visits_today` and `telemetry.*`.

---

## 🔎 Querying the index

| Query | Example |
|---|---|
| By object | `show all truck events` |
| By time | `frames between 00:00 and 06:00` · `main gate after 22:00` |
| By zone | `everything at main_gate` |
| Semantic | `suspicious activity near the fence` |
| Entity history | `history of blue F150` |
| Alerts | `high alerts` |

You can use all of these from the dashboard search box and the agent chat. Semantic search combines Chroma embedding similarity with keyword scoring. Without the embedding model it uses keyword scoring alone.

---

## 🧪 Tests

```bash
pytest -v
```

The tests force rule-based mode, so they never need Ollama.

| Test | Checks |
|---|---|
| `test_truck_logged_correctly` | Truck frame produces the right log line and index entry |
| `test_midnight_loitering_alert` | Person at gate at 00:01 for 5+ min raises one HIGH alert (across midnight) |
| `test_repeat_vehicle_tracking` | Second F150 entry counts as visit #2, not a new entity |
| `test_no_false_alert_daytime` | Normal daytime activity raises no alerts |
| `test_missing_telemetry` | Telemetry gaps and invalid records are handled without crashing |
| `test_query_by_time_and_object` | Index returns the right frames for each query type |
| `test_scale_10k_frames` | Pipeline handles 10,000 frames within the time budget |
| `test_llm_grounding.py` | Hallucinations recorded from `qwen2.5:3b` are corrected by grounding |
| `test_video_captions.py` | Real `moondream` captions: negations, plurals, "park", LLM merge duplicates, bad VLM replies, log noise, invented alerts in the summary |

Plus tests for repeat unknown vehicles, restricted zones, low-battery episodes, the search router and the fallback agent (46 in total).

---

## 🛠️ Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Dashboard | Streamlit (Altair charts, pydeck map) |
| Model runtime | Ollama (fully local, no API keys, no rate limits) |
| LLM / agent | `qwen2.5:3b` (or `qwen2.5:7b`), with Ollama's native tool calling and JSON-schema output |
| Vision | `moondream` (or `qwen2.5vl:7b`) + OpenCV for frame sampling |
| Embeddings | `nomic-embed-text` via Ollama |
| Structured index | SQLite |
| Semantic index | ChromaDB |
| Data models | Pydantic |
| Testing | pytest |

---

## 📈 Scaling notes

- **Multiple drones:** replace the in-process simulator with a message queue (Kafka / Redis Streams), with one topic per drone.
- **Inference:** move from local Ollama to a GPU inference server (vLLM / TGI) behind an OpenAI-compatible interface. Only `src/llm.py` would need to change.
- **Video cost:** filter at the edge so only frames with motion or change reach the VLM, and batch the captioning calls. Perception already caches results for repeated descriptions.
- **Storage:** move telemetry to a time-series database, frames to object storage and the index to Postgres + pgvector.
- **Alerts:** run the rule engine as a stateless worker, and keep entity state in Redis so it can scale horizontally.

---

## ⚙️ Configuration

`.env`
```
OLLAMA_HOST=http://localhost:11434
LLM_MODEL=qwen2.5:3b
VLM_MODEL=moondream
EMBED_MODEL=nomic-embed-text
DB_PATH=data/index.db
CACHE_DIR=data/cache
DEMO_MODE=false          # true = serve precomputed results (for hosted deployment)
# USE_LLM=auto           # auto | true | false  (auto = use Ollama when reachable)
```

### Deployment note

Free hosts like Streamlit Cloud and Hugging Face Spaces (CPU tier) can't run these models at a usable speed. So the hosted demo runs with `DEMO_MODE=true`:
- The simulation, detections, alerts, index and summary are **precomputed locally** with Ollama (`python -m src.precompute`) and shipped as `data/precomputed/` (`index.db`, `results.json` and `manifest.json`, which records the model and settings used).
- In demo mode the dashboard's **▶ Replay patrol** button streams the precomputed patrol frame by frame.
- The full pipeline runs **locally** with live models, and that's what the walkthrough video shows.
- The agent chat in the hosted demo answers from the precomputed index with the rule-based fallback agent. If an Ollama server is reachable through `OLLAMA_HOST`, it uses the LLM agent instead.

---

## 📄 License

Built as part of the FlytBase Agentic AI Engineer assignment.

# 🛰️ Drone Security Analyst Agent

An AI agent that monitors a fixed property through a docked drone. It takes in drone **telemetry** and **video frames**, recognises objects and activity, keeps context across the whole patrol, raises **real-time security and safety alerts**, and indexes every frame so you can query it by time, object, zone or plain-language question.

> **Live demo:** `<your-deployed-link>`

---

## ✨ Features

| Capability | What it does |
|---|---|
| **Telemetry + video ingest** | Reads simulated frames (text descriptions) and telemetry (time, position, altitude, battery) and syncs them by timestamp. Optional real-video mode captions sampled frames with a VLM. |
| **Object & event detection** | Turns each frame into structured detections: type, colour, make, zone and activity. |
| **Context tracking** | Links detections across frames into entities, so a repeat visit shows up as *"Blue Ford F150, 2nd visit today"* and not as a new vehicle. Also tracks first/last seen and how long something stays. |
| **Rule-based alerts** | Rules are defined in YAML (loitering, restricted zones, after-hours motion, repeat unknown vehicles, low battery). Each alert has a severity and a recommended action. |
| **Frame-by-frame index** | SQLite for structured queries (time, object, zone) plus a vector index for semantic search. |
| **Agent Q&A** | An LLM agent with tools answers follow-up questions such as *"What objects were in the video?"* or *"When did the truck enter?"* |
| **Video summary** | A one-sentence AI summary of the whole patrol. |
| **Dashboard** | Alert feed, event log, frame search, timeline, drone map and an agent chat panel. |

### Sample output

```text
[LOG]   12:00  Blue Ford F150 spotted at garage.
[LOG]   14:32  Blue Ford F150 entered via main gate (visit #2 today).
[ALERT] 00:01  HIGH  Person loitering at main gate (6 min). → Dispatch security / trigger floodlight.
[ALERT] 03:15  MED   Drone battery at 18% during patrol.  → Return to dock.
```

```text
> query --object truck
frame_0012  12:00  garage     blue Ford F150 parked
frame_0047  14:32  main_gate  blue Ford F150 entering
```

---

## 🏗️ Architecture

```
┌────────────────┐    ┌───────────────┐    ┌─────────────────┐    ┌────────────────┐
│   Simulator    │───▶│ Ingest / Sync │───▶│   Perception    │───▶│ Context Store  │
│ frames +       │    │ (align by     │    │ (LLM / VLM →    │    │ (entity        │
│ telemetry      │    │  timestamp)   │    │  structured     │    │  tracking)     │
└────────────────┘    └───────────────┘    │  detections)    │    └───────┬────────┘
                                           └─────────────────┘            │
                                                                          ▼
┌────────────────┐    ┌──────────────────────────────┐          ┌────────────────┐
│   Dashboard    │◀───│  Agent (LLM + tools)         │◀─────────│  Rule Engine   │──▶ Alerts
│  (Streamlit)   │    │  query_frames, get_alerts,   │          │  (YAML rules)  │
└────────────────┘    │  get_entity_history, summary │          └────────────────┘
                      └──────────────┬───────────────┘
                                     ▼
                      ┌──────────────────────────────┐
                      │ Frame Index                  │
                      │ SQLite (structured) +        │
                      │ Chroma (semantic)            │
                      └──────────────────────────────┘
```

---

## 📁 Project structure

```
drone-security-agent/
├── app.py                  # Streamlit dashboard (entry point)
├── config/
│   ├── rules.yaml          # Alert rules
│   └── zones.yaml          # Property zones & restricted areas
├── data/
│   ├── scenario_day.json   # Simulated frames + telemetry
│   └── videos/             # Optional real clips for VLM mode
├── src/
│   ├── simulator.py        # Generates/streams frames & telemetry
│   ├── ingest.py           # Timestamp sync, validation
│   ├── perception.py       # Frame description → structured detections
│   ├── vlm_captioner.py    # Real-video mode: frame sampling + captioning
│   ├── context.py          # Entity tracking across frames
│   ├── rules.py            # Rule engine & alert generation
│   ├── indexer.py          # SQLite + vector index
│   ├── agent.py            # LLM agent + tool definitions
│   └── models.py           # Pydantic data models
├── tests/
│   ├── test_detection.py
│   ├── test_alerts.py
│   ├── test_context.py
│   ├── test_indexer.py
│   └── test_scale.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Getting started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running. All models run locally, so you don't need an API key.
- 16 GB RAM is recommended for the 7B models. A GPU with 8 GB+ VRAM makes them much faster, but they also run on CPU.

### Pull the local models

```bash
ollama pull qwen2.5:7b          # agent + frame parsing (supports tool calling)
ollama pull qwen2.5vl:7b        # vision: captions real video frames
ollama pull nomic-embed-text    # embeddings for semantic search
```

> **Low-spec machine?** Use `qwen2.5:3b` and `moondream` instead, and update `.env` to match.

### Install

```bash
git clone <repo-url>
cd drone-security-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama serve                    # if not already running
```

### Run the dashboard

```bash
streamlit run app.py
```

Click **Run simulation** to stream the scenario. Alerts, logs and indexed frames fill in live.

### Run from the command line

```bash
python -m src.simulator --scenario data/scenario_day.json   # run full pipeline
python -m src.indexer --query-object truck                  # query by object
python -m src.indexer --from 00:00 --to 06:00               # query by time
python -m src.agent "What objects were seen near the gate?" # ask the agent
```

### Real-video mode (optional)

```bash
python -m src.vlm_captioner --video data/videos/sample.mp4 --fps 1
```

This samples one frame per second with OpenCV, captions each one with the local VLM (`qwen2.5vl:7b`) and sends the captions through the same pipeline. Captions are cached in `data/cache/`, so each video is only captioned once.

---

## 🧾 Data format

**Frame**
```json
{ "frame_id": 12, "timestamp": "12:00:00", "zone": "garage",
  "description": "Blue Ford F150 parked near garage door" }
```

**Telemetry**
```json
{ "timestamp": "12:00:00", "lat": 18.5204, "lon": 73.8567,
  "altitude_m": 40, "battery_pct": 76, "location": "garage" }
```

**Detection (perception output)**
```json
{ "frame_id": 12, "objects": [
    { "type": "vehicle", "color": "blue", "make": "Ford", "model": "F150", "zone": "garage" }
  ], "activity": "parked" }
```

---

## 🚨 Alert rules

Rules live in `config/rules.yaml`, so you can add or change them without touching code:

```yaml
- id: night_loitering
  when: { object: person, zone: main_gate, dwell_min_gte: 5, time_between: ["22:00", "05:00"] }
  severity: HIGH
  action: "Dispatch security and trigger floodlight"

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

---

## 🔎 Querying the index

| Query | Example |
|---|---|
| By object | `show all truck events` |
| By time | `frames between 00:00 and 06:00` |
| By zone | `everything at main_gate` |
| Semantic | `suspicious activity near the fence` |
| Entity history | `history of blue F150` |

You can use all of these from the dashboard search box and the agent chat.

---

## 🧪 Tests

```bash
pytest -v
```

| Test | Checks |
|---|---|
| `test_truck_logged_correctly` | Truck frame produces the right log line and index entry |
| `test_midnight_loitering_alert` | Person at gate at 00:01 for 5+ min raises a HIGH alert |
| `test_repeat_vehicle_tracking` | Second F150 entry counts as visit #2, not a new entity |
| `test_no_false_alert_daytime` | Normal daytime activity raises no alerts |
| `test_missing_telemetry` | Telemetry gaps are handled without crashing |
| `test_query_by_time_and_object` | Index returns the right frames for each query type |
| `test_scale_10k_frames` | Pipeline handles 10,000 frames within the time budget |

---

## 🛠️ Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Dashboard | Streamlit |
| Model runtime | Ollama (fully local, no API keys, no rate limits) |
| LLM / agent | `qwen2.5:7b`, with Ollama's native tool calling |
| Vision | `qwen2.5vl:7b` (fallback: `moondream`) + OpenCV for frame sampling |
| Embeddings | `nomic-embed-text` via Ollama |
| Structured index | SQLite |
| Semantic index | ChromaDB |
| Data models | Pydantic |
| Testing | pytest |

---

## 📈 Scaling notes

- **Multiple drones:** replace the in-process simulator with a message queue (Kafka / Redis Streams), with one topic per drone.
- **Inference:** move from local Ollama to a GPU inference server (vLLM / TGI) behind the same OpenAI-compatible interface, with no changes to the code.
- **Video cost:** filter at the edge so only frames with motion or change reach the VLM, and batch the captioning calls.
- **Storage:** move telemetry to a time-series database, frames to object storage and the index to Postgres + pgvector.
- **Alerts:** run the rule engine as a stateless worker, and keep entity state in Redis so it can scale horizontally.

---

## ⚙️ Configuration

`.env`
```
OLLAMA_HOST=http://localhost:11434
LLM_MODEL=qwen2.5:7b
VLM_MODEL=qwen2.5vl:7b
EMBED_MODEL=nomic-embed-text
DB_PATH=data/index.db
CACHE_DIR=data/cache
DEMO_MODE=false          # true = serve precomputed results (for hosted deployment)
```

### Deployment note

Free hosts like Streamlit Cloud and Hugging Face Spaces (CPU tier) can't run 7B models at a usable speed. So the hosted demo runs with `DEMO_MODE=true`:
- The simulation, detections, alerts, index and summary are **precomputed locally** with Ollama and shipped as `data/precomputed/`.
- The full pipeline runs **locally** with live models, and that's what the walkthrough video shows.
- The agent chat in the hosted demo answers from the precomputed index. If Ollama isn't reachable, it can optionally fall back to a small model.

---

## 📄 License

Built as part of the FlytBase Agentic AI Engineer assignment.

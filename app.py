"""Streamlit dashboard for the Drone Security Analyst Agent.

    streamlit run app.py
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from src import llm
from src.agent import SecurityAgent
from src.config import ROOT, get_settings, zones_config
from src.indexer import FrameIndex
from src.ingest import load_scenario
from src.simulator import Pipeline

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")
# Purple theme (colours in .streamlit/config.toml). Info and success boxes have fixed
# blue / green colours that the theme can't change, so tint them purple here.
# Error and warning boxes keep red / amber: they mark HIGH and MEDIUM alerts.
st.markdown("""<style>
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
    background-color: #E6DBFF; color: #4C1D95; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
    background-color: #EDE4FF; color: #3B0764; border-left: 4px solid #7C3AED; }
</style>""", unsafe_allow_html=True)

SETTINGS = get_settings()
ZONES = zones_config()["zones"]
SEV_COLOR = {"HIGH": "#d64545", "MEDIUM": "#e0a030", "LOW": "#a78bfa"}
TYPE_COLOR = {"person": "#d64545", "vehicle": "#7c3aed", "animal": "#3aa76d", "package": "#14b8a6",
              "clear": "#b0b0b0"}


def db_path() -> Path:
    if SETTINGS.demo_mode and (SETTINGS.precomputed_dir / "index.db").exists():
        return SETTINGS.precomputed_dir / "index.db"
    return SETTINGS.db_path


@st.cache_resource(show_spinner=False)
def get_index(path: str, run_id: int) -> FrameIndex:  # run_id busts the cache after each run
    return FrameIndex(path)


def scenarios() -> dict[str, Path]:
    found = {p.stem: p for p in sorted((ROOT / "data").glob("scenario*.json"))}
    if SETTINGS.cache_dir.exists():
        found.update({p.stem: p for p in sorted(SETTINGS.cache_dir.glob("scenario_*.json"))})
    return found


if "run_id" not in st.session_state:
    st.session_state.run_id = 0
    st.session_state.chat = []

# ---------------------------------------------------------------- sidebar
ollama_up = llm.available()
with st.sidebar:
    st.title("🛰️ Drone Security")
    st.caption(f"Ollama: {'🟢 connected' if ollama_up else '🔴 offline (rule-based fallback)'}")
    if ollama_up:
        models = llm.installed_models()
        for role, m in (("LLM", SETTINGS.llm_model), ("Embeddings", SETTINGS.embed_model)):
            st.caption(f"{role}: `{m}` {'✅' if m in models else '⚠️ not pulled'}")
    if SETTINGS.demo_mode:
        st.info("Demo mode: replaying a patrol precomputed locally with Ollama "
                "(see data/precomputed/manifest.json). The agent chat uses the rule-based fallback "
                "unless an Ollama server is reachable.")
        speed = st.slider("Stream delay (s/frame)", 0.0, 1.0, 0.15, 0.05)
        replay_clicked = st.button("▶ Replay patrol", type="primary", width="stretch")
        run_clicked = False
    else:
        found = scenarios()
        choice = st.selectbox("Scenario", list(found), index=list(found).index("scenario_day")
                              if "scenario_day" in found else 0)
        perception = st.radio("Perception", ["Auto", "LLM", "Rules"], horizontal=True,
                              help="Auto uses the local LLM when Ollama is up, otherwise the rule-based parser.")
        speed = st.slider("Stream delay (s/frame)", 0.0, 1.0, 0.15, 0.05)
        run_clicked = st.button("▶ Run simulation", type="primary", width="stretch")
        replay_clicked = False


def stream_panel(title: str):
    st.subheader(title)
    progress = st.progress(0.0)
    c1, c2 = st.columns([1, 1])
    return progress, c1.empty(), c1.container(height=260), c2.container(height=320)


# ---------------------------------------------------------------- replay (demo mode)
if replay_clicked:
    ridx = get_index(str(db_path()), st.session_state.run_id)
    frames_all = ridx.all_frames()
    logs_by, alerts_by = {}, {}
    for e in ridx.logs():
        logs_by.setdefault(e["frame_id"], []).append(e)
    for a in ridx.alerts():
        alerts_by.setdefault(a["frame_id"], []).append(a)
    progress, frame_box, log_box, alert_box = stream_panel(
        f"Replaying {ridx.get_meta('scenario', 'patrol')} — {len(frames_all)} frames "
        f"(perception: {ridx.get_meta('parser', '?')})")
    for i, f in enumerate(frames_all, start=1):
        progress.progress(i / len(frames_all), text=f"frame {f['frame_id']} · {f['clock'][:5]} · {f['zone']}")
        batt = f"{f['battery_pct']:.0f}%" if f["battery_pct"] is not None else "— (telemetry gap)"
        frame_box.markdown(f"**{f['clock']}** · `{f['zone']}` · 🔋 {batt}  \n_{f['description']}_")
        for e in logs_by.get(f["frame_id"], []):
            log_box.text(f"[LOG]   {e['clock']}  {e['message']}")
        for a in alerts_by.get(f["frame_id"], []):
            alert_box.error(f"**{a['clock']} {a['severity']}** — {a['message']}  \n→ {a['action']}")
        if speed:
            time.sleep(speed)
    st.divider()

# ---------------------------------------------------------------- live run
if run_clicked:
    use_llm = {"Auto": None, "LLM": True, "Rules": False}[perception]
    if use_llm and not llm.available(SETTINGS.llm_model):
        st.warning(f"`{SETTINGS.llm_model}` isn't available in Ollama; using rule-based perception.")
        use_llm = False
    get_index.clear()
    scenario = load_scenario(found[choice])
    pipe = Pipeline(db_path=db_path(), use_llm=use_llm)
    progress, frame_box, log_box, alert_box = stream_panel(
        f"Streaming {scenario.name} — {len(scenario.frames)} frames (perception: {pipe.parser.name})")
    n = len(scenario.frames)
    for i, pf in enumerate(pipe.iter_run(scenario), start=1):
        progress.progress(i / n, text=f"frame {pf.frame.frame_id} · {pf.frame.timestamp:%H:%M} · {pf.frame.zone}")
        batt = f"{pf.telemetry.battery_pct:.0f}%" if pf.telemetry else "— (telemetry gap)"
        frame_box.markdown(f"**{pf.frame.timestamp:%H:%M:%S}** · `{pf.frame.zone}` · 🔋 {batt}  \n"
                           f"_{pf.frame.description}_")
        for e in pf.logs:
            log_box.text(e.line())
        for a in pf.alerts:
            alert_box.error(f"**{a.timestamp:%H:%M} {a.severity}** — {a.message}  \n→ {a.action}")
        if speed:
            time.sleep(speed)
    with st.spinner("Indexing and summarising…"):
        pipe.finish(scenario)
    st.session_state.run_id += 1
    st.session_state.chat = []
    st.rerun()

# ---------------------------------------------------------------- results
idx = get_index(str(db_path()), st.session_state.run_id)
stats = idx.stats()

st.title("Drone Security Analyst Agent")
if not stats["frames"]:
    st.info("No patrol indexed yet. Pick a scenario and click **▶ Run simulation** in the sidebar.")
    st.stop()

summary = idx.get_meta("summary", "")
if summary:
    st.success(f"**Patrol summary:** {summary}")

sev = stats["alerts_by_severity"]
m = st.columns(6)
m[0].metric("Frames", stats["frames"])
m[1].metric("Entities", len(stats["entities"]))
m[2].metric("HIGH alerts", sev.get("HIGH", 0))
m[3].metric("MEDIUM alerts", sev.get("MEDIUM", 0))
m[4].metric("Min battery", f"{stats['min_battery']:.0f}%" if stats["min_battery"] is not None else "—")
m[5].metric("Perception", idx.get_meta("parser", "?"))
skipped = idx.get_meta("skipped", [])
if skipped:
    st.caption(f"⚠️ {len(skipped)} invalid input record(s) skipped: " + "; ".join(skipped[:3]))

tabs = st.tabs(["🚨 Alerts", "📜 Event log", "🔎 Search", "🕒 Timeline", "🗺️ Map", "🧭 Entities", "💬 Agent"])

with tabs[0]:
    alerts = idx.alerts()
    if not alerts:
        st.write("No alerts raised.")
    for a in alerts:
        box = st.error if a["severity"] == "HIGH" else st.warning if a["severity"] == "MEDIUM" else st.info
        box(f"**{a['clock']} · {a['severity']} · {a['rule_id']}** — {a['message']}  \n"
            f"→ _{a['action']}_  ·  frame_{a['frame_id']:04d}")

with tabs[1]:
    logs = idx.logs()
    alert_rows = [{"time": a["clock"], "kind": "ALERT", "message": f"{a['severity']}: {a['message']}",
                   "ts": a["ts"]} for a in idx.alerts()]
    log_rows = [{"time": e["clock"], "kind": "LOG", "message": e["message"], "ts": e["ts"]} for e in logs]
    df = pd.DataFrame(sorted(log_rows + alert_rows, key=lambda r: r["ts"])).drop(columns="ts")
    st.dataframe(df, width="stretch", hide_index=True, height=520)

with tabs[2]:
    st.caption("Try: `show all truck events` · `frames between 00:00 and 06:00` · `everything at main_gate` · "
               "`suspicious activity near the fence` · `history of blue F150`")
    q = st.text_input("Search the frame index", placeholder="e.g. person at main gate after 22:00")
    if q:
        res = idx.search(q)
        st.caption(f"Interpreted as: **{res['kind']}** — {res['explain']} · {len(res['rows'])} result(s)")
        if res["kind"] == "entity":
            for e in res["rows"]:
                st.markdown(f"**{e['name']}** (`{e['entity_id']}`, {'known' if e['known'] else 'unknown'}) — "
                            f"{e['visit_count']} visit(s)")
                for v in e["visits"]:
                    st.write(f"• visit #{v['number']}: {v['start'][11:16]}–{v['end'][11:16]} · "
                             f"{' → '.join(v['zones'])}")
        elif res["kind"] == "alerts":
            st.dataframe(pd.DataFrame(res["rows"])[["clock", "severity", "message", "action"]],
                         width="stretch", hide_index=True)
        elif res["rows"]:
            rows = [{"frame": f"frame_{r['frame_id']:04d}", "time": r["clock"][:5], "zone": r["zone"],
                     "description": r["description"],
                     "objects": ", ".join(o["label"] for o in r["objects"]),
                     **({"score": r["score"]} if "score" in r else {})} for r in res["rows"]]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

frames = pd.DataFrame(idx.all_frames())
frames["ts"] = pd.to_datetime(frames["ts"], format="ISO8601")

with tabs[3]:
    objs = pd.DataFrame([{"ts": r["ts"], "zone": r["zone"], "description": r["description"],
                          "type": (r["objects"][0]["type"] if r["objects"] else "clear")}
                         for r in idx.query_frames()])
    objs["ts"] = pd.to_datetime(objs["ts"], format="ISO8601")
    al = pd.DataFrame(idx.alerts())
    base = alt.Chart(objs).mark_circle(size=110, opacity=0.85).encode(
        x=alt.X("ts:T", title="time"), y=alt.Y("zone:N", title=None),
        color=alt.Color("type:N", scale=alt.Scale(domain=list(TYPE_COLOR), range=list(TYPE_COLOR.values()))),
        tooltip=[alt.Tooltip("ts:T", format="%H:%M"), "zone", "description"])
    layers = [base]
    if not al.empty:
        al["ts"] = pd.to_datetime(al["ts"], format="ISO8601")
        layers.append(alt.Chart(al).mark_rule(strokeDash=[4, 3]).encode(
            x="ts:T", color=alt.Color("severity:N", scale=alt.Scale(domain=list(SEV_COLOR),
                                                                    range=list(SEV_COLOR.values()))),
            tooltip=[alt.Tooltip("ts:T", format="%H:%M"), "severity", "message"]))
    st.altair_chart(alt.layer(*layers).properties(height=360).interactive(), width="stretch")
    batt = frames.dropna(subset=["battery_pct"])
    if not batt.empty:
        st.caption("Drone battery")
        st.altair_chart(alt.Chart(batt).mark_line(point=True).encode(
            x=alt.X("ts:T", title="time"), y=alt.Y("battery_pct:Q", title="battery %",
                                                   scale=alt.Scale(domain=[0, 100])),
            tooltip=[alt.Tooltip("ts:T", format="%H:%M"), "battery_pct"]).properties(height=180),
            width="stretch")

with tabs[4]:
    path = frames.dropna(subset=["lat", "lon"])
    zone_df = pd.DataFrame([{"zone": z.get("label", k), "lat": z["lat"], "lon": z["lon"],
                             "restricted": z.get("type") == "restricted"} for k, z in ZONES.items()])
    zone_df["color"] = zone_df["restricted"].map(lambda r: [214, 69, 69, 200] if r else [124, 58, 237, 160])
    alert_frames = {a["frame_id"] for a in idx.alerts()}
    pts = path.assign(alert=path["frame_id"].isin(alert_frames))
    pts["color"] = pts["alert"].map(lambda a: [230, 60, 60, 230] if a else [40, 40, 40, 140])
    pts["clock"] = pts["ts"].dt.strftime("%H:%M")
    layers = [
        pdk.Layer("PathLayer", data=[{"path": path[["lon", "lat"]].values.tolist()}], get_path="path",
                  get_color=[124, 58, 237, 110], width_min_pixels=2),
        pdk.Layer("ScatterplotLayer", data=zone_df, get_position=["lon", "lat"], get_fill_color="color",
                  get_radius=6, pickable=True),
        pdk.Layer("TextLayer", data=zone_df, get_position=["lon", "lat"], get_text="zone", get_size=13,
                  get_pixel_offset=[0, -16]),
        pdk.Layer("ScatterplotLayer", data=pts, get_position=["lon", "lat"], get_fill_color="color",
                  get_radius=2.5, pickable=True),
    ]
    centre = zones_config()["property"]["dock"]
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(
        latitude=centre["lat"], longitude=centre["lon"], zoom=18.3, pitch=0),
        tooltip={"text": "{zone}{clock} {description}"}))
    st.caption("Blue: zones · red zone: restricted · dots: drone positions (red = alert raised there)")

with tabs[5]:
    ents = idx.entities()
    st.dataframe(pd.DataFrame([{
        "entity": e["entity_id"], "name": e["name"], "type": e["type"], "known": bool(e["known"]),
        "visits": e["visit_count"], "first seen": e["first_seen"][11:16], "last seen": e["last_seen"][11:16],
        "path": " | ".join(" → ".join(v["zones"]) for v in e["visits"])} for e in ents]),
        width="stretch", hide_index=True)

with tabs[6]:
    agent = SecurityAgent(idx)
    st.caption(f"Agent mode: **{'LLM + tools (' + SETTINGS.llm_model + ')' if agent.mode == 'llm' else 'rule-based fallback'}**"
               " · Try: *What objects were in the video?* · *When did the truck enter?* · "
               "*Anything suspicious at night?*")
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    if prompt := st.chat_input("Ask about the patrol"):
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                answer = agent.ask(prompt, history=st.session_state.chat[:-1])
            st.markdown(answer)
            if agent.last_trace:
                with st.expander("tool calls"):
                    st.json(agent.last_trace)
        st.session_state.chat.append({"role": "assistant", "content": answer})

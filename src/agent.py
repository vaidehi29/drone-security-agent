"""Security-analyst agent: a local LLM (Ollama tool calling) over the frame index.

Tools: query_frames, semantic_search, get_alerts, get_entity_history, get_patrol_stats.
Without Ollama the agent still answers: `FallbackAgent` routes the question to the
same tools with simple intent rules and formats the results.

CLI:
    python -m src.agent "What objects were seen near the gate?"
"""
from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
from typing import Any, Callable, Optional

from . import llm
from .indexer import FrameIndex
from .perception import detect_activity

log = logging.getLogger(__name__)

MAX_ROWS = 25


# ---------------------------------------------------------------- tools
def _compact_frame(r: dict) -> dict:
    return {"frame_id": r["frame_id"], "time": r["clock"][:5], "zone": r["zone"],
            "description": r["description"],
            "objects": [{k: o[k] for k in ("entity_id", "type", "label", "color", "make", "model", "activity")
                         if o.get(k)} for o in r.get("objects", [])],
            **({"battery_pct": r["battery_pct"]} if r.get("battery_pct") is not None else {})}


class Tools:
    def __init__(self, index: FrameIndex):
        self.index = index

    def query_frames(self, object: Optional[str] = None, zone: Optional[str] = None,
                     time_from: Optional[str] = None, time_to: Optional[str] = None) -> dict:
        rows = self.index.query_frames(object=object or None, zone=zone or None,
                                       time_from=time_from or None, time_to=time_to or None)
        return {"count": len(rows), "frames": [_compact_frame(r) for r in rows[:MAX_ROWS]],
                "truncated": len(rows) > MAX_ROWS}

    def semantic_search(self, query: str, k: int = 6) -> dict:
        rows = self.index.semantic(query, k=int(k))
        return {"backend": self.index.semantic_backend,
                "frames": [{**_compact_frame(r), "score": r.get("score")} for r in rows]}

    def get_alerts(self, severity: Optional[str] = None) -> dict:
        rows = self.index.alerts(severity or None)
        return {"count": len(rows), "alerts": [
            {k: a[k] for k in ("clock", "severity", "message", "action", "zone", "entity_id", "frame_id")}
            for a in rows]}

    def get_entity_history(self, query: str) -> dict:
        out = []
        for e in self.index.entity_history(query)[:5]:
            out.append({"entity_id": e["entity_id"], "name": e["name"], "known": bool(e["known"]),
                        "visits": [{"number": v["number"], "start": v["start"][11:16],
                                    "end": v["end"][11:16], "zones": v["zones"]} for v in e["visits"]],
                        "sightings": [_compact_frame(s) for s in e["sightings"][:15]],
                        "alerts": [a["message"] for a in e["alerts"]]})
        return {"matches": out}

    def get_patrol_stats(self) -> dict:
        s = self.index.stats()
        s.pop("alerts", None)
        return s

    def call(self, name: str, args: dict) -> Any:
        fn: Optional[Callable] = getattr(self, name, None) if name in TOOL_NAMES else None
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**{k: v for k, v in (args or {}).items() if v not in (None, "")})
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}


TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "query_frames",
        "description": "Structured search of indexed frames by object, zone and/or time-of-day window. "
                       "Use for questions like 'show truck events', 'what happened at the main gate', "
                       "'frames between 00:00 and 06:00'.",
        "parameters": {"type": "object", "properties": {
            "object": {"type": "string", "description": "object words, e.g. 'truck', 'person', 'blue F150', 'van'"},
            "zone": {"type": "string", "description": "zone name: main_gate, driveway, garage, porch, front_yard, "
                                                     "backyard, fence_north, fence_south, tool_shed, or a zone type "
                                                     "(restricted, perimeter)"},
            "time_from": {"type": "string", "description": "HH:MM start of window"},
            "time_to": {"type": "string", "description": "HH:MM end of window (may wrap past midnight)"}}}}},
    {"type": "function", "function": {
        "name": "semantic_search",
        "description": "Free-text similarity search over frame descriptions, for vague questions like "
                       "'suspicious activity near the fence'.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_alerts",
        "description": "List security/safety alerts raised during the patrol.",
        "parameters": {"type": "object", "properties": {
            "severity": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW"]}}}}},
    {"type": "function", "function": {
        "name": "get_entity_history",
        "description": "History of a tracked entity (visits, sightings, alerts), e.g. 'blue F150', "
                       "'white van', 'person in dark hoodie'.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_patrol_stats",
        "description": "Overview of the whole patrol: frame count, time span, tracked entities, "
                       "alert counts, battery. Use for 'what objects were in the video?'.",
        "parameters": {"type": "object", "properties": {}}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOL_SPECS}

SYSTEM_PROMPT = """You are a security analyst for a property patrolled by a docked drone.
Answer questions about the patrol ONLY from tool results - never invent frames, times or objects.
Call tools to look things up (several if needed), then answer concisely:
- cite times (HH:MM) and frame ids like frame_0012 for the evidence you used
- mention relevant alerts and repeat visits
- if the tools return nothing relevant, say so plainly."""


# ---------------------------------------------------------------- agents
class SecurityAgent:
    def __init__(self, index: Optional[FrameIndex] = None, use_llm: Optional[bool] = None,
                 max_steps: int = 5):
        self.index = index or FrameIndex()
        self.tools = Tools(self.index)
        self.use_llm = llm.llm_enabled(use_llm)
        self.max_steps = max_steps
        self.fallback = FallbackAgent(self.tools)
        self.last_trace: list[dict] = []

    @property
    def mode(self) -> str:
        return "llm" if self.use_llm else "rules"

    def ask(self, question: str, history: Optional[list[dict]] = None) -> str:
        self.last_trace = []
        if not self.use_llm:
            answer, self.last_trace = self.fallback.answer(question)
            return answer
        try:
            return self._ask_llm(question, history or [])
        except Exception as exc:
            log.warning("LLM agent failed (%s); using fallback", exc)
            answer, self.last_trace = self.fallback.answer(question)
            return answer

    def _ask_llm(self, question: str, history: list[dict]) -> str:
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [m for m in history[-6:] if m.get("role") in {"user", "assistant"}]
        messages.append({"role": "user", "content": question})
        for _ in range(self.max_steps):
            msg = llm.chat(messages, tools=TOOL_SPECS)
            calls = msg.get("tool_calls") or []
            if not calls:
                return (msg.get("content") or "").strip() or "I couldn't find an answer in the patrol data."
            messages.append({"role": "assistant", "content": msg.get("content") or "",
                             "tool_calls": [c if isinstance(c, dict) else c.model_dump() for c in calls]})
            for c in calls:
                name, args = c["function"]["name"], c["function"].get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                result = self.tools.call(name, args)
                self.last_trace.append({"tool": name, "args": args})
                messages.append({"role": "tool", "content": json.dumps(result, default=str)[:12000],
                                 "tool_name": name})
        messages.append({"role": "user", "content": "Answer now using the tool results above."})
        return (llm.chat(messages).get("content") or "").strip()


class FallbackAgent:
    """Deterministic intent router used when no LLM is available."""

    def __init__(self, tools: Tools):
        self.tools = tools

    def answer(self, question: str) -> tuple[str, list[dict]]:
        q = question.lower()
        idx = self.tools.index
        if re.search(r"\b(summary|summari[sz]e|overview|what happened)\b", q) and "at" not in q.split():
            return idx.get_meta("summary") or summarize_patrol(idx, use_llm=False), [{"tool": "summary"}]
        if re.search(r"what (objects|things)|which objects|objects (were|in)|what did .* see", q):
            stats = self.tools.get_patrol_stats()
            ents = stats["entities"]
            if not ents:
                return "No objects were detected.", [{"tool": "get_patrol_stats"}]
            lines = [f"{len(ents)} distinct entities were tracked across {stats['frames']} frames:"]
            for e in ents:
                visits = f", {e['visit_count']} visits" if e["visit_count"] > 1 else ""
                known = " (known)" if e["known"] else ""
                lines.append(f"- {e['name']}{known} [{e['type']}{visits}]")
            return "\n".join(lines), [{"tool": "get_patrol_stats"}]

        res = idx.search(question)
        trace = [{"tool": "search", "args": {"query": question}, "routed": res["kind"]}]
        rows = res["rows"]
        if res["kind"] == "alerts":
            if not rows:
                return "No alerts were raised.", trace
            return "\n".join([f"{len(rows)} alert(s):"] + [
                f"- {a['clock']} {a['severity']}: {a['message']} → {a['action']}" for a in rows]), trace
        if res["kind"] == "entity":
            if not rows:
                return "I couldn't find a tracked entity matching that.", trace
            out = []
            for e in rows[:3]:
                out.append(f"{e['name']} ({e['entity_id']}, {'known' if e['known'] else 'unknown'}) — "
                           f"{e['visit_count']} visit(s):")
                for v in e["visits"]:
                    out.append(f"- visit #{v['number']}: {v['start'][11:16]}–{v['end'][11:16]} "
                               f"({' → '.join(v['zones'])})")
                for a in e["alerts"]:
                    out.append(f"- alert at {a['clock']}: {a['message']}")
            return "\n".join(out), trace
        if not rows:
            return f"No matching frames ({res['explain']}).", trace
        # "when did the truck enter?" -> keep only frames where that activity happened
        verb = detect_activity(q)
        if res["kind"] == "frames" and verb in {"entering", "leaving", "parked", "climbing", "delivering",
                                                "loitering", "running", "tampering"}:
            narrowed = [r for r in rows if any(o.get("activity") == verb for o in r["objects"])]
            if narrowed:
                rows = narrowed
                res["explain"] += f", activity={verb}"
        head = f"{len(rows)} matching frame(s) — {res['explain']}:"
        when = re.search(r"\bwhen\b", q)
        lines = [head] + [f"- {r['clock'][:5]} frame_{r['frame_id']:04d} @ {r['zone']}: {r['description']}"
                          for r in rows[:12]]
        if when and rows:
            lines.insert(1, f"First at {rows[0]['clock'][:5]} (frame_{rows[0]['frame_id']:04d}).")
        return "\n".join(lines), trace


# ---------------------------------------------------------------- summary
def _template_summary(stats: dict) -> str:
    if not stats["frames"]:
        return "No frames were processed."
    start = datetime.fromisoformat(stats["start"]).strftime("%H:%M")
    end = datetime.fromisoformat(stats["end"]).strftime("%H:%M")
    by_type = stats["objects_by_type"]
    parts = [f"{n} {t}{'s' if n != 1 else ''}" for t, n in sorted(by_type.items(), key=lambda kv: -kv[1])
             if t in {"vehicle", "person", "animal", "package"}]
    sev = stats["alerts_by_severity"]
    n_alerts = sum(sev.values())
    alert_txt = "no alerts were raised" if not n_alerts else (
        f"{n_alerts} alert{'s' if n_alerts != 1 else ''} were raised"
        + (f" ({', '.join(f'{v} {k}' for k, v in sev.items())})" if sev else ""))
    key = next((a for a in stats["alerts"] if a["severity"] == "HIGH"), None)
    key_txt = f", the most serious being {key['message'][0].lower() + key['message'][1:-1]} at {key['clock']}" if key else ""
    return (f"The {start}–{end} patrol covered {stats['frames']} frames with "
            f"{', '.join(parts) or 'no objects'} tracked, and {alert_txt}{key_txt}.")


def summarize_patrol(index: FrameIndex, use_llm: Optional[bool] = None) -> str:
    stats = index.stats()
    fallback = _template_summary(stats)
    if not llm.llm_enabled(use_llm):
        return fallback
    try:
        payload = {k: stats[k] for k in ("frames", "start", "end", "objects_by_type", "alerts_by_severity",
                                         "alerts", "min_battery")}
        payload["entities"] = [f"{e['name']} ({e['visit_count']} visits{', known' if e['known'] else ''})"
                               for e in stats["entities"]]
        msg = llm.chat([
            {"role": "system", "content": "Summarise a drone security patrol in ONE sentence (max 40 words) "
                                          "for a property owner. Mention the most important security events "
                                          "with times. Use only the data given."},
            {"role": "user", "content": json.dumps(payload, default=str)}], temperature=0.2)
        text = (msg.get("content") or "").strip().strip('"')
        return text or fallback
    except Exception as exc:
        log.warning("LLM summary failed (%s); using template", exc)
        return fallback


def main(argv: Optional[list[str]] = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Ask the security agent about the last patrol")
    p.add_argument("question", nargs="+")
    p.add_argument("--db", default=None)
    p.add_argument("--no-llm", action="store_true")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING)
    agent = SecurityAgent(FrameIndex(args.db), use_llm=False if args.no_llm else None)
    print(f"[agent mode: {agent.mode}]")
    print(agent.ask(" ".join(args.question)))


if __name__ == "__main__":
    main()

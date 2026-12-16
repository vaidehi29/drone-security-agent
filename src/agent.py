"""Security-analyst agent: a local LLM (Ollama tool calling) over the frame index.

Tools: query_frames, semantic_search, get_alerts, get_entity_history, get_patrol_stats.
Without Ollama the agent still answers: `FallbackAgent` routes the question to the
same tools with simple intent rules and formats the results.

CLI:
    python -m src.agent "What objects were seen near the gate?"
"""
from __future__ import annotations

import inspect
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
        args = {k: v for k, v in (args or {}).items() if v not in (None, "", [], {})}
        # small models often misname arguments ("object" for "query"); map them back
        params = list(inspect.signature(fn).parameters)
        for key in list(args):
            if key not in params:
                target = _ARG_ALIASES.get(key)
                value = args.pop(key)
                if target in params and target not in args:
                    args[target] = value
                elif len(params) and params[0] not in args and isinstance(value, str):
                    args[params[0]] = value
        try:
            return fn(**args)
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
_ARG_ALIASES = {"object_type": "object", "type": "object", "label": "object", "entity": "query",
                "name": "query", "text": "query", "q": "query", "description": "query",
                "location": "zone", "area": "zone", "start": "time_from", "end": "time_to",
                "from": "time_from", "to": "time_to", "start_time": "time_from", "end_time": "time_to",
                "level": "severity"}
TOOL_NAMES = {t["function"]["name"] for t in TOOL_SPECS}

SYSTEM_PROMPT = """You are a security analyst for a property patrolled by a docked drone.
Answer questions about the patrol ONLY from tool results - never invent frames, times or objects.
Call tools to look things up (several if needed), then answer concisely:
- cite times (HH:MM) and frame ids like frame_0012 for the evidence you used
- mention relevant alerts and repeat visits
- each alert carries a RECOMMENDED action; never claim it was carried out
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

    def _briefing(self) -> str:
        """Compact patrol facts given up front, so a small model starts from the alerts."""
        stats = self.index.stats()
        if not stats["frames"]:
            return "No patrol has been indexed yet."
        lines = [f"PATROL FACTS: {stats['frames']} frames, {stats['start'][11:16]} to {stats['end'][11:16]}.",
                 "Alerts: " + ("; ".join(f"{a['clock']} {a['severity']} {a['message']}" for a in stats["alerts"])
                               or "none"),
                 "Tracked entities: " + "; ".join(
                     f"{e['name']} ({e['label']}, {e['visit_count']} visit(s){', known' if e['known'] else ''})"
                     for e in stats["entities"])]
        return "\n".join(lines) + "\nUse tools for details such as exact frames and times of sightings."

    def _prefetch(self, question: str) -> str:
        """Run the deterministic query parser first and hand its results to the model.

        Small models often pick the wrong tool or drop a filter (e.g. "after 22:00");
        structured results for the question make the right evidence available anyway.
        """
        res = self.index.search(question)
        if res["kind"] not in {"frames", "alerts", "entity"} or not res["rows"]:
            return ""
        if res["kind"] == "frames":
            rows = [f"{r['clock'][:5]} frame_{r['frame_id']:04d} {r['zone']}: {r['description']}"
                    for r in res["rows"][:20]]
        elif res["kind"] == "alerts":
            rows = [f"{a['clock']} {a['severity']}: {a['message']}" for a in res["rows"]]
        else:
            rows = [f"{e['name']}: " + "; ".join(f"visit {v['number']} {v['start'][11:16]}-{v['end'][11:16]} "
                                                 f"({' -> '.join(v['zones'])})" for v in e["visits"])
                    for e in res["rows"][:3]]
        self.last_trace.append({"tool": "prefetch", "args": {"query": question}, "routed": res["explain"]})
        return (f"\n\n[Index lookup for this question ({res['explain']}), {len(res['rows'])} result(s):\n"
                + "\n".join(rows) + "\n]")

    def _ask_llm(self, question: str, history: list[dict]) -> str:
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + self._briefing()}]
        messages += [m for m in history[-6:] if m.get("role") in {"user", "assistant"}]
        messages.append({"role": "user", "content": question + self._prefetch(question)})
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
    t0, t1 = datetime.fromisoformat(stats["start"]), datetime.fromisoformat(stats["end"])
    fmt = "%H:%M:%S" if (t1 - t0).total_seconds() < 600 else "%H:%M"   # short video clips
    start, end = t0.strftime(fmt), t1.strftime(fmt)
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


_NO_ALERTS = re.compile(r"\b(no|zero|without( any)?)\s+(\w+\s+)?(alerts?|alarms?|incidents?)\b", re.I)


def _invented_alerts(text: str, stats: dict) -> Optional[str]:
    """Return why `text` claims alerts the data doesn't have, or None.

    The existing time checks can't catch "At 12:00, high alert for a group of people"
    when the patrol raised no alerts at all, because 12:00 is still a valid time.
    """
    sev = {k.upper() for k, v in stats["alerts_by_severity"].items() if v}
    body = _NO_ALERTS.sub("", text)           # "no alerts were raised" is a correct statement
    if not sev and re.search(r"\b(alerts?|alarms?|alerted)\b", body, re.I):
        return "mentions an alert, none were raised"
    for word, level in (("high", "HIGH"), ("medium", "MEDIUM"), ("low", "LOW")):
        if level not in sev and re.search(rf"\b{word}[- ](severity|priority|alert|risk)\b", body, re.I):
            return f"mentions a {level} alert, none were raised"
    return None


def summarize_patrol(index: FrameIndex, use_llm: Optional[bool] = None) -> str:
    stats = index.stats()
    fallback = _template_summary(stats)
    if not llm.llm_enabled(use_llm):
        return fallback
    try:
        start = datetime.fromisoformat(stats["start"]).strftime("%H:%M")
        end = datetime.fromisoformat(stats["end"]).strftime("%H:%M")
        facts = [f"Patrol from {start} to {end}, {stats['frames']} frames."]
        highs = [a for a in stats["alerts"] if a["severity"] == "HIGH"]
        if highs:
            facts.append(f"HIGH alerts ({len(highs)}): " + " | ".join(f"{a['clock']} {a['message']}" for a in highs))
        facts += [f"{a['clock']} {a['severity']} alert: {a['message']}" for a in stats["alerts"]
                  if a["severity"] != "HIGH"]
        if not stats["alerts"]:
            facts.append("No alerts were raised: this was routine activity.")
        tracked = []
        for e in stats["entities"]:
            extra = [x for x in ("known" if e["known"] else "",
                                 f"{e['visit_count']} visits" if e["visit_count"] > 1 else "") if x]
            tracked.append(e["name"] + (f" ({', '.join(extra)})" if extra else ""))
        facts.append("Tracked: " + "; ".join(tracked))
        msg = llm.chat([
            {"role": "system", "content": "Write ONE sentence (max 45 words) summarising this drone security "
                                          "patrol for the property owner. Mention EVERY HIGH alert with its exact "
                                          "time, in time order. Use only the facts given; do not combine facts "
                                          "or change any time."},
            {"role": "user", "content": "\n".join(facts)}], temperature=0.1)
        text = (msg.get("content") or "").strip().strip('"')
        allowed = {start, end} | {a["clock"] for a in stats["alerts"]}
        cited = set(re.findall(r"\b\d{1,2}:\d{2}\b", text))
        high = {a["clock"] for a in stats["alerts"] if a["severity"] == "HIGH"}
        invented = _invented_alerts(text, stats)
        if not text or not cited <= allowed or not high <= cited or invented:
            log.info("LLM summary rejected (cited %s, allowed %s, HIGH %s, invented %s); using template",
                     cited, allowed, high, invented)
            return fallback
        return text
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

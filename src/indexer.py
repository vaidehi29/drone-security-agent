"""Frame-by-frame index.

* SQLite  - structured store: frames, detected objects, entities, alerts, logs.
            Answers queries by object, time window, zone and entity.
* Chroma  - semantic index over frame descriptions, embedded with
            `nomic-embed-text` through Ollama. When Chroma or the embedding model
            is unavailable, semantic search falls back to a lexical scorer over
            the same SQLite rows, so every query type always works.

CLI:
    python -m src.indexer --query-object truck
    python -m src.indexer --from 00:00 --to 06:00
    python -m src.indexer --zone main_gate
    python -m src.indexer --search "suspicious activity near the fence"
    python -m src.indexer --history "blue F150"
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from . import llm
from .config import get_settings, zones_config
from .models import Alert, LogEvent, ProcessedFrame
from .perception import (ANIMAL_WORDS, COLOR_NORM, COLORS, MAKES, MODELS, PACKAGE_WORDS,
                         PERSON_WORDS, VEHICLE_WORDS)

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY, ts TEXT NOT NULL, clock TEXT NOT NULL, zone TEXT,
    description TEXT, activity TEXT, lat REAL, lon REAL, altitude_m REAL, battery_pct REAL,
    parser TEXT);
CREATE TABLE IF NOT EXISTS objects (
    frame_id INTEGER, entity_id TEXT, type TEXT, label TEXT, color TEXT, make TEXT,
    model TEXT, zone TEXT, activity TEXT, attributes TEXT);
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY, type TEXT, label TEXT, name TEXT, known INTEGER,
    first_seen TEXT, last_seen TEXT, visit_count INTEGER, visits TEXT, frame_ids TEXT);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY, rule_id TEXT, frame_id INTEGER, ts TEXT, clock TEXT,
    severity TEXT, message TEXT, action TEXT, entity_id TEXT, zone TEXT);
CREATE TABLE IF NOT EXISTS logs (
    frame_id INTEGER, ts TEXT, clock TEXT, message TEXT, entity_id TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS idx_frames_clock ON frames(clock);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
CREATE INDEX IF NOT EXISTS idx_objects_frame ON objects(frame_id);
CREATE INDEX IF NOT EXISTS idx_objects_label ON objects(label);
CREATE INDEX IF NOT EXISTS idx_objects_entity ON objects(entity_id);
"""

# words that map onto object columns
_OBJECT_TERMS: dict[str, tuple[str, str]] = {}
for _w, _l in VEHICLE_WORDS.items():
    _OBJECT_TERMS[_w] = ("label", _l)
for _w, _l in {**PERSON_WORDS, **ANIMAL_WORDS, **PACKAGE_WORDS}.items():
    _OBJECT_TERMS[_w] = ("label", _l)
_OBJECT_TERMS.update({"vehicle": ("type", "vehicle"), "vehicles": ("type", "vehicle"),
                      "person": ("type", "person"), "people": ("type", "person"),
                      "persons": ("type", "person"), "animal": ("type", "animal"),
                      "animals": ("type", "animal"), "package": ("type", "package"),
                      "packages": ("type", "package"), "humans": ("type", "person"),
                      "human": ("type", "person")})
for _c in COLORS:
    _OBJECT_TERMS[_c] = ("color", COLOR_NORM.get(_c, _c))
for _m, _mk in MAKES.items():
    _OBJECT_TERMS[_m] = ("make", _mk.lower())
for _m, (_mk, _model, _l) in MODELS.items():
    _OBJECT_TERMS[_m] = ("model", _model.lower())
    _OBJECT_TERMS[_m.replace(" ", "")] = ("model", _model.lower())

# expansions used by the lexical semantic fallback
_EXPAND = {
    "suspicious": ["loitering", "climbing", "tampering", "inspecting", "hoodie", "night", "standing",
                   "mask", "prowling", "alert"],
    "intruder": ["person", "climbing", "night", "loitering"],
    "fence": ["fence", "north", "south", "perimeter"],
    "perimeter": ["fence", "gate", "perimeter"],
    "delivery": ["delivering", "package", "courier", "parcel", "uniform"],
    "car": ["car", "vehicle", "sedan"], "truck": ["truck", "pickup", "f150"],
    "night": ["night"], "animal": ["dog", "cat", "fox", "deer", "animal"],
    "gate": ["gate"], "parked": ["parked", "parking"], "battery": ["battery"],
}
_THREAT_WORDS = {"suspicious", "intruder", "unusual", "strange", "threat", "odd", "danger"}
_STOP = {"the", "a", "an", "of", "at", "in", "on", "near", "any", "all", "show", "me", "what",
         "were", "was", "is", "are", "there", "activity", "frames", "events", "event", "find",
         "with", "and", "or", "to", "for", "by", "did", "do", "seen", "see", "around"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _singular(word: str) -> str:
    if word in _OBJECT_TERMS:
        return word
    for suffix in ("es", "s"):
        if word.endswith(suffix) and word[: -len(suffix)] in _OBJECT_TERMS:
            return word[: -len(suffix)]
    return word


def _clock_window(start: str, end: str) -> tuple[str, list[str]]:
    start = _norm_clock(start)
    end = _norm_clock(end, end=True)
    if start <= end:
        return "f.clock BETWEEN ? AND ?", [start, end]
    return "(f.clock >= ? OR f.clock <= ?)", [start, end]


def _norm_clock(value: str, end: bool = False) -> str:
    parts = value.strip().split(":")
    h, m = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    s = int(parts[2]) if len(parts) > 2 else (59 if end else 0)
    return f"{h:02d}:{m:02d}:{s:02d}"


class FrameIndex:
    def __init__(self, db_path: Optional[str | Path] = None, semantic: Optional[bool] = None):
        self.db_path = Path(db_path) if db_path else get_settings().db_path
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._semantic_requested = semantic
        self._collection = None
        self._pending_docs: list[tuple[str, str, dict]] = []
        self.zones = zones_config().get("zones", {})

    # ------------------------------------------------------------ semantic backend
    @property
    def semantic_backend(self) -> str:
        return "chroma" if self._get_collection() is not None else "lexical"

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        if self._semantic_requested is False:
            return None
        if get_settings().use_llm in {"false", "0", "no", "off"} and self._semantic_requested is None:
            return None
        if not llm.available(get_settings().embed_model):
            return None
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            client = chromadb.PersistentClient(path=str(get_settings().chroma_dir),
                                               settings=ChromaSettings(anonymized_telemetry=False))
            name = "frames_" + re.sub(r"[^a-zA-Z0-9]", "_", self.db_path.stem)[:40]
            self._collection = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
            self._chroma_client = client
        except Exception as exc:
            log.warning("Chroma unavailable (%s); using lexical semantic search", exc)
            self._semantic_requested = False
            return None
        return self._collection

    # ------------------------------------------------------------ writing
    def reset(self) -> None:
        with self.conn:
            for table in ("frames", "objects", "entities", "alerts", "logs", "meta"):
                self.conn.execute(f"DELETE FROM {table}")
        col = self._get_collection()
        if col is not None:
            try:
                self._chroma_client.delete_collection(col.name)
            except Exception:
                pass
            self._collection = None
            self._get_collection()

    def add(self, pf: ProcessedFrame) -> None:
        f, t, d = pf.frame, pf.telemetry, pf.detection
        self.conn.execute(
            "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (f.frame_id, f.timestamp.isoformat(), f"{f.timestamp:%H:%M:%S}", f.zone, f.description,
             d.activity, t.lat if t else None, t.lon if t else None,
             t.altitude_m if t else None, t.battery_pct if t else None, d.source))
        self.conn.executemany(
            "INSERT INTO objects VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(f.frame_id, o.entity_id, o.type, o.label, o.color, (o.make or "").lower() or None,
              (o.model or "").lower() or None, o.zone, o.activity, json.dumps(o.attributes))
             for o in d.objects])
        for a in pf.alerts:
            self.add_alert(a)
        self.conn.executemany("INSERT INTO logs VALUES (?,?,?,?,?)",
                              [(e.frame_id, e.timestamp.isoformat(), f"{e.timestamp:%H:%M}",
                                e.message, e.entity_id) for e in pf.logs])
        if self._semantic_requested is not False:
            label = self.zones.get(f.zone, {}).get("label", f.zone)
            self._pending_docs.append((str(f.frame_id), f"{f.timestamp:%H:%M} at {label}: {f.description}",
                                       {"frame_id": f.frame_id}))

    def add_alert(self, a: Alert) -> None:
        self.conn.execute("INSERT OR REPLACE INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (a.alert_id, a.rule_id, a.frame_id, a.timestamp.isoformat(),
                           f"{a.timestamp:%H:%M}", a.severity, a.message, a.action,
                           a.entity_id, a.zone))

    def save_entities(self, entities: Iterable) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(e.entity_id, e.type, e.label, e.name, int(e.known), e.first_seen.isoformat(),
              e.last_seen.isoformat(), e.visit_count,
              json.dumps([v.model_dump(mode="json") for v in e.visits]), json.dumps(e.frame_ids))
             for e in entities])

    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))
        self.conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def commit(self) -> None:
        self.conn.commit()
        self._flush_semantic()

    def _flush_semantic(self) -> None:
        docs, self._pending_docs = self._pending_docs, []
        if not docs:
            return
        col = self._get_collection()
        if col is None:
            return
        try:
            for i in range(0, len(docs), 64):
                batch = docs[i:i + 64]
                col.upsert(ids=[d[0] for d in batch], documents=[d[1] for d in batch],
                           metadatas=[d[2] for d in batch],
                           embeddings=llm.embed([d[1] for d in batch]))
        except Exception as exc:
            log.warning("Embedding failed (%s); semantic search falls back to lexical", exc)
            self._collection = None
            self._semantic_requested = False

    # ------------------------------------------------------------ reading
    def _attach_objects(self, rows: list[sqlite3.Row]) -> list[dict]:
        frames = [dict(r) for r in rows]
        if not frames:
            return frames
        by_id = {f["frame_id"]: f for f in frames}
        for f in frames:
            f["objects"] = []
        ids = list(by_id)
        for i in range(0, len(ids), 900):
            chunk = ids[i:i + 900]
            q = f"SELECT * FROM objects WHERE frame_id IN ({','.join('?' * len(chunk))})"
            for o in self.conn.execute(q, chunk):
                by_id[o["frame_id"]]["objects"].append(dict(o))
        return frames

    def resolve_zone(self, text: str) -> Optional[str]:
        t = text.strip().lower().replace("-", " ")
        for key, z in self.zones.items():
            if t in {key, key.replace("_", " "), z.get("label", "").lower()}:
                return key
        return None

    def _object_clause(self, term: str) -> tuple[str, list[str]]:
        clauses, params = [], []
        for tok in (_singular(t) for t in _tokens(term.replace("f-150", "f150").replace("model 3", "model3"))):
            if tok in _OBJECT_TERMS:
                col, val = _OBJECT_TERMS[tok]
                if col == "label" and val in {"person", "vehicle", "animal"}:
                    clauses.append("(o.label = ? OR o.type = ?)")
                    params += [val, val]
                elif col == "label" and tok in {"truck", "car", "van", "suv"}:
                    clauses.append("(o.label = ?)")
                    params.append(val)
                else:
                    clauses.append(f"o.{col} = ?")
                    params.append(val)
        if not clauses:  # unknown word: fall back to a text match on the description
            return "f.description LIKE ?", [f"%{term}%"]
        return " AND ".join(clauses), params

    def query_frames(self, object: Optional[str] = None, zone: Optional[str] = None,
                     time_from: Optional[str] = None, time_to: Optional[str] = None,
                     limit: Optional[int] = None) -> list[dict]:
        where, params, join = [], [], ""
        if object:
            clause, p = self._object_clause(object)
            if clause.startswith("f."):
                where.append(clause)
            else:
                join = "JOIN objects o ON o.frame_id = f.frame_id"
                where.append(clause)
            params += p
        if zone:
            z = self.resolve_zone(zone) or zone
            ztype = [k for k, v in self.zones.items() if v.get("type") == z]
            if ztype:
                where.append(f"f.zone IN ({','.join('?' * len(ztype))})")
                params += ztype
            else:
                where.append("f.zone = ?")
                params.append(z)
        if time_from or time_to:
            if time_from and not time_to:
                # "after 22:00" on an overnight patrol runs to the end of the patrol, past midnight
                time_to = self._patrol_end_clock(time_from)
            clause, p = _clock_window(time_from or "00:00", time_to or "23:59")
            where.append(clause)
            params += p
        sql = f"SELECT DISTINCT f.* FROM frames f {join}"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY f.ts"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self._attach_objects(self.conn.execute(sql, params).fetchall())

    def _patrol_end_clock(self, time_from: str) -> str:
        row = self.conn.execute("SELECT min(ts), max(ts) FROM frames").fetchone()
        if not row[0]:
            return "23:59"
        start, end = datetime.fromisoformat(row[0]), datetime.fromisoformat(row[1])
        if end.date() > start.date() and _norm_clock(time_from) > f"{start:%H:%M:%S}":
            return f"{end:%H:%M}"
        return "23:59"

    # convenience wrappers used by the CLI / tests
    def by_object(self, term: str) -> list[dict]:
        return self.query_frames(object=term)

    def by_time(self, start: str, end: str) -> list[dict]:
        return self.query_frames(time_from=start, time_to=end)

    def by_zone(self, zone: str) -> list[dict]:
        return self.query_frames(zone=zone)

    def semantic(self, text: str, k: int = 8) -> list[dict]:
        col = self._get_collection()
        if col is not None and col.count() > 0:
            try:
                # hybrid: embedding similarity + lexical score, then re-rank
                res = col.query(query_embeddings=llm.embed([text]), n_results=min(k * 4, col.count()))
                vec = {int(i): 1 - d for i, d in zip(res["ids"][0], res["distances"][0])}
                lex = {r["frame_id"]: r["score"] for r in self._lexical(text, k * 4)}
                threat = any(t in _THREAT_WORDS for t in _tokens(text))
                rows = self._frames_by_ids(sorted(set(vec) | set(lex)))
                for r in rows:
                    score = 0.6 * vec.get(r["frame_id"], 0) + 0.4 * lex.get(r["frame_id"], 0)
                    if threat and r["activity"] == "clear":
                        score *= 0.3
                    r["score"] = round(score, 3)
                rows.sort(key=lambda r: -r["score"])
                return rows[:k]
            except Exception as exc:
                log.warning("Chroma query failed (%s); using lexical search", exc)
        return self._lexical(text, k)

    def _frames_by_ids(self, ids: list[int]) -> list[dict]:
        if not ids:
            return []
        rows = self.conn.execute(f"SELECT * FROM frames WHERE frame_id IN ({','.join('?' * len(ids))})",
                                 ids).fetchall()
        order = {fid: i for i, fid in enumerate(ids)}
        return self._attach_objects(sorted(rows, key=lambda r: order[r["frame_id"]]))

    def _lexical(self, text: str, k: int) -> list[dict]:
        q = [t for t in _tokens(text) if t not in _STOP]
        terms: Counter = Counter()
        for t in q:
            terms[t] += 2
            for e in _EXPAND.get(t, []):
                terms[e] += 1
        if not terms:
            return []
        alert_frames = {r[0] for r in self.conn.execute("SELECT frame_id FROM alerts")}
        rows = self.conn.execute(
            "SELECT f.frame_id, f.clock, f.zone, f.description, f.activity, "
            "group_concat(o.label || ' ' || coalesce(o.color,'') || ' ' || coalesce(o.attributes,''), ' ') AS objs "
            "FROM frames f LEFT JOIN objects o ON o.frame_id = f.frame_id GROUP BY f.frame_id").fetchall()
        n = max(len(rows), 1)
        docs = []
        df: Counter = Counter()
        for r in rows:
            hour = int(r["clock"][:2])
            extra = ["night"] if hour >= 22 or hour < 5 else []
            if r["frame_id"] in alert_frames:
                extra.append("alert")
            toks = set(_tokens(f"{r['description']} {r['activity']} {r['zone'].replace('_', ' ')} {r['objs'] or ''}")
                       + extra)
            docs.append((r["frame_id"], toks))
            df.update(toks & set(terms))
        wants_threat = any(t in _THREAT_WORDS for t in q)
        activity = {r["frame_id"]: r["activity"] for r in rows}
        scored = []
        for fid, toks in docs:
            s = sum(w * math.log(1 + n / (1 + df[t])) for t, w in terms.items() if t in toks)
            if wants_threat and activity[fid] == "clear":
                s *= 0.3  # an empty frame is a weak answer to "suspicious ..."
            if s > 0:
                scored.append((s, fid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = scored[:k]
        result = self._frames_by_ids([fid for _, fid in top])
        best = top[0][0] if top else 1
        for r, (s, _) in zip(result, top):
            r["score"] = round(s / best, 3)
        return result

    def entity_history(self, term: str) -> list[dict]:
        tokens = [_singular(t) for t in _tokens(term) if t not in _STOP and t not in {"history", "entity"}]
        out = []
        for e in self.conn.execute("SELECT * FROM entities ORDER BY first_seen"):
            hay = set(_tokens(f"{e['name']} {e['label']} {e['type']} {e['entity_id']}"))
            if tokens and all(t in hay or _OBJECT_TERMS.get(t, ("", ""))[1] in hay for t in tokens):
                ent = dict(e)
                ent["visits"] = json.loads(ent["visits"])
                ids = json.loads(ent.pop("frame_ids"))
                ent["sightings"] = self._frames_by_ids(sorted(set(ids)))
                ent["alerts"] = [dict(a) for a in self.conn.execute(
                    "SELECT * FROM alerts WHERE entity_id=? ORDER BY ts", (e["entity_id"],))]
                out.append(ent)
        return out

    def alerts(self, severity: Optional[str] = None) -> list[dict]:
        if severity:
            return [dict(r) for r in self.conn.execute(
                "SELECT * FROM alerts WHERE severity=? ORDER BY ts", (severity.upper(),))]
        return [dict(r) for r in self.conn.execute("SELECT * FROM alerts ORDER BY ts")]

    def logs(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM logs ORDER BY ts, rowid")]

    def entities(self) -> list[dict]:
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM entities ORDER BY first_seen")]
        for r in rows:
            r["visits"] = json.loads(r["visits"])
            r["frame_ids"] = json.loads(r["frame_ids"])
        return rows

    def all_frames(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM frames ORDER BY ts")]

    def stats(self) -> dict:
        c = self.conn
        first_last = c.execute("SELECT min(ts), max(ts) FROM frames").fetchone()
        return {
            "frames": c.execute("SELECT count(*) FROM frames").fetchone()[0],
            "start": first_last[0], "end": first_last[1],
            "objects_by_type": dict(c.execute("SELECT type, count(DISTINCT entity_id) FROM objects GROUP BY type").fetchall()),
            "entities": [dict(r) for r in c.execute(
                "SELECT entity_id, name, type, label, known, visit_count FROM entities ORDER BY first_seen")],
            "alerts_by_severity": dict(c.execute("SELECT severity, count(*) FROM alerts GROUP BY severity").fetchall()),
            "alerts": [dict(r) for r in c.execute("SELECT clock, severity, message FROM alerts ORDER BY ts")],
            "telemetry_gaps": c.execute("SELECT count(*) FROM frames WHERE battery_pct IS NULL").fetchone()[0],
            "min_battery": c.execute("SELECT min(battery_pct) FROM frames").fetchone()[0],
        }

    # ------------------------------------------------------------ natural-language search
    _TIME = re.compile(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", re.I)

    def _parse_clock_phrase(self, s: str) -> Optional[str]:
        s = s.strip().lower()
        if s in {"midnight"}:
            return "00:00"
        if s == "noon":
            return "12:00"
        m = self._TIME.fullmatch(s)
        if not m or (m.group(2) is None and m.group(3) is None):
            return None
        h, mnt = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3):
            h = h % 12 + (12 if m.group(3).lower() == "pm" else 0)
        return f"{h:02d}:{mnt:02d}" if h < 24 and mnt < 60 else None

    def search(self, query: str, k: int = 25) -> dict:
        """Route a plain-language query to the right index. Returns {kind, explain, rows}."""
        q = query.strip()
        ql = q.lower()

        m = re.search(r"(?:history of|history for|track)\s+(.+)", ql) or re.search(r"(.+?)\s+history$", ql)
        if m:
            ents = self.entity_history(m.group(1))
            return {"kind": "entity", "explain": f"entity history for '{m.group(1)}'", "rows": ents}

        if re.search(r"\balerts?\b", ql) and not re.search(r"\b(frames?|between|at)\b", ql):
            sev = next((s for s in ("high", "medium", "low") if s in ql), None)
            return {"kind": "alerts", "explain": f"{sev or 'all'} alerts", "rows": self.alerts(sev)}

        time_from = time_to = None
        clock = r"(midnight|noon|\d{1,2}(?::\d{2})?\s*(?:am|pm)?)"
        tm = re.search(rf"(?:between|from)\s+{clock}\s+(?:and|to|-)\s+{clock}", ql)
        if tm:
            time_from, time_to = self._parse_clock_phrase(tm.group(1)), self._parse_clock_phrase(tm.group(2))
        else:
            am = re.search(rf"\bafter\s+{clock}", ql)
            bm = re.search(rf"\bbefore\s+{clock}", ql)
            if am:
                time_from = self._parse_clock_phrase(am.group(1))
            if bm:
                time_to = self._parse_clock_phrase(bm.group(1))
        if re.search(r"\b(at night|overnight|night)\b", ql) and not (time_from or time_to):
            time_from, time_to = "22:00", "05:00"

        zone = None
        for key, z in sorted(self.zones.items(), key=lambda kv: -len(kv[1].get("label", kv[0]))):
            if z.get("label", "").lower() in ql or key in ql:
                zone = key
                break
        if not zone:
            for ztype in ("restricted", "perimeter"):
                if ztype in ql:
                    zone = ztype

        obj_tokens = [t for t in (_singular(x) for x in _tokens(ql)) if t in _OBJECT_TERMS
                      and not (zone and t in (self.zones.get(zone, {}).get("label", "") + " " + zone).split())]
        # bare "suspicious ..." style queries go to the semantic index
        if not (obj_tokens or zone or time_from or time_to) or re.search(r"\b(suspicious|unusual|strange|odd)\b", ql):
            rows = self.semantic(q, k=min(k, 8))
            return {"kind": "semantic", "explain": f"semantic search ({self.semantic_backend})", "rows": rows}

        rows = self.query_frames(object=" ".join(obj_tokens) or None, zone=zone,
                                 time_from=time_from, time_to=time_to, limit=k)
        parts = []
        if obj_tokens:
            parts.append(f"object={' '.join(obj_tokens)}")
        if zone:
            parts.append(f"zone={zone}")
        if time_from or time_to:
            parts.append(f"time={time_from or '00:00'}–{time_to or self._patrol_end_clock(time_from or '00:00')}")
        return {"kind": "frames", "explain": ", ".join(parts), "rows": rows}


# ---------------------------------------------------------------- CLI
def format_frame_row(r: dict) -> str:
    return f"frame_{r['frame_id']:04d}  {r['clock'][:5]}  {r['zone']:<11}  {r['description']}"


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Query the drone frame index")
    p.add_argument("--db", default=None)
    p.add_argument("--query-object")
    p.add_argument("--zone")
    p.add_argument("--from", dest="time_from")
    p.add_argument("--to", dest="time_to")
    p.add_argument("--search", help="plain-language or semantic query")
    p.add_argument("--history", help="entity history, e.g. 'blue F150'")
    p.add_argument("--alerts", action="store_true")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    idx = FrameIndex(args.db)
    if not idx.stats()["frames"]:
        print("Index is empty - run `python -m src.simulator` first.")
        return
    if args.alerts:
        for a in idx.alerts():
            print(f"{a['clock']}  {a['severity']:<6}  {a['message']}  → {a['action']}")
        return
    if args.history:
        for e in idx.entity_history(args.history):
            print(f"{e['entity_id']}  {e['name']}  known={bool(e['known'])}  visits={e['visit_count']}")
            for v in e["visits"]:
                print(f"   visit #{v['number']}: {v['start'][11:16]}–{v['end'][11:16]}  {' → '.join(v['zones'])}")
        return
    if args.search:
        res = idx.search(args.search)
        print(f"# {res['explain']}")
        rows = res["rows"]
        if res["kind"] == "alerts":
            for a in rows:
                print(f"{a['clock']}  {a['severity']:<6}  {a['message']}")
        elif res["kind"] == "entity":
            for e in rows:
                print(f"{e['entity_id']}  {e['name']}  visits={e['visit_count']}")
        else:
            for r in rows:
                print(format_frame_row(r))
        return
    rows = idx.query_frames(object=args.query_object, zone=args.zone,
                            time_from=args.time_from, time_to=args.time_to)
    for r in rows:
        print(format_frame_row(r))
    if not rows:
        print("(no matching frames)")


if __name__ == "__main__":
    main()

"""Frame description -> structured detections.

Two parsers share one output schema (`Detection`):

* `RuleParser`  - deterministic vocabulary parser. Fast (10k frames in well under
  a second), needs nothing installed, and is what the tests exercise.
* `LLMParser`   - asks the local LLM (Ollama, JSON-schema constrained output) and
  validates the result; on any error it falls back to `RuleParser`.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

from pydantic import ValidationError

from . import llm
from .models import DetectedObject, Detection, Frame

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- vocabulary
COLORS = {"black", "white", "gray", "grey", "silver", "red", "blue", "green", "yellow",
          "orange", "brown", "purple", "pink", "beige", "navy", "dark", "maroon", "tan"}
COLOR_NORM = {"grey": "gray"}

MAKES = {"ford": "Ford", "toyota": "Toyota", "honda": "Honda", "tesla": "Tesla",
         "mercedes": "Mercedes", "chevrolet": "Chevrolet", "chevy": "Chevrolet",
         "nissan": "Nissan", "bmw": "BMW", "hyundai": "Hyundai", "jeep": "Jeep",
         "dodge": "Dodge", "volkswagen": "Volkswagen", "vw": "Volkswagen", "kia": "Kia",
         "suzuki": "Suzuki", "mahindra": "Mahindra", "tata": "Tata"}

# model token -> (make, model, label)
MODELS = {"f150": ("Ford", "F150", "truck"), "transit": ("Ford", "Transit", "van"),
          "camry": ("Toyota", "Camry", "car"), "corolla": ("Toyota", "Corolla", "car"),
          "civic": ("Honda", "Civic", "car"), "model 3": ("Tesla", "Model 3", "car"),
          "sprinter": ("Mercedes", "Sprinter", "van"), "silverado": ("Chevrolet", "Silverado", "truck"),
          "wrangler": ("Jeep", "Wrangler", "suv"), "swift": ("Suzuki", "Swift", "car"),
          "scorpio": ("Mahindra", "Scorpio", "suv")}

VEHICLE_WORDS = {"truck": "truck", "pickup": "truck", "lorry": "truck", "car": "car",
                 "sedan": "car", "hatchback": "car", "suv": "suv", "van": "van",
                 "minivan": "van", "motorcycle": "motorcycle", "motorbike": "motorcycle",
                 "scooter": "motorcycle", "bus": "bus", "vehicle": "vehicle", "jeep": "suv"}
PERSON_WORDS = {"person": "person", "people": "group", "man": "man", "woman": "woman",
                "individual": "person", "figure": "person", "intruder": "person",
                "driver": "driver", "courier": "courier", "worker": "worker", "visitor": "visitor",
                "stranger": "person", "guard": "guard", "child": "child", "kid": "child",
                "someone": "person", "pedestrian": "person", "gardener": "worker",
                "men": "group", "group": "group"}
ANIMAL_WORDS = {"dog": "dog", "cat": "cat", "fox": "fox", "deer": "deer", "cow": "cow",
                "animal": "animal", "monkey": "monkey", "bird": "bird", "birds": "bird"}
PACKAGE_WORDS = {"package": "package", "parcel": "package", "box": "package"}
CLOTHING = {"hoodie", "jacket", "uniform", "vest", "coat", "cap", "hat", "raincoat",
            "shirt", "backpack", "mask", "helmet", "overalls"}

ACTIVITIES: list[tuple[re.Pattern, str]] = [(re.compile(p, re.I), a) for p, a in [
    (r"\b(no (activity|motion|movement)|area clear|all clear|nothing)\b", "clear"),
    (r"\bclimb\w*|scal(ing|es?)\b|jump\w* (over|the)", "climbing"),
    (r"\bloiter\w*|\blinger\w*|\bpacing\b", "loitering"),
    (r"\bdeliver\w*|\bdrop\w* off\b", "delivering"),
    (r"\benter\w*|\barriv\w*|\bpull\w* in\b|\bdriv\w* in\b", "entering"),
    (r"\bleav\w*|\bexit\w*|\bdepart\w*|\bdriv\w* (off|away|out)\b|\bleft (via|through|by|the)\b",
     "leaving"),
    (r"\bpark\w*", "parked"),
    (r"\b(forc|tamper|tri|pry|pri)\w* (\w+ ){0,3}(door|lock|gate|window)", "tampering"),
    (r"\bpeer\w*|\blook\w*|\binspect\w*|\bcheck\w*|\bphotograph\w*", "inspecting"),
    (r"\brun\w*|\bsprint\w*", "running"),
    (r"\bstand\w*|\bwait\w*|\bidl\w*|\bsitting\b", "standing"),
    (r"\bwalk\w*|\bmov\w*|\bcross\w*|\bapproach\w*|\bwander\w*|\bprowl\w*", "moving"),
    (r"\bleft\b|\bunattended\b|\blying\b", "left"),
]]

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")
_CLAUSE = re.compile(r"\s*(?:[,;.]|\bwhile\b|\bthen\b|\band\b)\s*", re.I)


def detect_activity(text: str) -> Optional[str]:
    for pattern, name in ACTIVITIES:
        if pattern.search(text):
            return name
    return None


class RuleParser:
    name = "rules"

    def parse(self, frame: Frame) -> Detection:
        objects: list[DetectedObject] = []
        for clause in (c for c in _CLAUSE.split(frame.description) if c and c.strip()):
            activity = detect_activity(clause)
            found = self._parse_clause(clause, frame.zone)
            if not found:
                # "... and knocking" -> attach the verb to the previous object.
                if activity and activity != "clear" and objects and objects[-1].activity is None:
                    objects[-1].activity = activity
                continue
            for obj in found:
                if obj.type == "package":
                    obj.activity = "left"
                elif activity != "clear":
                    obj.activity = activity
            objects.extend(found)
        return Detection(frame_id=frame.frame_id, objects=objects,
                         activity=_primary_activity(objects), source="rules")

    @staticmethod
    def _parse_clause(clause: str, zone: str) -> list[DetectedObject]:
        toks = [m.group(0) for m in _TOKEN.finditer(clause.lower())]
        mentions: list[tuple[int, DetectedObject]] = []

        def add(idx: int, obj: DetectedObject) -> None:
            # "Ford F150 pickup": merge a vehicle word into an adjacent vehicle mention.
            if mentions and obj.type == "vehicle" and mentions[-1][1].type == "vehicle" \
                    and idx - mentions[-1][0] <= 2:
                prev = mentions[-1][1]
                if prev.label == "vehicle":
                    prev.label = obj.label
                prev.make = prev.make or obj.make
                prev.model = prev.model or obj.model
                mentions[-1] = (idx, prev)
                return
            mentions.append((idx, obj))

        i = 0
        while i < len(toks):
            t = toks[i]
            bigram = f"{t} {toks[i + 1]}" if i + 1 < len(toks) else ""
            norm = t.replace("-", "")
            if bigram in MODELS:
                make, model, label = MODELS[bigram]
                add(i, DetectedObject(type="vehicle", label=label, make=make, model=model, zone=zone))
                i += 2
                continue
            if norm in MODELS:
                make, model, label = MODELS[norm]
                add(i, DetectedObject(type="vehicle", label=label, make=make, model=model, zone=zone))
            elif t in VEHICLE_WORDS:
                add(i, DetectedObject(type="vehicle", label=VEHICLE_WORDS[t], zone=zone))
            elif t in PERSON_WORDS:
                add(i, DetectedObject(type="person", label=PERSON_WORDS[t], zone=zone))
            elif t in ANIMAL_WORDS:
                add(i, DetectedObject(type="animal", label=ANIMAL_WORDS[t], zone=zone))
            elif t in PACKAGE_WORDS:
                add(i, DetectedObject(type="package", label="package", zone=zone))
            i += 1

        if not mentions:
            return []

        def nearest(idx: int, types: set[str]) -> Optional[DetectedObject]:
            pool = [(abs(idx - j), j > idx, o) for j, o in mentions if o.type in types]
            # tie-break: prefer the noun *before* the word ("person in dark hoodie")
            return min(pool, key=lambda p: (p[0], p[1]))[2] if pool else None

        for idx, t in enumerate(toks):
            if t in COLORS:
                tgt = nearest(idx, {"vehicle", "person", "animal", "package"})
                if tgt and not tgt.color:
                    tgt.color = COLOR_NORM.get(t, t)
            elif t in MAKES:
                tgt = nearest(idx, {"vehicle"})
                if tgt and not tgt.make:
                    tgt.make = MAKES[t]
            elif t in CLOTHING:
                tgt = nearest(idx, {"person"})
                if tgt and t not in tgt.attributes:
                    tgt.attributes.append(t)
        return [o for _, o in mentions]


def _primary_activity(objects: list[DetectedObject]) -> str:
    for o in objects:
        if o.type != "package" and o.activity:
            return o.activity
    return objects[0].activity or "present" if objects else "clear"


# ---------------------------------------------------------------- LLM parser
_LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["person", "vehicle", "animal", "package", "other"]},
                "label": {"type": "string"},
                "color": {"type": ["string", "null"]},
                "make": {"type": ["string", "null"]},
                "model": {"type": ["string", "null"]},
                "activity": {"type": ["string", "null"]},
                "attributes": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["type", "label"],
        }},
    },
    "required": ["objects"],
}

_SYSTEM = """You convert one drone security-camera frame description into JSON.
List every person, vehicle, animal or package mentioned (nothing else).
- type: person | vehicle | animal | package | other
- label: short class, e.g. truck, car, van, suv, man, woman, worker, dog, package
- color: single lowercase word or null (use "gray", not "grey")
- make / model: vehicle make and model if stated (e.g. Ford / F150), else null
- activity: ONE of entering, leaving, parked, moving, standing, loitering, climbing,
  delivering, inspecting, tampering, running, left, or null
- attributes: clothing or notable items, lowercase single words (hoodie, backpack)
If the frame shows no objects, return {"objects": []}."""


class LLMParser:
    name = "llm"

    def __init__(self, fallback: Optional[RuleParser] = None):
        self.fallback = fallback or RuleParser()
        self._cache: dict[str, list[dict]] = {}

    def parse(self, frame: Frame) -> Detection:
        key = frame.description.strip().lower()
        try:
            if key not in self._cache:
                msg = llm.chat([{"role": "system", "content": _SYSTEM},
                                {"role": "user", "content": frame.description}], fmt=_LLM_SCHEMA)
                self._cache[key] = json.loads(msg["content"]).get("objects", [])
            objects = [self._to_object(o, frame.zone) for o in self._cache[key]]
            if not objects and detect_activity(frame.description) != "clear":
                # The LLM saw nothing but the text has nouns we know: trust the rules.
                rule_det = self.fallback.parse(frame)
                if rule_det.objects:
                    return rule_det
            return Detection(frame_id=frame.frame_id, objects=objects,
                             activity=_primary_activity(objects), source="llm")
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            log.warning("LLM parse failed for frame %s (%s); using rules", frame.frame_id, exc)
        except Exception as exc:  # connection errors etc.
            log.warning("LLM unavailable for frame %s (%s); using rules", frame.frame_id, exc)
        return self.fallback.parse(frame)

    @staticmethod
    def _to_object(raw: dict, zone: str) -> DetectedObject:
        def clean(v):
            return v.strip() if isinstance(v, str) and v.strip() and v.strip().lower() != "null" else None

        color = clean(raw.get("color"))
        model = clean(raw.get("model"))
        make = clean(raw.get("make"))
        if model and model.replace("-", "").lower() in MODELS:   # normalise "F-150" -> "F150"
            make_n, model, _ = MODELS[model.replace("-", "").lower()]
            make = make or make_n
        return DetectedObject(
            type=raw.get("type", "other"),
            label=(clean(raw.get("label")) or raw.get("type", "object")).lower(),
            color=COLOR_NORM.get(color.lower(), color.lower()) if color else None,
            make=MAKES.get(make.lower(), make) if make else None,
            model=model,
            zone=zone,
            activity=(clean(raw.get("activity")) or "").lower() or None,
            attributes=[a.lower() for a in raw.get("attributes") or [] if isinstance(a, str)],
        )


def get_parser(use_llm: Optional[bool] = None):
    return LLMParser() if llm.llm_enabled(use_llm) else RuleParser()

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
    (r"\bparked\b|\bparking\b(?! (lot|area|space|spot|garage|structure))", "parked"),
    (r"\b(forc|tamper|tri|pry|pri)\w* (\w+ ){0,3}(door|lock|gate|window)", "tampering"),
    (r"\bpeer\w*|\blook\w*|\binspect\w*|\bcheck\w*|\bphotograph\w*", "inspecting"),
    (r"\brun\w*|\bsprint\w*", "running"),
    (r"\bstand\w*|\bwait\w*|\bidl\w*|\bsitting\b", "standing"),
    (r"\bwalk\w*|\bmov\w*|\bdriv(e|es|ing|en)\b|\bfl(y|ies|ying|ew)\b|\bcross\w*|\bapproach\w*|\bwander\w*|\bprowl\w*", "moving"),
    (r"\bleft\b|\bunattended\b|\blying\b", "left"),
]]

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")
_CLAUSE = re.compile(r"\s*(?:[,;.]|\bwhile\b|\bthen\b|\band\b)\s*", re.I)


_GENERIC = {"person", "group", "vehicle", "animal"}   # labels that say only the kind of object
_ALL_NOUNS = {**VEHICLE_WORDS, **PERSON_WORDS, **ANIMAL_WORDS, **PACKAGE_WORDS}


def singular(tok: str) -> str:
    """'cars' -> 'car', 'boxes' -> 'box'; leaves vocabulary words ('bus', 'people') alone."""
    if tok in _ALL_NOUNS or tok in MODELS:
        return tok
    for suffix in ("es", "s"):
        if tok.endswith(suffix) and tok[: -len(suffix)] in _ALL_NOUNS:
            return tok[: -len(suffix)]
    return tok


_NEG_CUE = re.compile(r"\b(?:no|without|neither|nor|zero|not any)\b", re.I)
_NEG_STEP = re.compile(r"\s*(,|[a-z]+)", re.I)
_NEG_JOINERS = {",", "or", "and", "nor", "any", "other", "visible"}


def strip_negated(text: str) -> str:
    """Remove objects that the text says are absent.

    VLMs often answer 'There are no people, vehicles, animals or packages visible'.
    A vocabulary parser would otherwise read that as people and vehicles being present.
    After a negation cue we drop the run of object nouns (and the commas / 'or' / 'and'
    joining them); the first word that isn't part of that list ends the negated span.
    """
    out, pos = [], 0
    for m in _NEG_CUE.finditer(text):
        if m.start() < pos:
            continue
        out.append(text[pos:m.end()])
        i = cut = m.end()
        while (w := _NEG_STEP.match(text, i)):
            word = w.group(1).lower()
            if word in _NEG_JOINERS:
                i = w.end()
            elif singular(word) in _ALL_NOUNS:
                i = cut = w.end()
            else:
                break
        pos = cut
    out.append(text[pos:])
    return "".join(out)


def detect_activity(text: str) -> Optional[str]:
    for pattern, name in ACTIVITIES:
        if pattern.search(text):
            return name
    return None


class RuleParser:
    name = "rules"

    def parse(self, frame: Frame) -> Detection:
        objects: list[DetectedObject] = []
        for clause in (c for c in _CLAUSE.split(strip_negated(frame.description)) if c and c.strip()):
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
        toks = [singular(m.group(0)) for m in _TOKEN.finditer(clause.lower())]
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
            # "a group of people": one group, not two
            if mentions and obj.label == "group" and mentions[-1][1].label == "group" \
                    and idx - mentions[-1][0] <= 2:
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
List every person, vehicle, animal or package mentioned. Places (gate, garage, fence,
shed, door, driveway, porch, yard) are NOT objects. Never invent details: only use
words that appear in the description.
- type: person | vehicle | animal | package
- label: short class, e.g. truck, car, van, person, worker, courier, dog, package
  (use "person" unless the text says man/woman/worker/etc.)
- color: single lowercase word from the text, or null
- make / model: vehicle make and model if stated (e.g. Ford / F150), else null
- activity: ONE of entering, leaving, parked, moving, standing, loitering, climbing,
  delivering, inspecting, tampering, running, left, or null
- attributes: clothing or carried items from the text, single lowercase words

Example: "Blue Ford F150 parked near garage door while a person in dark hoodie walks by"
-> {"objects": [{"type": "vehicle", "label": "truck", "color": "blue", "make": "Ford",
   "model": "F150", "activity": "parked", "attributes": []},
  {"type": "person", "label": "person", "color": "dark", "make": null, "model": null,
   "activity": "moving", "attributes": ["hoodie"]}]}
If nothing is mentioned, return {"objects": []}."""

ALLOWED_ACTIVITIES = {"entering", "leaving", "parked", "moving", "standing", "loitering", "climbing",
                      "delivering", "inspecting", "tampering", "running", "left"}
PLACE_WORDS = {"gate", "garage", "fence", "shed", "door", "porch", "driveway", "yard", "lawn",
               "backyard", "house", "road", "path", "dock", "area", "property", "line", "tool",
               "main", "south", "north", "front", "street", "window", "wall", "drone"}
_LABEL_TO_TYPE = {**{l: "vehicle" for l in VEHICLE_WORDS.values()},
                  **{l: "person" for l in PERSON_WORDS.values()},
                  **{l: "animal" for l in ANIMAL_WORDS.values()}, "package": "package"}


class LLMParser:
    """LLM proposes objects; each one is then *grounded* against the description text.

    Small local models (3B) hallucinate details: genders, colours, places-as-objects.
    So an LLM object is kept only if its label is in the text and isn't a place, and
    each attribute (colour, make, model, clothing) is kept only if that word is in the
    text. The rule parser's reading is then merged in to fill anything the LLM missed.
    """
    name = "llm"

    def __init__(self, fallback: Optional[RuleParser] = None):
        self.fallback = fallback or RuleParser()
        self._cache: dict[str, list[dict]] = {}

    def _ask(self, description: str) -> list[dict]:
        key = description.strip().lower()
        if key not in self._cache:
            msg = llm.chat([{"role": "system", "content": _SYSTEM},
                            {"role": "user", "content": description}], fmt=_LLM_SCHEMA)
            objs = json.loads(msg["content"]).get("objects", [])
            self._cache[key] = [o for o in objs if isinstance(o, dict)]
        return self._cache[key]

    def parse(self, frame: Frame) -> Detection:
        rule_det = self.fallback.parse(frame)
        try:
            raw = self._ask(frame.description)
        except Exception as exc:  # bad JSON, connection errors, ...
            log.warning("LLM parse failed for frame %s (%s); using rules", frame.frame_id, exc)
            return rule_det
        # ground against the text with negated objects removed: "no people" grounds nothing
        words = set(_TOKEN.findall(strip_negated(frame.description).lower().replace("f-150", "f150")))
        words |= {COLOR_NORM.get(w, w) for w in words} | {singular(w) for w in words}
        proposed = [o for o in (self._ground(r, frame.zone, words) for r in raw) if o is not None]
        objects = self._merge(proposed, rule_det.objects)
        return Detection(frame_id=frame.frame_id, objects=objects,
                         activity=_primary_activity(objects), source="llm")

    @staticmethod
    def _ground(raw: dict, zone: str, words: set[str]) -> Optional[DetectedObject]:
        def clean(v):
            if not isinstance(v, str):
                return None
            v = v.strip().lower().replace("_", " ")
            return v if v and v not in {"null", "none", "unknown", "n/a"} else None

        typ = clean(raw.get("type"))
        label = clean(raw.get("label")) or typ
        if typ not in {"person", "vehicle", "animal", "package"} or not label:
            return None
        label = label.split()[-1]
        label = {"pickup": "truck", "parcel": "package", "individual": "person", "people": "group"}.get(label, label)
        if label in PLACE_WORDS:
            return None
        type_words = {"vehicle": VEHICLE_WORDS, "person": PERSON_WORDS,
                      "animal": ANIMAL_WORDS, "package": PACKAGE_WORDS}[typ]
        # a generic label ("vehicle") still needs some word of that type in the text
        in_text = label in words or label + "s" in words or any(
            w in words for w, l in _ALL_NOUNS.items() if l == label) or (
            label == typ and any(w in words for w in type_words))
        if not in_text:
            if typ == "person" and any(w in words for w in PERSON_WORDS):
                label = "person"           # "woman" invented for "someone" -> generic person
            else:
                return None
        if _LABEL_TO_TYPE.get(label, typ) != typ:
            return None

        color = clean(raw.get("color"))
        color = COLOR_NORM.get(color, color) if color else None
        make, model = clean(raw.get("make")), clean(raw.get("model"))
        if model and model.replace("-", "").replace(" ", "") in MODELS:
            make_n, model, _ = MODELS[model.replace("-", "").replace(" ", "")]
            make = make or make_n.lower()
        attrs = []
        for a in raw.get("attributes") or []:
            for w in (clean(a) or "").split():
                if w in words and w in CLOTHING and w not in attrs:
                    attrs.append(w)
        activity = clean(raw.get("activity"))
        return DetectedObject(
            type=typ, label=label, zone=zone,
            color=color if color in words and color in COLORS | {"gray"} else None,
            make=MAKES.get(make) if make and make in words and make in MAKES else None,
            model=model if model and model.lower().replace(" ", "") in words | {"model3"} else None,
            activity=activity if activity in ALLOWED_ACTIVITIES else None,
            attributes=attrs)

    @staticmethod
    def _merge(proposed: list[DetectedObject], ruled: list[DetectedObject]) -> list[DetectedObject]:
        """Pair each LLM object with the rule parser's reading of the same mention.

        Captions from real video ("several cars and trucks ..., including a yellow car")
        mention the same thing generically and specifically, and the LLM often lists one
        "person" per person in "a group of people". So pairing needs compatible labels,
        prefers the closest match, and drops objects that only repeat one already kept.
        """
        attrs = ("color", "make", "model")

        def labels_ok(a: DetectedObject, b: DetectedObject) -> bool:
            return a.label == b.label or a.label in _GENERIC or b.label in _GENERIC

        def attrs_ok(a: DetectedObject, b: DetectedObject) -> bool:
            return all(getattr(a, f) is None or getattr(b, f) is None or getattr(a, f) == getattr(b, f)
                       for f in attrs)

        def same_thing(a: DetectedObject, b: DetectedObject) -> bool:
            return a.type == b.type and labels_ok(a, b) and attrs_ok(a, b)

        out: list[DetectedObject] = []
        remaining = list(ruled)
        for p in proposed:
            cands = [r for r in remaining if same_thing(p, r)]
            # closest reading first: same label, then most attributes in common
            match = max(cands, key=lambda r: (r.label == p.label,
                                              sum(getattr(r, f) is not None and getattr(r, f) == getattr(p, f)
                                                  for f in attrs)), default=None)
            if match is None:
                if not any(same_thing(p, o) for o in out):
                    out.append(p)
                continue
            remaining.remove(match)
            for f in attrs:
                if getattr(p, f) is None:
                    setattr(p, f, getattr(match, f))
            if (p.label in _GENERIC and match.label not in _GENERIC) or (p.label, match.label) == ("person", "group"):
                p.label = match.label
            p.attributes += [a for a in match.attributes if a not in p.attributes]
            p.activity = p.activity or match.activity
            out.append(p)
        # objects only the rules found; a colourless "cars" next to a kept "yellow car" is the same mention
        for r in remaining:
            if r.color is None and any(same_thing(r, o) and o.color for o in out):
                continue
            out.append(r)
        return out


def get_parser(use_llm: Optional[bool] = None):
    return LLMParser() if llm.llm_enabled(use_llm) else RuleParser()

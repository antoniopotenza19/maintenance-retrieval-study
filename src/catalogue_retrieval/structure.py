"""Activity-object-state frames and structured catalogue matching.

A description such as ``"repl brg on pump 3 and aligned motor"`` is split into
clauses, and each clause is reduced to a small frame::

    Frame(actions=["replace"], objects=["bearing", "pump"], not_done=False)
    Frame(actions=["align"],   objects=["motor"],           not_done=False)

The second clause has an object; had it none ("replaced bearing and aligned"),
it would inherit the object of the previous clause. A clause with an object
and no action inherits the previous action ("replaced belt and pulley").

Catalogue entries carry structured attributes (``action``, ``object``,
``family``). The :class:`StructuredMatcher` scores an entry by how many of its
attributes a frame confirms. It is a transparent knowledge component: every
score can be traced back to the matched attributes, and it never invents an
action or an object that the text does not mention.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .data import CatalogueEntry
from .lexicon import Lexicon
from .text import normalize, tokens

#: clause separators, applied to the normalised text (punctuation is split first)
_CONNECTIVES = frozenset({"and", "then", "plus", "also", "after", "before", "followed"})
_PUNCT_SPLIT = re.compile(r"[,;.+&]|\s-\s")


@dataclass
class Frame:
    text: str
    actions: List[str] = field(default_factory=list)
    objects: List[str] = field(default_factory=list)
    not_done: bool = False
    partial: bool = False
    inherited: Tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.actions and not self.objects


def split_clauses(text: str) -> List[str]:
    """Split a description at punctuation and coordinating connectives."""
    clauses: List[str] = []
    for chunk in _PUNCT_SPLIT.split(text):
        words = normalize(chunk).split()
        current: List[str] = []
        for w in words:
            if w in _CONNECTIVES:
                if current:
                    clauses.append(" ".join(current))
                current = []
            else:
                current.append(w)
        if current:
            clauses.append(" ".join(current))
    return clauses


def parse_frames(text: str, lexicon: Lexicon) -> List[Frame]:
    """Frames of a description, with action/object inheritance between clauses."""
    frames: List[Frame] = []
    for clause in split_clauses(text):
        raw = normalize(clause).split()
        canon = lexicon.canonicalize(tokens(clause))
        frame = Frame(
            text=clause,
            actions=lexicon.terms_of(canon, "action"),
            objects=lexicon.terms_of(canon, "object"),
            not_done=lexicon.has_marker(raw, "not_done"),
            partial=lexicon.has_marker(raw, "partial"),
        )
        if frames:
            prev = frames[-1]
            inherited = []
            if frame.actions and not frame.objects and prev.objects:
                frame.objects = list(prev.objects)
                inherited.append("object")
            elif frame.objects and not frame.actions and prev.actions:
                frame.actions = list(prev.actions)
                inherited.append("action")
            frame.inherited = tuple(inherited)
            # a marker written once ("to be replaced and aligned") covers the coordination
            if prev.not_done and "action" in inherited:
                frame.not_done = True
        frames.append(frame)
    return [f for f in frames if not f.empty] or frames[:1]


def _split(value: Optional[str]) -> Tuple[str, ...]:
    if not value:
        return ()
    return tuple(v.strip() for v in str(value).split("|") if v.strip())


@dataclass
class Match:
    entry_id: str
    score: float
    clause: int
    reason: str


class StructuredMatcher:
    """Ranks catalogue entries by agreement with the frames of a description.

    ======================================  =====
    agreement                               score
    ======================================  =====
    action and object                       1.00
    action and object family                0.60
    object only (action missing in text)    0.40
    action only, entry without an object    0.35
    ======================================  =====

    The family of an object comes from the ``family`` attribute of the
    catalogue entries that mention it, i.e. from the catalogue itself.
    """

    def __init__(self, catalogue: Sequence[CatalogueEntry], lexicon: Lexicon):
        self.lexicon = lexicon
        self.entries = list(catalogue)
        self.order = {e.id: i for i, e in enumerate(self.entries)}
        self._actions: Dict[str, Tuple[str, ...]] = {}
        self._objects: Dict[str, Tuple[str, ...]] = {}
        self._family: Dict[str, Tuple[str, ...]] = {}
        object_family: Dict[str, set] = {}
        for e in self.entries:
            a = tuple(" ".join(lexicon.canonicalize(tokens(x))) for x in _split(e.attributes.get("action")))
            o = tuple(" ".join(lexicon.canonicalize(tokens(x))) for x in _split(e.attributes.get("object")))
            f = _split(e.attributes.get("family"))
            self._actions[e.id], self._objects[e.id], self._family[e.id] = a, o, f
            for obj in o:
                object_family.setdefault(obj, set()).update(f)
        self.object_family = {k: tuple(sorted(v)) for k, v in object_family.items()}

    def families(self, obj: str) -> Tuple[str, ...]:
        return self.object_family.get(obj, ())

    def match_frame(self, frame: Frame) -> List[Tuple[str, float, str]]:
        acts = set(frame.actions)
        objs = set(frame.objects)
        fams = {f for o in objs for f in self.families(o)}
        out = []
        for e in self.entries:
            ea, eo, ef = set(self._actions[e.id]), set(self._objects[e.id]), set(self._family[e.id])
            a_ok = bool(acts & ea)
            o_ok = bool(objs & eo)
            if a_ok and o_ok:
                out.append((e.id, 1.00, "action+object"))
            elif a_ok and eo and fams & ef:
                # same family, different object: plausible but weaker
                out.append((e.id, 0.60, "action+family"))
            elif o_ok and not acts:
                out.append((e.id, 0.40, "object-only"))
            elif a_ok and not eo:
                out.append((e.id, 0.35, "action-only"))
        return out

    def search(self, text: str, k: int = 10, frames: Optional[List[Frame]] = None) -> List[Match]:
        frames = frames if frames is not None else parse_frames(text, self.lexicon)
        best: Dict[str, Match] = {}
        for ci, frame in enumerate(frames):
            for eid, score, reason in self.match_frame(frame):
                m = best.get(eid)
                if m is None or score > m.score:
                    best[eid] = Match(eid, score, ci, reason)
        ranked = sorted(best.values(), key=lambda m: (-m.score, m.clause, self.order[m.entry_id]))
        return ranked[:k]

    def attributes(self, entry_id: str) -> Dict[str, Tuple[str, ...]]:
        return {
            "action": self._actions.get(entry_id, ()),
            "object": self._objects.get(entry_id, ()),
            "family": self._family.get(entry_id, ()),
        }

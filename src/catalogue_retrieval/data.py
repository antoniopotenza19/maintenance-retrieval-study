"""Data model shared by datasets, retrieval components and evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence


@dataclass(frozen=True)
class CatalogueEntry:
    """One task of the controlled catalogue.

    ``attributes`` holds the structured description used by the knowledge
    component, for example ``{"action": "replace", "object": "bearing",
    "family": "rotating"}``. ``aliases`` are curated alternative names; they
    are only used by configurations that enable catalogue synonyms.
    """

    id: str
    title: str
    aliases: tuple = ()
    attributes: Mapping[str, str] = field(default_factory=dict)
    generic: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["aliases"] = list(self.aliases)
        d["attributes"] = dict(self.attributes)
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "CatalogueEntry":
        return cls(
            id=str(d["id"]),
            title=str(d["title"]),
            aliases=tuple(d.get("aliases", ())),
            attributes=dict(d.get("attributes", {})),
            generic=bool(d.get("generic", False)),
        )


@dataclass(frozen=True)
class Request:
    """A short description written by a technician.

    ``labels`` is the set of catalogue entries that the description reports.
    An empty set means that no catalogue entry applies (out-of-catalogue work,
    an observation without a performed task, or an out-of-scope utterance);
    the expected behaviour is then to propose nothing.
    ``group`` identifies the unit that must never be split between the
    historical memory and the evaluated requests (a work order, a
    conversation, a duplicated text).
    """

    id: str
    text: str
    labels: FrozenSet[str]
    group: str
    meta: Mapping[str, object] = field(default_factory=dict)

    @property
    def in_scope(self) -> bool:
        return bool(self.labels)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "labels": sorted(self.labels),
            "group": self.group,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "Request":
        return cls(
            id=str(d["id"]),
            text=str(d["text"]),
            labels=frozenset(d.get("labels", ())),
            group=str(d["group"]),
            meta=dict(d.get("meta", {})),
        )


@dataclass
class Dataset:
    """A catalogue plus the requests evaluated against it."""

    name: str
    catalogue: List[CatalogueEntry]
    requests: List[Request]
    description: str = ""

    def entry(self, entry_id: str) -> CatalogueEntry:
        return self._by_id()[entry_id]

    def _by_id(self) -> Dict[str, CatalogueEntry]:
        cache = getattr(self, "_cache", None)
        if cache is None:
            cache = {e.id: e for e in self.catalogue}
            object.__setattr__(self, "_cache", cache)
        return cache

    def validate(self) -> None:
        ids = [e.id for e in self.catalogue]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.name}: duplicated catalogue ids")
        known = set(ids)
        rids = [r.id for r in self.requests]
        if len(rids) != len(set(rids)):
            raise ValueError(f"{self.name}: duplicated request ids")
        for r in self.requests:
            unknown = set(r.labels) - known
            if unknown:
                raise ValueError(f"{self.name}: request {r.id} has unknown labels {sorted(unknown)}")

    # ------------------------------------------------------------------ io
    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "catalogue.json").write_text(
            json.dumps([e.to_dict() for e in self.catalogue], indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with (directory / "requests.jsonl").open("w", encoding="utf-8") as fh:
            for r in self.requests:
                fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, directory, name: Optional[str] = None) -> "Dataset":
        directory = Path(directory)
        catalogue = [
            CatalogueEntry.from_dict(d)
            for d in json.loads((directory / "catalogue.json").read_text(encoding="utf-8"))
        ]
        requests = [
            Request.from_dict(json.loads(line))
            for line in (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ds = cls(name=name or directory.name, catalogue=catalogue, requests=requests)
        ds.validate()
        return ds


def label_counts(requests: Iterable[Request]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in requests:
        for lab in r.labels:
            counts[lab] = counts.get(lab, 0) + 1
    return counts


def groups_of(requests: Sequence[Request]) -> List[str]:
    return sorted({r.group for r in requests})

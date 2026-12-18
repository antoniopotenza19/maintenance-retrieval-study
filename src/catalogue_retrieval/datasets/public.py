"""Loaders for public datasets, read from a local copy.

The data are not redistributed with this repository. ``scripts/fetch_data.py``
downloads them from their official repositories at a pinned commit and checks
their SHA-256 digests.

CLINC150 (Larson et al., 2019; CC BY 3.0)
    Short user utterances, 150 intents, plus out-of-scope utterances. Used as a
    public proxy for *catalogue retrieval with abstention*: each intent is a
    catalogue entry, training utterances are the historical memory, and
    out-of-scope test utterances should receive no suggestion.

MaintIE (Bikaun et al., 2024; MIT)
    Real maintenance work-order short texts with fine-grained entity
    annotation. We derive an *activity identification* task: the catalogue is
    the 16 activity classes of the MaintIE scheme, the expected entries of a
    text are the activity classes annotated in it (possibly several), and a
    text without any annotated activity (an observation such as "pump
    leaking") should receive no suggestion.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from ..data import CatalogueEntry, Dataset, Request
from ..text import normalize

# ============================================================================ CLINC150


def load_clinc150(root) -> Dict[str, Dataset]:
    """Return ``{"val": Dataset, "test": Dataset}`` plus the training memory.

    Each split contains its in-scope and its out-of-scope utterances. The
    training utterances (in-scope only) are returned as the requests of
    ``"train"``; they are used as memory, never evaluated.
    """
    path = Path(root) / "data" / "data_full.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    intents = sorted({intent for _, intent in raw["train"]})
    catalogue = [CatalogueEntry(f"I{i:03d}", name.replace("_", " "), (), {"intent": name}) for i, name in enumerate(intents)]
    ids = {e.attributes["intent"]: e.id for e in catalogue}
    out: Dict[str, Dataset] = {}
    for split in ("train", "val", "test"):
        reqs: List[Request] = []
        for n, (text, intent) in enumerate(raw[split]):
            reqs.append(Request(f"{split}-{n:05d}", text, frozenset({ids[intent]}), f"{split}-{n:05d}", {"kind": "in_scope"}))
        if split != "train":
            for n, (text, _intent) in enumerate(raw[f"oos_{split}"]):
                rid = f"{split}-oos-{n:04d}"
                reqs.append(Request(rid, text, frozenset(), rid, {"kind": "out_of_scope"}))
        out[split] = Dataset(f"clinc150-{split}", catalogue, reqs, "CLINC150 data_full")
        out[split].validate()
    return out


# ============================================================================ MaintIE

#: MaintIE activity class -> canonical actions of the engine lexicon.
#: Written from the class names and example terms of the MaintIE scheme; it is
#: the structured knowledge used by the ``structure`` channel.
MAINTIE_ACTIONS: Dict[str, str] = {
    "Adjust": "adjust|align|tighten",
    "Calibrate": "calibrate",
    "Diagnose": "diagnose|test",
    "Inspect": "inspect",
    "Replace": "replace",
    "Repair": "repair|overhaul|weld",
    "Service": "clean|lubricate|service|refill|drain",
    "Admin": "",
    "Assemble": "install|reassemble",
    "Isolate": "isolate",
    "Measure": "measure",
    "Modify": "modify",
    "Move": "move|remove",
    "Operate": "operate",
    "Perform": "",
    "Teamwork": "assist",
}

_ROW = re.compile(r"^\|\s*Activity\s*/\s*(\w+)\s*/\s*(\w+)\s*\|([^|]*)\|([^|]*)\|")


def maintie_scheme_terms(root) -> Dict[str, Tuple[str, ...]]:
    """Example terms of each activity class, parsed from the scheme table."""
    terms: Dict[str, Tuple[str, ...]] = {}
    for line in (Path(root) / "SCHEME.md").read_text(encoding="utf-8").splitlines():
        m = _ROW.match(line)
        if m:
            leaf = m.group(2)
            examples = tuple(t.strip() for t in m.group(4).split(",") if t.strip() and t.strip() != "-")
            terms[leaf] = examples
    return terms


def _split_camel(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def load_maintie(root) -> Dataset:
    root = Path(root)
    raw = json.loads((root / "data" / "gold_release.json").read_text(encoding="utf-8"))
    examples = maintie_scheme_terms(root)
    catalogue = []
    for leaf, actions in MAINTIE_ACTIONS.items():
        parent = "maintenance" if leaf in ("Adjust", "Calibrate", "Diagnose", "Inspect", "Replace", "Repair", "Service") else "supporting"
        catalogue.append(
            CatalogueEntry(
                f"A-{leaf}",
                _split_camel(leaf),
                examples.get(leaf, ()),
                {"action": actions, "family": parent},
            )
        )
    known = {e.id for e in catalogue}
    reqs: List[Request] = []
    group_of: Dict[str, str] = {}
    for n, doc in enumerate(raw):
        text = doc["text"].replace("<id>", " ").strip()
        text = re.sub(r"\s+", " ", text)
        labels = set()
        for ent in doc["entities"]:
            parts = ent["type"].split("/")
            if parts[0] == "Activity" and len(parts) == 3:
                labels.add(f"A-{parts[2]}")
        labels &= known
        key = normalize(text)
        group = group_of.setdefault(key, f"g{len(group_of):04d}")
        kind = "multi" if len(labels) > 1 else ("single" if labels else "no_activity")
        reqs.append(Request(f"m{n:04d}", text, frozenset(labels), group, {"kind": kind}))
    ds = Dataset("maintie-activity", catalogue, reqs, "MaintIE gold release, activity classes")
    ds.validate()
    return ds

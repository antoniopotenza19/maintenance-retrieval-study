"""The configurations compared in the study.

These definitions were fixed on the synthetic *development* collection
(seed 2026) and then frozen before any run on the synthetic test collection,
MaintIE or CLINC150. ``FROZEN`` lists their names; the experiment runner
refuses unknown names so that a result can always be traced to one of them.

Naming:

* ``T`` titles only, no vocabulary; ``V`` + technical vocabulary;
  ``S`` + curated catalogue aliases; ``H`` + historical descriptions of other
  groups (memory).
* ``K`` structured activity-object matching (needs ``V``).
* ``L`` RRF of BM25 and character n-grams; ``KL`` RRF of K, BM25 and n-grams.
* ``R`` the rule-based reference: K with clarification questions plus at most
  one lexical alternative agreed by BM25 and n-grams, held while a question is
  pending. It mirrors the structure of the operational system of the
  industrial study without reproducing its rules.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from .pipeline import AdaptiveConsensus, Policy, RetrieverConfig, System
from .rerank import FrameOverlapReranker, NearestFormReranker

PROFILES: Dict[str, Dict[str, bool]] = {
    "T": dict(vocabulary=False, aliases=False, memory=False),
    "V": dict(vocabulary=True, aliases=False, memory=False),
    "VS": dict(vocabulary=True, aliases=True, memory=False),
    "VSH": dict(vocabulary=True, aliases=True, memory=True),
    "H": dict(vocabulary=False, aliases=False, memory=True),
}


def lexical(kind: str, profile: str) -> System:
    name = f"{kind}-{profile}"
    return System(name, RetrieverConfig(name, channels=(kind,), **PROFILES[profile]))


def _lex_pair(profile: str = "VSH") -> RetrieverConfig:
    return RetrieverConfig("L", channels=("bm25", "ngram"), **PROFILES[profile])


def reference(hold: bool = True) -> System:
    base = System("K-clar", RetrieverConfig("K", channels=("structure",), vocabulary=True, aliases=True), Policy(clarify=True))
    return AdaptiveConsensus("R-wait" if hold else "R", base, _lex_pair(), hold_on_question=hold)


BUILDERS: Dict[str, Callable[[], System]] = {}
for _kind in ("bm25", "tfidf", "ngram"):
    for _profile in ("T", "V", "VS", "VSH", "H"):
        BUILDERS[f"{_kind}-{_profile}"] = (lambda k=_kind, p=_profile: lexical(k, p))

BUILDERS.update({
    "L-VSH": lambda: System("L-VSH", _lex_pair("VSH")),
    "L-H": lambda: System("L-H", _lex_pair("H")),
    "K-V": lambda: System("K-V", RetrieverConfig("K-V", channels=("structure",), vocabulary=True, aliases=False)),
    "KL-VSH": lambda: System("KL-VSH", RetrieverConfig("KL-VSH", channels=("structure", "bm25", "ngram"), **PROFILES["VSH"])),
    "KL-VSH-clar": lambda: System(
        "KL-VSH-clar",
        RetrieverConfig("KL-VSH", channels=("structure", "bm25", "ngram"), **PROFILES["VSH"]),
        Policy(clarify=True),
    ),
    "K-clar": lambda: System("K-clar", RetrieverConfig("K", channels=("structure",), vocabulary=True, aliases=True), Policy(clarify=True)),
    "R-wait": lambda: reference(hold=True),
    "R": lambda: reference(hold=False),
    "R-wait+frame": lambda: FrameOverlapReranker("R-wait+frame", reference(hold=True)),
    "R-wait+nearest": lambda: NearestFormReranker("R-wait+nearest", reference(hold=True)),
})

FROZEN: Tuple[str, ...] = tuple(BUILDERS)


def build(name: str) -> System:
    if name not in BUILDERS:
        raise KeyError(f"{name!r} is not one of the frozen configurations")
    return BUILDERS[name]()

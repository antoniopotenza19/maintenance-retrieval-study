"""Contextual reranking of a fixed short list.

A reranker only permutes the proposals of an existing decision. It cannot add
or remove entries, so coverage within the list, list length, abstentions and
questions are unchanged by construction: the comparison isolates the first
position. Lists with a pending question are left untouched.

Two transparent rerankers are provided:

* :class:`FrameOverlapReranker` - the share of an entry's structured
  attributes (action, object, family) that the description mentions;
* :class:`NearestFormReranker` - the highest character n-gram cosine between
  the description and any text of the entry (title, aliases, historical
  descriptions of other groups).

Neural rerankers (bi-encoders, cross-encoders) plug into the same interface
through a scoring function; none is shipped because the public repository has
no third-party dependencies.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

from .index import make_index
from .pipeline import Decision, System
from .structure import StructuredMatcher


class Reranker(System):
    def __init__(self, name: str, base: System):
        super().__init__(name, base.config, base.policy)
        self.base = base

    def fit(self, catalogue, lexicon, memory):
        self.base.fit(catalogue, lexicon, memory)
        self.retriever = self.base.retriever
        self._fit_scorer(catalogue, lexicon)
        return self

    def _fit_scorer(self, catalogue, lexicon) -> None:  # pragma: no cover - hook
        pass

    def score(self, text: str, entries: Sequence[str]) -> Dict[str, float]:  # pragma: no cover
        raise NotImplementedError

    def decide(self, text: str) -> Decision:
        d = self.base.decide(text)
        if d.asks or len(d.proposals) < 2:
            return d
        scores = self.score(text, d.proposals)
        order = {e: i for i, e in enumerate(d.proposals)}
        d.proposals = sorted(d.proposals, key=lambda e: (-scores.get(e, 0.0), order[e]))
        return d


class FrameOverlapReranker(Reranker):
    def _fit_scorer(self, catalogue, lexicon) -> None:
        self.matcher = StructuredMatcher(catalogue, self.retriever.lexicon)

    def score(self, text: str, entries: Sequence[str]) -> Dict[str, float]:
        toks = set(self.retriever.analyze(text))
        out = {}
        for e in entries:
            attrs = self.matcher.attributes(e)
            terms = [t for values in attrs.values() for t in values]
            words = [w for t in terms for w in t.split()]
            out[e] = (sum(1 for w in words if w in toks) / len(words)) if words else 0.0
        return out


class NearestFormReranker(Reranker):
    def _fit_scorer(self, catalogue, lexicon) -> None:
        r = self.retriever
        units = []
        for entry in catalogue:
            for t in r.entry_texts(entry):
                units.append((entry.id, r.analyze(t)))
            for form in r.memory_forms.get(entry.id, []):
                units.append((entry.id, form))
        self.index = make_index("ngram").fit(units)

    def score(self, text: str, entries: Sequence[str]) -> Dict[str, float]:
        ranked = dict(self.index.search(self.retriever.analyze(text), k=len(self.index.entry_order)))
        return {e: ranked.get(e, 0.0) for e in entries}


class FunctionReranker(Reranker):
    """Wraps any ``score(text, entries) -> {entry: score}`` callable."""

    def __init__(self, name: str, base: System, fn: Callable[[str, Sequence[str]], Dict[str, float]]):
        super().__init__(name, base)
        self.fn = fn

    def score(self, text: str, entries: Sequence[str]) -> Dict[str, float]:
        return self.fn(text, entries)

"""Sparse lexical indexes: BM25, TF-IDF with cosine similarity, character n-grams.

All three share one structure. The indexed *units* are token lists, each
attached to a catalogue entry. A unit can be a whole entry (title, aliases and
historical forms concatenated) or one single form; in the second case an entry
receives the maximum score of its units (nearest-form matching). Scores are
computed through an inverted index, so the cost of a query depends only on the
postings of its own terms.

Ties are broken by the order in which entries were first indexed, which is
the catalogue order and never depends on the expected labels.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

from .text import char_ngrams

Ranking = List[Tuple[str, float]]


class SparseIndex:
    """Base class. Subclasses implement :meth:`_unit_weights` and :meth:`_score`."""

    name = "sparse"

    def __init__(self, features: str = "word", n_min: int = 3, n_max: int = 5):
        if features not in ("word", "char"):
            raise ValueError("features must be 'word' or 'char'")
        self.features = features
        self.n_min = n_min
        self.n_max = n_max
        self.unit_entry: List[str] = []
        self.entry_order: Dict[str, int] = {}
        self.postings: Dict[str, List[Tuple[int, float]]] = {}
        self.df: Dict[str, int] = {}
        self.n_units = 0

    # ------------------------------------------------------------------ features
    def featurize(self, toks: Sequence[str]) -> List[str]:
        if self.features == "char":
            return char_ngrams(toks, self.n_min, self.n_max)
        return list(toks)

    # ------------------------------------------------------------------ build
    def fit(self, units: Iterable[Tuple[str, Sequence[str]]]) -> "SparseIndex":
        """Index ``(entry_id, tokens)`` pairs."""
        bags: List[Counter] = []
        self.unit_entry = []
        self.entry_order = {}
        for entry_id, toks in units:
            if entry_id not in self.entry_order:
                self.entry_order[entry_id] = len(self.entry_order)
            feats = self.featurize(toks)
            if not feats:
                continue
            self.unit_entry.append(entry_id)
            bags.append(Counter(feats))
        self.n_units = len(bags)
        df: Counter = Counter()
        for bag in bags:
            df.update(bag.keys())
        self.df = dict(df)
        self._prepare(bags)
        postings: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for u, bag in enumerate(bags):
            for term, weight in self._unit_weights(u, bag).items():
                postings[term].append((u, weight))
        self.postings = dict(postings)
        return self

    def _prepare(self, bags: List[Counter]) -> None:  # pragma: no cover - hook
        pass

    def _unit_weights(self, u: int, bag: Counter) -> Dict[str, float]:  # pragma: no cover
        raise NotImplementedError

    def _query_weights(self, bag: Counter) -> Dict[str, float]:  # pragma: no cover
        raise NotImplementedError

    # ------------------------------------------------------------------ search
    def search(self, toks: Sequence[str], k: int = 10) -> Ranking:
        """Entries with a positive score, best first, at most ``k``."""
        feats = self.featurize(toks)
        if not feats or not self.n_units:
            return []
        q = self._query_weights(Counter(feats))
        unit_scores: Dict[int, float] = defaultdict(float)
        for term, qw in q.items():
            for u, w in self.postings.get(term, ()):
                unit_scores[u] += qw * w
        entry_scores: Dict[str, float] = {}
        for u, s in unit_scores.items():
            if s <= 0:
                continue
            e = self.unit_entry[u]
            if s > entry_scores.get(e, 0.0):
                entry_scores[e] = s
        ranked = sorted(entry_scores.items(), key=lambda kv: (-kv[1], self.entry_order[kv[0]]))
        return ranked[:k]


class BM25Index(SparseIndex):
    """Okapi BM25 with the non-negative IDF ``ln(1 + (N - df + 0.5)/(df + 0.5))``.

    Repeated query terms are counted once, as is usual for short queries.
    """

    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, **kw):
        super().__init__(**kw)
        self.k1 = k1
        self.b = b
        self._lengths: List[int] = []
        self._avgdl = 1.0

    def _prepare(self, bags: List[Counter]) -> None:
        self._lengths = [sum(bag.values()) for bag in bags]
        self._avgdl = (sum(self._lengths) / len(self._lengths)) if self._lengths else 1.0

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n_units - df + 0.5) / (df + 0.5))

    def _unit_weights(self, u: int, bag: Counter) -> Dict[str, float]:
        norm = self.k1 * (1.0 - self.b + self.b * self._lengths[u] / self._avgdl)
        return {t: tf * (self.k1 + 1.0) / (tf + norm) for t, tf in bag.items()}

    def _query_weights(self, bag: Counter) -> Dict[str, float]:
        return {t: self.idf(t) for t in bag if t in self.df}


class TfidfIndex(SparseIndex):
    """Sub-linear TF-IDF, ``(1 + ln tf) * (1 + ln((N + 1)/(df + 1)))``, cosine-normalised."""

    name = "tfidf"

    def idf(self, term: str) -> float:
        return 1.0 + math.log((self.n_units + 1.0) / (self.df.get(term, 0) + 1.0))

    def _vector(self, bag: Counter) -> Dict[str, float]:
        vec = {t: (1.0 + math.log(tf)) * self.idf(t) for t, tf in bag.items()}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def _unit_weights(self, u: int, bag: Counter) -> Dict[str, float]:
        return self._vector(bag)

    def _query_weights(self, bag: Counter) -> Dict[str, float]:
        known = Counter({t: c for t, c in bag.items() if t in self.df})
        if not known:
            return {}
        # normalise over the full query so that unknown features still lower similarity
        vec = {t: (1.0 + math.log(tf)) * self.idf(t) for t, tf in bag.items()}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: vec[t] / norm for t in known}


def make_index(kind: str, **kw) -> SparseIndex:
    """``bm25``, ``tfidf`` (word unigrams) or ``ngram`` (character 3-5 grams, TF-IDF)."""
    if kind == "bm25":
        return BM25Index(**kw)
    if kind == "tfidf":
        return TfidfIndex(features="word", **kw)
    if kind == "ngram":
        return TfidfIndex(features="char", **kw)
    raise ValueError(f"unknown index kind {kind!r}")

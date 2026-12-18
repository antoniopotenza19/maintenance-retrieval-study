"""Technical vocabulary: canonical terms, their variants and their categories.

A :class:`Lexicon` maps surface variants (inflections, abbreviations, common
misspellings, informal phrasings) to one canonical term. The same mapping is
applied to queries and to every indexed text, so it acts as a shared technical
vocabulary rather than as query expansion. Each canonical term carries a
category (``action``, ``object``, ``state`` ...) that the structured matcher
in :mod:`catalogue_retrieval.structure` uses.

The lexicon file format is JSON::

    {
      "name": "generic-maintenance-en",
      "terms": [
        {"canonical": "replace", "category": "action",
         "variants": ["replaced", "change out", "c/o"]}
      ],
      "markers": {"not_done": ["to be", "needs"]}
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .text import tokens as _tokens


@dataclass
class Lexicon:
    name: str = "empty"
    #: variant token tuple -> canonical token tuple
    _variants: Dict[Tuple[str, ...], Tuple[str, ...]] = field(default_factory=dict)
    #: canonical term -> category
    categories: Dict[str, str] = field(default_factory=dict)
    #: marker kind -> list of token tuples
    markers: Dict[str, List[Tuple[str, ...]]] = field(default_factory=dict)
    _max_len: int = 1

    # ------------------------------------------------------------------ build
    @classmethod
    def from_dict(cls, data: Mapping) -> "Lexicon":
        lex = cls(name=str(data.get("name", "lexicon")))
        for term in data.get("terms", []):
            lex.add(term["canonical"], term.get("variants", []), term.get("category", "other"))
        for kind, phrases in data.get("markers", {}).items():
            lex.markers[kind] = [tuple(_tokens(p, stopwords=())) for p in phrases if _tokens(p, stopwords=())]
        return lex

    @classmethod
    def load(cls, path) -> "Lexicon":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def add(self, canonical: str, variants: Iterable[str], category: str = "other") -> None:
        canon = tuple(_tokens(canonical))
        if not canon:
            raise ValueError(f"empty canonical term: {canonical!r}")
        self.categories[" ".join(canon)] = category
        for variant in list(variants) + [canonical]:
            key = tuple(_tokens(variant))
            if not key:
                continue
            previous = self._variants.get(key)
            if previous is not None and previous != canon:
                raise ValueError(f"variant {variant!r} maps to both {previous} and {canon}")
            self._variants[key] = canon
            self._max_len = max(self._max_len, len(key))

    # ------------------------------------------------------------------ use
    def __len__(self) -> int:
        return len(self._variants)

    @property
    def is_empty(self) -> bool:
        return not self._variants

    def canonicalize(self, toks: Sequence[str]) -> List[str]:
        """Replace every known variant by its canonical form, longest match first."""
        if not self._variants:
            return list(toks)
        out: List[str] = []
        i = 0
        n = len(toks)
        while i < n:
            for length in range(min(self._max_len, n - i), 0, -1):
                canon = self._variants.get(tuple(toks[i : i + length]))
                if canon is not None:
                    out.extend(canon)
                    i += length
                    break
            else:
                out.append(toks[i])
                i += 1
        return out

    def category(self, term: str) -> Optional[str]:
        return self.categories.get(term)

    def terms_of(self, toks: Sequence[str], category: str) -> List[str]:
        """Canonical terms of one category found in an already canonical sequence."""
        found: List[str] = []
        joined = list(toks)
        for term, cat in self.categories.items():
            if cat != category:
                continue
            parts = term.split()
            for i in range(len(joined) - len(parts) + 1):
                if joined[i : i + len(parts)] == parts:
                    found.append(term)
                    break
        # keep the order of appearance in the text
        found.sort(key=lambda t: _first_index(joined, t.split()))
        return found

    def has_marker(self, toks: Sequence[str], kind: str) -> bool:
        for phrase in self.markers.get(kind, []):
            for i in range(len(toks) - len(phrase) + 1):
                if tuple(toks[i : i + len(phrase)]) == phrase:
                    return True
        return False

    def variants_of(self, canonical: str) -> List[str]:
        canon = tuple(_tokens(canonical))
        return [" ".join(v) for v, c in self._variants.items() if c == canon and v != canon]


def _first_index(seq: Sequence[str], parts: Sequence[str]) -> int:
    for i in range(len(seq) - len(parts) + 1):
        if list(seq[i : i + len(parts)]) == list(parts):
            return i
    return len(seq)


EMPTY = Lexicon()

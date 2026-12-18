"""Text normalisation and tokenisation.

Every component of the library sees text through :func:`tokens`, so queries,
catalogue titles, aliases and historical descriptions are always normalised in
the same way. The normalisation is deliberately simple: lower case, accents
removed, every character that is not a letter or a digit treated as a
separator. Abbreviations such as ``c/o`` therefore become the token sequence
``c o``; a lexicon entry written as ``c/o`` is normalised identically and still
matches.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Sequence

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

#: A short English stop-word list. Negations and temporal markers are kept on
#: purpose: they change the meaning of a maintenance description ("not
#: replaced", "to be replaced") and are read by :mod:`catalogue_retrieval.structure`.
STOPWORDS = frozenset(
    """
    a an the of to on in at by for from with into onto per via as is are was were be been
    being it its this that these those there here and or also has have had do does did
    i we he she they them our my your his her their me us please pls re
    """.split()
)


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize(text: str) -> str:
    """Lower-case, remove accents and collapse every separator to one space."""
    text = strip_accents(text.lower())
    return _NON_ALNUM.sub(" ", text).strip()


def tokens(text: str, stopwords: Iterable[str] = STOPWORDS) -> List[str]:
    """Normalised tokens with stop words removed."""
    stop = stopwords if isinstance(stopwords, frozenset) else frozenset(stopwords)
    return [tok for tok in normalize(text).split() if tok not in stop]


def char_ngrams(toks: Sequence[str], n_min: int = 3, n_max: int = 5) -> List[str]:
    """Character n-grams of each token, with ``#`` as word boundary marker.

    Short tokens shorter than ``n_min`` once padded are kept whole, so that
    codes such as ``o2`` still contribute a feature.
    """
    grams: List[str] = []
    for tok in toks:
        padded = f"#{tok}#"
        if len(padded) < n_min:
            grams.append(padded)
            continue
        for n in range(n_min, n_max + 1):
            for i in range(len(padded) - n + 1):
                grams.append(padded[i : i + n])
    return grams


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

"""Combining ranked lists.

Reciprocal Rank Fusion (Cormack et al., 2009) scores an entry ``d`` as

    RRF(d) = sum_c  w_c / (k + rank_c(d))

over the channels ``c`` whose ranking contains ``d`` (ranks start at 1). It
uses positions only, so channels with incomparable score scales (BM25, cosine
similarities, rule scores) can be combined without calibration.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

Ranking = Sequence[Tuple[str, float]]


def rrf(
    rankings: Mapping[str, Ranking],
    k: float = 60.0,
    weights: Optional[Mapping[str, float]] = None,
    order: Optional[Sequence[str]] = None,
) -> List[Tuple[str, float]]:
    """Fuse named rankings. Ties keep the first appearance in channel order."""
    weights = weights or {}
    channels = list(order) if order is not None else list(rankings)
    scores: Dict[str, float] = {}
    first_seen: Dict[str, Tuple[int, int]] = {}
    for ci, name in enumerate(channels):
        w = float(weights.get(name, 1.0))
        for rank, (entry, _score) in enumerate(rankings.get(name, ()), start=1):
            scores[entry] = scores.get(entry, 0.0) + w / (k + rank)
            first_seen.setdefault(entry, (ci, rank))
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def consensus(rankings: Sequence[Ranking], depth: int = 2) -> List[str]:
    """Entries present in the top ``depth`` of *every* ranking, in order of the first."""
    if not rankings:
        return []
    tops = [[e for e, _ in r[:depth]] for r in rankings]
    common = set(tops[0]).intersection(*map(set, tops[1:]))
    return [e for e in tops[0] if e in common]

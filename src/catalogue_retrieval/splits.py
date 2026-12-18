"""Group-aware splits.

Every request belongs to a group (a work order, a duplicated text, a
synthetic job). When a request is evaluated, no text of its group may be in
the historical memory; otherwise a near copy of the query would be indexed
and retrieval would look better than it is.
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

from .data import Request


def group_kfold(requests: Sequence[Request], k: int = 5, seed: int = 0) -> List[Tuple[List[Request], List[Request]]]:
    """``k`` folds of ``(memory, queries)`` with disjoint groups.

    Groups are shuffled with a fixed seed and assigned greedily to the fold
    with the fewest requests, so folds have similar sizes even when groups
    differ in size.
    """
    groups: Dict[str, List[Request]] = {}
    for r in requests:
        groups.setdefault(r.group, []).append(r)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    names.sort(key=lambda g: -len(groups[g]))  # stable: equal sizes keep the shuffled order
    folds: List[List[str]] = [[] for _ in range(k)]
    sizes = [0] * k
    for g in names:
        i = min(range(k), key=lambda j: (sizes[j], j))
        folds[i].append(g)
        sizes[i] += len(groups[g])
    out = []
    for i in range(k):
        held = set(folds[i])
        memory = [r for r in requests if r.group not in held]
        queries = [r for r in requests if r.group in held]
        out.append((memory, queries))
    return out


def check_disjoint(memory: Sequence[Request], queries: Sequence[Request]) -> None:
    shared = {r.group for r in memory} & {r.group for r in queries}
    if shared:
        raise AssertionError(f"groups in both memory and queries: {sorted(shared)[:5]}")

"""Evaluation: running a system over folds, metrics and uncertainty.

Units of measurement are kept explicit, because they answer different
questions:

* **request level** - ``first`` (the first suggestion is one of the expected
  entries), ``hit@k`` (at least one expected entry among the first ``k``),
  ``complete@k`` (every expected entry among the first ``k``), ``MRR@k``;
* **label level** - ``label_recall@k`` (expected entries retrieved among the
  first ``k`` over all expected entries);
* **decision level** - list length, empty lists, questions, abstentions on
  requests that have no catalogue entry, selective risk and coverage.

A question is never counted as an answer. ``reachable`` reports whether an
ideal reply to the question would expose an expected entry: it is an upper
bound on what a clarification could add, not an observed performance.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .data import Dataset, Request
from .pipeline import System
from .splits import check_disjoint, group_kfold


@dataclass
class Outcome:
    id: str
    group: str
    labels: Tuple[str, ...]
    proposals: Tuple[str, ...]
    options: Tuple[str, ...] = ()
    question: Optional[str] = None
    confidence: float = 0.0
    margin: float = 0.0
    candidates: Tuple[Tuple[str, float], ...] = ()
    fold: int = 0
    meta: Mapping[str, object] = field(default_factory=dict)

    @property
    def in_scope(self) -> bool:
        return bool(self.labels)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "group": self.group,
            "labels": list(self.labels),
            "proposals": list(self.proposals),
            "options": list(self.options),
            "question": self.question,
            "confidence": round(self.confidence, 6),
            "margin": round(self.margin, 6),
            "candidates": [[e, round(s, 6)] for e, s in self.candidates],
            "fold": self.fold,
            "meta": dict(self.meta),
        }


# ============================================================================ running
def run(
    system: System,
    dataset: Dataset,
    lexicon,
    folds: Optional[List[Tuple[List[Request], List[Request]]]] = None,
    k_folds: int = 5,
    seed: int = 0,
) -> List[Outcome]:
    """Evaluate ``system`` with group-disjoint folds (or the given folds)."""
    if folds is None:
        folds = group_kfold(dataset.requests, k=k_folds, seed=seed)
    out: List[Outcome] = []
    for fi, (memory, queries) in enumerate(folds):
        check_disjoint(memory, queries)
        system.fit(dataset.catalogue, lexicon, [r for r in memory if r.labels])
        for r in queries:
            d = system.decide(r.text)
            out.append(
                Outcome(
                    id=r.id,
                    group=r.group,
                    labels=tuple(sorted(r.labels)),
                    proposals=tuple(d.proposals),
                    options=tuple(d.options),
                    question=d.question,
                    confidence=d.confidence,
                    margin=d.margin,
                    candidates=tuple((c.entry, c.score) for c in d.candidates),
                    fold=fi,
                    meta=r.meta,
                )
            )
    order = {r.id: i for i, r in enumerate(dataset.requests)}
    out.sort(key=lambda o: order.get(o.id, 0))
    return out


# ============================================================================ metrics
def first_ok(o: Outcome) -> int:
    return int(bool(o.proposals) and o.proposals[0] in o.labels)


def hit_at(o: Outcome, k: int) -> int:
    return int(any(p in o.labels for p in o.proposals[:k]))


def complete_at(o: Outcome, k: int) -> int:
    return int(bool(o.labels) and set(o.labels) <= set(o.proposals[:k]))


def rr_at(o: Outcome, k: int) -> float:
    for i, p in enumerate(o.proposals[:k], start=1):
        if p in o.labels:
            return 1.0 / i
    return 0.0


def reachable(o: Outcome, k: int) -> int:
    return int(any(p in o.labels for p in list(o.proposals[:k]) + list(o.options)))


def metrics(outcomes: Sequence[Outcome], k: int = 3) -> Dict[str, float]:
    ins = [o for o in outcomes if o.in_scope]
    outs = [o for o in outcomes if not o.in_scope]
    n_labels = sum(len(o.labels) for o in ins)
    answered = [o for o in outcomes if o.proposals]
    wrong_answered = sum(1 for o in answered if not (o.in_scope and o.proposals[0] in o.labels))
    m: Dict[str, float] = {
        "requests": len(outcomes),
        "in_scope": len(ins),
        "out_of_scope": len(outs),
        "labels": n_labels,
        "first": sum(first_ok(o) for o in ins),
        "hit@1": sum(hit_at(o, 1) for o in ins),
        "hit@2": sum(hit_at(o, 2) for o in ins),
        f"hit@{k}": sum(hit_at(o, k) for o in ins),
        f"complete@{k}": sum(complete_at(o, k) for o in ins),
        f"label_recall@{k}": sum(sum(1 for lab in o.labels if lab in o.proposals[:k]) for o in ins),
        f"mrr@{k}": (sum(rr_at(o, k) for o in ins) / len(ins)) if ins else 0.0,
        "empty_in_scope": sum(1 for o in ins if not o.proposals),
        "mean_length": (sum(min(len(o.proposals), k) for o in outcomes) / len(outcomes)) if outcomes else 0.0,
        "questions": sum(1 for o in outcomes if o.question),
        "reachable": sum(reachable(o, k) for o in ins),
        "oos_abstained": sum(1 for o in outs if not o.proposals),
        "coverage": (len(answered) / len(outcomes)) if outcomes else 0.0,
        "selective_risk": (wrong_answered / len(answered)) if answered else 0.0,
    }
    return m


def rates(m: Mapping[str, float], k: int = 3) -> Dict[str, float]:
    """Proportions with their denominators made explicit."""
    n_in = m["in_scope"] or 1
    n_out = m["out_of_scope"] or 1
    return {
        "first": m["first"] / n_in,
        f"hit@{k}": m[f"hit@{k}"] / n_in,
        f"complete@{k}": m[f"complete@{k}"] / n_in,
        f"label_recall@{k}": m[f"label_recall@{k}"] / (m["labels"] or 1),
        "empty_in_scope": m["empty_in_scope"] / n_in,
        "oos_abstained": m["oos_abstained"] / n_out if m["out_of_scope"] else float("nan"),
        "questions": m["questions"] / (m["requests"] or 1),
        "reachable": m["reachable"] / n_in,
    }


# ============================================================================ uncertainty
def wilson(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (Wilson, 1927)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_group_bootstrap(
    a: Sequence[Outcome],
    b: Sequence[Outcome],
    stat: Callable[[Outcome], float],
    include: Callable[[Outcome], bool] = lambda o: o.in_scope,
    n_boot: int = 2000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Difference ``mean(stat(b)) - mean(stat(a))`` with a cluster bootstrap CI.

    Both systems must have been evaluated on the same requests. Whole groups
    are resampled with replacement and the two systems always see the same
    resample, so the interval reflects the pairing and the dependence of
    requests within a group. The percentile interval is descriptive: with few
    discordant requests it can be too narrow, and an interval of ``[0, 0]``
    only means that no discordance was observed.
    """
    by_id_b = {o.id: o for o in b}
    groups: Dict[str, List[Tuple[float, float]]] = {}
    for oa in a:
        if not include(oa):
            continue
        ob = by_id_b[oa.id]
        groups.setdefault(oa.group, []).append((stat(oa), stat(ob)))
    names = sorted(groups)
    if not names:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}

    def diff(sample: Iterable[str]) -> float:
        sa = sb = 0.0
        n = 0
        for g in sample:
            for va, vb in groups[g]:
                sa += va
                sb += vb
                n += 1
        return (sb - sa) / n if n else 0.0

    observed = diff(names)
    rng = random.Random(seed)
    boots = sorted(diff(rng.choices(names, k=len(names))) for _ in range(n_boot))
    lo = boots[int(math.floor(alpha / 2 * n_boot))]
    hi = boots[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    gained = sum(1 for g in names for va, vb in groups[g] if vb > va)
    lost = sum(1 for g in names for va, vb in groups[g] if vb < va)
    return {"diff": observed, "low": lo, "high": hi, "n": sum(len(v) for v in groups.values()),
            "groups": len(names), "gained": gained, "lost": lost}


# ============================================================================ post-hoc policies
def truncate(o: Outcome, ratio: float, k: int = 3) -> Tuple[str, ...]:
    """List kept by a score-ratio truncation of the stored candidates."""
    if not o.candidates:
        return ()
    top = o.candidates[0][1]
    return tuple(e for e, s in o.candidates if top <= 0 or s >= ratio * top)[:k]


def coverage_length_curve(outcomes: Sequence[Outcome], ratios: Sequence[float], k: int = 3) -> List[Dict[str, float]]:
    """Hit@k against mean list length when lists are truncated at ``ratio``."""
    ins = [o for o in outcomes if o.in_scope]
    rows = []
    for r in ratios:
        lists = [(o, truncate(o, r, k)) for o in outcomes]
        mean_len = sum(len(l) for _, l in lists) / len(lists)
        hits = sum(1 for o, l in lists if o.in_scope and any(p in o.labels for p in l))
        first = sum(1 for o, l in lists if o.in_scope and l and l[0] in o.labels)
        rows.append({"ratio": r, "mean_length": mean_len, "hit": hits / len(ins), "first": first / len(ins)})
    return rows


def risk_coverage_curve(outcomes: Sequence[Outcome], thresholds: Sequence[float]) -> List[Dict[str, float]]:
    """Selective risk of the first suggestion when answering only above a confidence.

    *Coverage* is the share of all requests that receive a first suggestion;
    *risk* is the share of those first suggestions that are wrong (an
    out-of-scope request that receives any suggestion counts as an error).
    """
    rows = []
    n = len(outcomes)
    n_out = sum(1 for o in outcomes if not o.in_scope)
    for t in thresholds:
        answered = [o for o in outcomes if o.candidates and o.confidence >= t]
        wrong = sum(1 for o in answered if not (o.in_scope and o.candidates[0][0] in o.labels))
        oos_kept = sum(1 for o in outcomes if not o.in_scope and not (o.candidates and o.confidence >= t))
        rows.append({
            "threshold": t,
            "coverage": len(answered) / n if n else 0.0,
            "risk": wrong / len(answered) if answered else 0.0,
            "oos_abstained": oos_kept / n_out if n_out else float("nan"),
        })
    return rows

"""Candidate retrieval, fusion and the decision on what to show.

The pipeline has three layers, kept separate so that each can be evaluated on
its own:

1. **Retriever** - builds one index per channel over the catalogue (titles,
   optional aliases, optional historical descriptions) and fuses the channel
   rankings into a candidate list with RRF.
2. **Policy** - decides what the technician sees: at most ``max_items``
   proposals, an optional clarification question with its options, or
   nothing (abstention).
3. **Reranker** (optional, :mod:`catalogue_retrieval.rerank`) - reorders an
   existing short list without adding or removing entries.

Nothing in this module selects an entry on behalf of the user: a
:class:`Decision` is a list of suggestions plus, possibly, a question.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .data import CatalogueEntry, Request
from .fusion import consensus, rrf
from .index import SparseIndex, make_index
from .lexicon import EMPTY, Lexicon
from .structure import Frame, StructuredMatcher, parse_frames
from .text import tokens

LEXICAL = ("bm25", "tfidf", "ngram")
BOUNDED = ("tfidf", "ngram", "structure")


# ============================================================================ config
@dataclass(frozen=True)
class RetrieverConfig:
    """What is indexed and how channels are combined.

    ``vocabulary`` (V) applies the technical lexicon to queries and documents.
    ``aliases`` (S) adds curated catalogue synonyms to each entry.
    ``memory`` (H) adds historical descriptions of other groups to the entry
    they were labelled with. ``units="form"`` scores every text separately
    and keeps the best one per entry (nearest-form matching); ``"entry"``
    concatenates them into one document per entry.
    """

    name: str
    channels: Tuple[str, ...] = ("bm25",)
    vocabulary: bool = True
    aliases: bool = True
    memory: bool = False
    units: str = "entry"
    weights: Tuple[Tuple[str, float], ...] = ()
    rrf_k: float = 60.0
    depth: int = 10

    def with_(self, **kw) -> "RetrieverConfig":
        return replace(self, **kw)


@dataclass(frozen=True)
class Policy:
    """How many suggestions to show and when to ask or abstain.

    * ``ratio`` keeps the candidates whose fused score is at least
      ``ratio`` times the best one (ranked-list truncation).
    * ``min_confidence`` abstains when the confidence of the first candidate
      (its best bounded channel score, in ``[0, 1]``) is lower.
    * ``clarify`` asks one question when the frames show that the work is not
      declared as done, or when the text names an object without the action
      (or the reverse), several entries remain plausible and the confidence
      of the first candidate is below ``clarify_below``. The options of the
      question are shown instead of proposals; none is preselected.
    """

    max_items: int = 3
    ratio: float = 0.0
    min_confidence: float = 0.0
    clarify: bool = False
    clarify_below: float = 0.5


@dataclass
class Candidate:
    entry: str
    score: float
    channels: Dict[str, Tuple[int, float]] = field(default_factory=dict)
    reason: str = ""

    def confidence(self) -> float:
        bounded = [s for name, (_r, s) in self.channels.items() if name in BOUNDED]
        return max(bounded) if bounded else 0.0


@dataclass
class Decision:
    proposals: List[str]
    options: List[str] = field(default_factory=list)
    question: Optional[str] = None
    abstained: bool = False
    confidence: float = 0.0
    margin: float = 0.0
    candidates: List[Candidate] = field(default_factory=list)

    @property
    def asks(self) -> bool:
        return self.question is not None


# ============================================================================ retriever
class Retriever:
    def __init__(self, catalogue: Sequence[CatalogueEntry], lexicon: Lexicon, config: RetrieverConfig):
        self.catalogue = list(catalogue)
        self.config = config
        self.lexicon = lexicon if config.vocabulary else EMPTY
        self.indexes: Dict[str, SparseIndex] = {}
        self.structure: Optional[StructuredMatcher] = None
        self.memory_forms: Dict[str, List[List[str]]] = {}

    def analyze(self, text: str) -> List[str]:
        return self.lexicon.canonicalize(tokens(text))

    def entry_texts(self, entry: CatalogueEntry) -> List[str]:
        texts = [entry.title]
        if self.config.aliases:
            texts.extend(entry.aliases)
        return texts

    def fit(self, memory: Iterable[Request] = ()) -> "Retriever":
        forms: Dict[str, List[List[str]]] = {e.id: [] for e in self.catalogue}
        if self.config.memory:
            for r in memory:
                toks = self.analyze(r.text)
                if not toks:
                    continue
                for lab in sorted(r.labels):
                    if lab in forms:
                        forms[lab].append(toks)
        self.memory_forms = forms
        units: List[Tuple[str, List[str]]] = []
        for e in self.catalogue:
            base = [self.analyze(t) for t in self.entry_texts(e)]
            if self.config.units == "form":
                units.extend((e.id, t) for t in base + forms[e.id] if t)
            else:
                joined: List[str] = []
                for t in base + forms[e.id]:
                    joined.extend(t)
                units.append((e.id, joined))
        for ch in self.config.channels:
            if ch in LEXICAL:
                self.indexes[ch] = make_index(ch).fit(units)
            elif ch == "structure":
                if self.lexicon.is_empty:
                    raise ValueError("the structure channel needs the vocabulary (V) enabled")
                self.structure = StructuredMatcher(self.catalogue, self.lexicon)
            else:
                raise ValueError(f"unknown channel {ch!r}")
        return self

    def frames(self, text: str) -> List[Frame]:
        return parse_frames(text, self.lexicon)

    def channel_rankings(self, text: str, frames: Optional[List[Frame]] = None):
        toks = self.analyze(text)
        rankings: Dict[str, List[Tuple[str, float]]] = {}
        reasons: Dict[str, str] = {}
        for ch in self.config.channels:
            if ch in self.indexes:
                rankings[ch] = self.indexes[ch].search(toks, self.config.depth)
            elif ch == "structure" and self.structure is not None:
                matches = self.structure.search(text, self.config.depth, frames=frames)
                rankings[ch] = [(m.entry_id, m.score) for m in matches]
                reasons = {m.entry_id: m.reason for m in matches}
        return rankings, reasons

    def candidates(self, text: str, frames: Optional[List[Frame]] = None) -> List[Candidate]:
        rankings, reasons = self.channel_rankings(text, frames)
        if len(self.config.channels) == 1:
            ch = self.config.channels[0]
            fused = list(rankings.get(ch, []))
        else:
            fused = rrf(rankings, k=self.config.rrf_k, weights=dict(self.config.weights), order=self.config.channels)
        positions = {ch: {e: (i + 1, s) for i, (e, s) in enumerate(r)} for ch, r in rankings.items()}
        out = []
        for e, s in fused[: self.config.depth]:
            chans = {ch: pos[e] for ch, pos in positions.items() if e in pos}
            out.append(Candidate(e, s, chans, reasons.get(e, "")))
        return out


# ============================================================================ policy
def decide(cands: List[Candidate], frames: Sequence[Frame], policy: Policy) -> Decision:
    if not cands:
        return Decision(proposals=[], abstained=True, candidates=cands)
    conf = cands[0].confidence()
    margin = conf - (cands[1].confidence() if len(cands) > 1 else 0.0)
    top = cands[0].score
    kept = [c for c in cands if top <= 0 or c.score >= policy.ratio * top][: policy.max_items]
    decision = Decision(proposals=[c.entry for c in kept], confidence=conf, margin=margin, candidates=cands)

    if policy.min_confidence > 0 and conf < policy.min_confidence:
        decision.proposals = []
        decision.abstained = True
        return decision

    if policy.clarify:
        acting = [f for f in frames if f.actions]
        if acting and all(f.not_done for f in acting):
            decision.question = "state"
            decision.options = decision.proposals
            decision.proposals = []
            return decision
        incomplete = [c for c in cands if c.reason in ("object-only", "action-only")]
        complete = [c for c in cands if c.reason in ("action+object",)]
        if (
            not complete
            and len(incomplete) >= 2
            and cands[0].reason in ("object-only", "action-only")
            and conf < policy.clarify_below
        ):
            decision.question = "action" if cands[0].reason == "object-only" else "object"
            decision.options = [c.entry for c in incomplete[: policy.max_items]]
            decision.proposals = []
    return decision


# ============================================================================ systems
class System:
    """Retriever + policy, refitted for every evaluation fold."""

    def __init__(self, name: str, config: RetrieverConfig, policy: Policy = Policy()):
        self.name = name
        self.config = config
        self.policy = policy
        self.retriever: Optional[Retriever] = None

    def fit(self, catalogue, lexicon, memory) -> "System":
        self.retriever = Retriever(catalogue, lexicon, self.config).fit(memory)
        return self

    def decide(self, text: str) -> Decision:
        assert self.retriever is not None, "call fit() first"
        frames = self.retriever.frames(text)
        return decide(self.retriever.candidates(text, frames), frames, self.policy)


class AdaptiveConsensus(System):
    """A base system plus at most one lexical alternative when the base is unsure.

    The extra entry must appear in the top ``depth`` of *both* lexical
    channels (BM25 and character n-grams) - a consensus requirement that limits
    spurious additions. It is triggered by an empty list, a pending question or
    a list of one item with low confidence. With ``hold_on_question`` the
    list is left untouched while a question is pending, so the comparison
    measures retrieval without anticipating the technician's answer.
    """

    def __init__(
        self,
        name: str,
        base: System,
        lexical: RetrieverConfig,
        trigger_confidence: float = 0.5,
        depth: int = 2,
        hold_on_question: bool = True,
    ):
        super().__init__(name, base.config, base.policy)
        self.base = base
        self.lexical_config = lexical
        self.trigger_confidence = trigger_confidence
        self.depth = depth
        self.hold_on_question = hold_on_question
        self.lexical: Optional[Retriever] = None

    def fit(self, catalogue, lexicon, memory) -> "AdaptiveConsensus":
        self.base.fit(catalogue, lexicon, memory)
        self.retriever = self.base.retriever
        self.lexical = Retriever(catalogue, lexicon, self.lexical_config).fit(memory)
        return self

    def decide(self, text: str) -> Decision:
        d = self.base.decide(text)
        if d.asks and self.hold_on_question:
            return d
        triggered = not d.proposals or d.asks or (len(d.proposals) == 1 and d.confidence < self.trigger_confidence)
        if not triggered or len(d.proposals) >= self.policy.max_items:
            return d
        rankings, _ = self.lexical.channel_rankings(text)
        agreed = consensus([rankings.get("bm25", []), rankings.get("ngram", [])], self.depth)
        allowed = set(d.options) if d.asks else None
        for e in agreed:
            if e in d.proposals or (allowed is not None and e not in allowed):
                continue
            d.proposals = d.proposals + [e]
            d.abstained = False
            break
        return d

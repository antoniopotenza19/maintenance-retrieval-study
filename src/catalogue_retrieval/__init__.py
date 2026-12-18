"""Catalogue retrieval for short technical descriptions.

A small, dependency-free library used in the study *Hybrid retrieval for
maintenance task identification from short technical descriptions*. It
implements the components compared in the report: text normalisation, a
technical vocabulary, BM25, TF-IDF and character n-gram indexes, an
activity-object frame matcher, Reciprocal Rank Fusion, short-list policies
with clarification and abstention, rerankers and group-aware evaluation.
"""

from pathlib import Path

__version__ = "1.0.0"

RESOURCES = Path(__file__).resolve().parent / "resources"
DEFAULT_LEXICON = RESOURCES / "maintenance_en.json"

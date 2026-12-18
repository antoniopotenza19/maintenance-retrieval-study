"""The shipped synthetic development collection is exactly the generator's output."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalogue_retrieval.data import Dataset  # noqa: E402
from catalogue_retrieval.datasets.synthetic import generate  # noqa: E402


def rows(ds):
    return [(r.id, r.text, sorted(r.labels), r.group) for r in ds.requests]


def test_development_collection_matches_seed_2026():
    shipped = Dataset.load(ROOT / "examples" / "synthetic")
    fresh = generate(seed=2026)
    assert rows(shipped) == rows(fresh)
    assert [e.id for e in shipped.catalogue] == [e.id for e in fresh.catalogue]


def test_test_collection_size_is_stable():
    ds = generate(seed=7)
    assert (len(ds.requests), len({r.group for r in ds.requests})) == (888, 320)

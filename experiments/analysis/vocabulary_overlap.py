"""How much of the synthetic worker vocabulary does the engine lexicon know?

The synthetic generator and the engine lexicon were written separately. This
script measures their overlap: a worker variant is *covered* when the lexicon
maps it to the canonical action (or object) intended by the generator.
Writes ``experiments/results/vocabulary_overlap.json``.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from catalogue_retrieval import DEFAULT_LEXICON  # noqa: E402
from catalogue_retrieval.datasets import synthetic as syn  # noqa: E402
from catalogue_retrieval.lexicon import Lexicon  # noqa: E402
from catalogue_retrieval.text import tokens  # noqa: E402


def covered(lex: Lexicon, variant: str, canonical: str) -> bool:
    return canonical in lex.canonicalize(tokens(variant))


def main() -> None:
    lex = Lexicon.load(DEFAULT_LEXICON)
    out = {}
    for name, table in (("actions", syn._WORKER_PAST), ("objects", syn._WORKER_OBJ)):
        variants = sorted({(k, v) for k, vs in table.items() for v in vs})
        hits = [(k, v) for k, v in variants if covered(lex, v, k)]
        out[name] = {
            "variants": len(variants),
            "covered": len(hits),
            "share": round(len(hits) / len(variants), 4),
            "not_covered": sorted(v for k, v in variants if (k, v) not in hits),
        }
    path = ROOT / "experiments" / "results" / "vocabulary_overlap.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name, d in out.items():
        print(f"{name}: {d['covered']}/{d['variants']} worker variants covered by the lexicon")


if __name__ == "__main__":
    main()

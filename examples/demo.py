"""Show the suggestions of two configurations for a few invented descriptions.

    python examples/demo.py
    python examples/demo.py "c/o brg on P-101 and greased"

The catalogue and the historical memory are the synthetic example in
``examples/synthetic``. Nothing is selected automatically: each line shows the
suggested entries, or the question and its options, or nothing.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalogue_retrieval import DEFAULT_LEXICON  # noqa: E402
from catalogue_retrieval.data import Dataset  # noqa: E402
from catalogue_retrieval.lexicon import Lexicon  # noqa: E402
from catalogue_retrieval.systems import build  # noqa: E402

EXAMPLES = (
    "c/o brg on P-101 and greased",
    "vee belt retensioned",
    "chngd the mech seal",
    "bearing on line 3",
    "seal to be replaced next shift",
    "attended safety meeting",
    "had a look at the gbox",
)


def main(texts) -> None:
    ds = Dataset.load(ROOT / "examples" / "synthetic")
    lexicon = Lexicon.load(DEFAULT_LEXICON)
    memory = [r for r in ds.requests if r.labels]
    titles = {e.id: e.title for e in ds.catalogue}
    systems = [build(name).fit(ds.catalogue, lexicon, memory) for name in ("KL-VSH", "R-wait")]
    for text in texts:
        print(f"\n{text!r}")
        for s in systems:
            d = s.decide(text)
            if d.question:
                shown = f"question ({d.question}): " + " | ".join(titles[e] for e in d.options)
            elif d.proposals:
                shown = " | ".join(titles[e] for e in d.proposals)
            else:
                shown = "no suggestion"
            print(f"  {s.name:8s} {shown}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Suggestions of KL-VSH and R-wait for free-text descriptions.")
    parser.add_argument("texts", nargs="*", help="descriptions to try (default: a few built-in examples)")
    main(parser.parse_args().texts or EXAMPLES)

import ast
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalogue_retrieval.data import Request  # noqa: E402
from catalogue_retrieval.datasets.synthetic import ALLOWED, generate  # noqa: E402
from catalogue_retrieval.evaluation import (  # noqa: E402
    Outcome,
    coverage_length_curve,
    metrics,
    paired_group_bootstrap,
    risk_coverage_curve,
    wilson,
    first_ok,
)
from catalogue_retrieval.splits import check_disjoint, group_kfold  # noqa: E402
from catalogue_retrieval.systems import FROZEN, build  # noqa: E402


def o(i, labels, proposals, group=None, options=(), question=None, conf=0.5, cands=None):
    cands = cands if cands is not None else tuple((p, 1.0 / (n + 1)) for n, p in enumerate(proposals))
    return Outcome(i, group or i, tuple(labels), tuple(proposals), tuple(options), question, conf, 0.0, cands)


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.outs = [
            o("1", ["a"], ["a", "b"]),           # first correct
            o("2", ["a", "c"], ["b", "a"]),      # hit at 2, incomplete
            o("3", ["c"], [], options=["c"], question="action"),  # question, reachable
            o("4", [], ["a"]),                   # out of scope, wrongly answered
            o("5", [], []),                      # out of scope, abstained
        ]

    def test_request_and_label_units(self):
        m = metrics(self.outs)
        self.assertEqual((m["in_scope"], m["out_of_scope"], m["labels"]), (3, 2, 4))
        self.assertEqual((m["first"], m["hit@1"], m["hit@2"], m["hit@3"]), (1, 1, 2, 2))
        self.assertEqual(m["complete@3"], 1)
        self.assertEqual(m["label_recall@3"], 2)
        self.assertAlmostEqual(m["mrr@3"], (1 + 0.5 + 0) / 3)
        self.assertEqual((m["questions"], m["reachable"], m["oos_abstained"]), (1, 3, 1))
        self.assertAlmostEqual(m["mean_length"], (2 + 2 + 0 + 1 + 0) / 5)
        # answered: 1, 2, 4 -> wrong first: 2 and 4
        self.assertAlmostEqual(m["coverage"], 3 / 5)
        self.assertAlmostEqual(m["selective_risk"], 2 / 3)

    def test_wilson_reference_value(self):
        lo, hi = wilson(181, 189)
        self.assertAlmostEqual(lo, 0.9188, places=3)
        self.assertAlmostEqual(hi, 0.9784, places=3)

    def test_bootstrap_identical_systems(self):
        b = paired_group_bootstrap(self.outs, self.outs, first_ok, n_boot=200)
        self.assertEqual((b["diff"], b["low"], b["high"], b["gained"], b["lost"]), (0.0, 0.0, 0.0, 0, 0))

    def test_bootstrap_resamples_groups(self):
        a = [o(str(i), ["x"], ["y"], group=f"g{i // 2}") for i in range(20)]
        b = [o(str(i), ["x"], ["x"] if i < 10 else ["y"], group=f"g{i // 2}") for i in range(20)]
        r = paired_group_bootstrap(a, b, first_ok, n_boot=500)
        self.assertAlmostEqual(r["diff"], 0.5)
        self.assertEqual((r["groups"], r["gained"], r["lost"]), (10, 10, 0))
        self.assertLess(r["low"], 0.5)
        self.assertGreater(r["high"], 0.5)

    def test_curves(self):
        rows = coverage_length_curve([o("1", ["b"], ["a", "b"], cands=(("a", 1.0), ("b", 0.4)))], [0.0, 0.5])
        self.assertEqual([(r["mean_length"], r["hit"]) for r in rows], [(2.0, 1.0), (1.0, 0.0)])
        rows = risk_coverage_curve([o("1", ["a"], ["a"], conf=0.9), o("2", [], ["a"], conf=0.2)], [0.0, 0.5])
        self.assertEqual([(r["coverage"], r["risk"]) for r in rows], [(1.0, 0.5), (0.5, 0.0)])


class SplitTests(unittest.TestCase):
    def test_folds_are_group_disjoint_and_complete(self):
        reqs = [Request(f"r{i}", "x", frozenset({"a"}), f"g{i % 7}") for i in range(40)]
        folds = group_kfold(reqs, k=3, seed=1)
        seen = []
        for memory, queries in folds:
            check_disjoint(memory, queries)
            seen.extend(r.id for r in queries)
        self.assertEqual(sorted(seen), sorted(r.id for r in reqs))


class SyntheticTests(unittest.TestCase):
    def test_generation_is_deterministic(self):
        a = generate(seed=11, jobs=30)
        b = generate(seed=11, jobs=30)
        dump = lambda d: hashlib.sha256(json.dumps([r.to_dict() for r in d.requests]).encode()).hexdigest()
        self.assertEqual(dump(a), dump(b))
        self.assertNotEqual(dump(a), dump(generate(seed=12, jobs=30)))

    def test_catalogue_covers_allowed_pairs(self):
        ds = generate(seed=1, jobs=5)
        specific = [e for e in ds.catalogue if not e.generic]
        self.assertEqual(len(specific), sum(len(v) for v in ALLOWED.values()))

    def test_generator_does_not_read_the_engine_lexicon(self):
        src = (ROOT / "src" / "catalogue_retrieval" / "datasets" / "synthetic.py").read_text(encoding="utf-8")
        imports = [n for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Import, ast.ImportFrom))]
        modules = {getattr(n, "module", None) or "" for n in imports}
        self.assertFalse(any("lexicon" in m or "structure" in m for m in modules))
        names = {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)}
        self.assertFalse(names & {"Lexicon", "DEFAULT_LEXICON", "RESOURCES"})


class FrozenConfigurationTests(unittest.TestCase):
    def test_every_frozen_configuration_builds(self):
        for name in FROZEN:
            self.assertEqual(build(name).name, name)
        with self.assertRaises(KeyError):
            build("not-a-configuration")


if __name__ == "__main__":
    unittest.main()

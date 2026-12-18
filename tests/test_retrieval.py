import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from catalogue_retrieval import DEFAULT_LEXICON  # noqa: E402
from catalogue_retrieval.data import CatalogueEntry, Request  # noqa: E402
from catalogue_retrieval.fusion import consensus, rrf  # noqa: E402
from catalogue_retrieval.index import BM25Index, make_index  # noqa: E402
from catalogue_retrieval.lexicon import Lexicon  # noqa: E402
from catalogue_retrieval.pipeline import (  # noqa: E402
    AdaptiveConsensus,
    Candidate,
    Policy,
    RetrieverConfig,
    System,
    decide,
)
from catalogue_retrieval.rerank import FrameOverlapReranker, NearestFormReranker  # noqa: E402
from catalogue_retrieval.structure import StructuredMatcher, parse_frames, split_clauses  # noqa: E402
from catalogue_retrieval.text import char_ngrams, normalize, tokens  # noqa: E402

LEX = Lexicon.load(DEFAULT_LEXICON)

CATALOGUE = [
    CatalogueEntry("E1", "Rolling bearing replacement", ("bearing change",), {"action": "replace", "object": "bearing", "family": "rotating"}),
    CatalogueEntry("E2", "Lubrication of rolling bearing", (), {"action": "lubricate", "object": "bearing", "family": "rotating"}),
    CatalogueEntry("E3", "V-belt replacement", (), {"action": "replace", "object": "belt", "family": "transmission"}),
    CatalogueEntry("E4", "Adjustment of V-belt", ("belt tension",), {"action": "adjust", "object": "belt", "family": "transmission"}),
    CatalogueEntry("E5", "Pump overhaul", (), {"action": "overhaul", "object": "pump", "family": "fluid"}),
    CatalogueEntry("E6", "Electrical fault finding", (), {"action": "diagnose", "family": "electrical"}, generic=True),
]


class TextTests(unittest.TestCase):
    def test_normalize_removes_accents_case_and_punctuation(self):
        self.assertEqual(normalize("Sostituì  C/O-Valvola!"), "sostitui c o valvola")

    def test_tokens_keep_negations(self):
        self.assertEqual(tokens("the seal was not replaced"), ["seal", "not", "replaced"])

    def test_char_ngrams_have_word_boundaries(self):
        grams = char_ngrams(["belt"], 3, 3)
        self.assertEqual(grams, ["#be", "bel", "elt", "lt#"])


class LexiconTests(unittest.TestCase):
    def test_longest_variant_wins(self):
        lex = Lexicon.from_dict({"terms": [
            {"canonical": "replace", "category": "action", "variants": ["change", "change out"]},
            {"canonical": "outlet", "category": "object", "variants": ["out"]},
        ]})
        self.assertEqual(lex.canonicalize(["change", "out", "valve"]), ["replace", "valve"])

    def test_conflicting_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            Lexicon.from_dict({"terms": [
                {"canonical": "replace", "variants": ["swap"]},
                {"canonical": "move", "variants": ["swap"]},
            ]})

    def test_abbreviations_of_the_shared_lexicon(self):
        self.assertEqual(LEX.canonicalize(tokens("c/o brg")), ["replace", "bearing"])

    def test_markers_read_unfiltered_tokens(self):
        self.assertTrue(LEX.has_marker(normalize("seal to be replaced").split(), "not_done"))
        self.assertFalse(LEX.has_marker(normalize("seal replaced").split(), "not_done"))


class IndexTests(unittest.TestCase):
    def test_bm25_matches_the_formula(self):
        idx = BM25Index(k1=1.2, b=0.75).fit([("a", ["pump", "seal"]), ("b", ["pump"]), ("c", ["belt"])])
        n, df, avgdl = 3, 1, 4 / 3
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        tf_part = 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 2 / avgdl))
        (entry, score), = idx.search(["seal"])
        self.assertEqual(entry, "a")
        self.assertAlmostEqual(score, idf * tf_part, places=12)

    def test_ties_follow_catalogue_order(self):
        idx = make_index("tfidf").fit([("x", ["valve"]), ("y", ["valve"])])
        self.assertEqual([e for e, _ in idx.search(["valve"])], ["x", "y"])

    def test_char_ngrams_tolerate_a_misspelling(self):
        idx = make_index("ngram").fit([("b", ["bearing"]), ("s", ["seal"])])
        self.assertEqual(idx.search(["bearnig"])[0][0], "b")
        self.assertEqual(make_index("tfidf").fit([("b", ["bearing"])]).search(["bearnig"]), [])

    def test_form_units_take_the_best_form(self):
        idx = make_index("tfidf").fit([("a", ["pump", "seal"]), ("a", ["motor"]), ("b", ["motor", "fan"])])
        ranked = dict(idx.search(["motor"]))
        self.assertAlmostEqual(ranked["a"], 1.0)


class FusionTests(unittest.TestCase):
    def test_rrf_scores(self):
        fused = dict(rrf({"x": [("a", 9), ("b", 1)], "y": [("b", 5)]}, k=60))
        self.assertAlmostEqual(fused["a"], 1 / 61)
        self.assertAlmostEqual(fused["b"], 1 / 62 + 1 / 61)

    def test_weights_and_tie_order(self):
        fused = rrf({"x": [("a", 1)], "y": [("b", 1)]}, k=60)
        self.assertEqual([e for e, _ in fused], ["a", "b"])
        fused = rrf({"x": [("a", 1)], "y": [("b", 1)]}, k=60, weights={"y": 2})
        self.assertEqual(fused[0][0], "b")

    def test_consensus(self):
        self.assertEqual(consensus([[("a", 1), ("b", 1)], [("b", 1), ("c", 1)]], depth=2), ["b"])


class StructureTests(unittest.TestCase):
    def test_clauses_split_on_connectives_and_punctuation(self):
        self.assertEqual(split_clauses("repl brg, aligned motor then tested"), ["repl brg", "aligned motor", "tested"])

    def test_object_and_action_inheritance(self):
        f = parse_frames("replaced belt and retensioned", LEX)
        self.assertEqual((f[1].actions, f[1].objects, f[1].inherited), (["adjust"], ["belt"], ("object",)))
        f = parse_frames("replaced belt and bearing", LEX)
        self.assertEqual((f[1].actions, f[1].objects), (["replace"], ["bearing"]))

    def test_not_done_marker(self):
        self.assertTrue(parse_frames("bearing to be replaced", LEX)[0].not_done)

    def test_matcher_scores(self):
        m = StructuredMatcher(CATALOGUE, LEX)
        res = {x.entry_id: (x.score, x.reason) for x in m.search("greased the brg")}
        self.assertEqual(res["E2"], (1.0, "action+object"))
        res = {x.entry_id: (x.score, x.reason) for x in m.search("bearing")}
        self.assertEqual(res["E1"][1], "object-only")
        self.assertEqual(m.search("diagnosed fault")[0].entry_id, "E6")


def _req(i, text, labels, group):
    return Request(i, text, frozenset(labels), group)


MEMORY = [
    _req("m1", "chngd brg on pump", {"E1"}, "g1"),
    _req("m2", "nipped up belt tension", {"E4"}, "g2"),
]


class PipelineTests(unittest.TestCase):
    def test_truncation_and_abstention(self):
        cands = [Candidate("a", 1.0, {"ngram": (1, 0.9)}), Candidate("b", 0.5, {"ngram": (2, 0.3)}), Candidate("c", 0.1)]
        self.assertEqual(decide(cands, [], Policy(ratio=0.4)).proposals, ["a", "b"])
        d = decide(cands, [], Policy(min_confidence=0.95))
        self.assertTrue(d.abstained)
        self.assertEqual(d.proposals, [])
        self.assertTrue(decide([], [], Policy()).abstained)

    def test_question_when_work_not_done(self):
        sys_ = System("k", RetrieverConfig("k", channels=("structure",)), Policy(clarify=True)).fit(CATALOGUE, LEX, [])
        d = sys_.decide("bearing needs replacing")
        self.assertEqual(d.question, "state")
        self.assertEqual(d.proposals, [])
        self.assertIn("E1", d.options)

    def test_question_when_action_missing(self):
        sys_ = System("k", RetrieverConfig("k", channels=("structure",)), Policy(clarify=True)).fit(CATALOGUE, LEX, [])
        d = sys_.decide("bearing on line 2")
        self.assertEqual(d.question, "action")
        self.assertEqual(set(d.options), {"E1", "E2"})

    def test_memory_needs_the_memory_flag(self):
        off = System("t", RetrieverConfig("t", channels=("tfidf",), vocabulary=False, aliases=False)).fit(CATALOGUE, LEX, MEMORY)
        on = System("h", RetrieverConfig("h", channels=("tfidf",), vocabulary=False, aliases=False, memory=True)).fit(CATALOGUE, LEX, MEMORY)
        self.assertEqual(off.decide("chngd brg").proposals, [])
        self.assertEqual(on.decide("chngd brg").proposals[0], "E1")

    def test_adaptive_consensus_holds_while_asking(self):
        base = System("k", RetrieverConfig("k", channels=("structure",)), Policy(clarify=True))
        lex = RetrieverConfig("l", channels=("bm25", "ngram"), memory=True)
        held = AdaptiveConsensus("r", base, lex, hold_on_question=True).fit(CATALOGUE, LEX, MEMORY)
        d = held.decide("bearing needs replacing")
        self.assertEqual(d.proposals, [])
        base2 = System("k", RetrieverConfig("k", channels=("structure",)), Policy(clarify=True))
        loose = AdaptiveConsensus("r", base2, lex, hold_on_question=False).fit(CATALOGUE, LEX, MEMORY)
        self.assertLessEqual(len(loose.decide("bearing needs replacing").proposals), 1)

    def test_rerankers_only_permute(self):
        cfg = RetrieverConfig("l", channels=("bm25", "ngram"), memory=True)
        for cls in (FrameOverlapReranker, NearestFormReranker):
            base = System("b", cfg).fit(CATALOGUE, LEX, MEMORY)
            rr = cls("r", System("b", cfg)).fit(CATALOGUE, LEX, MEMORY)
            for text in ("replaced bearing", "belt tension adjusted", "pump overhaul and greased brg"):
                self.assertEqual(sorted(base.decide(text).proposals), sorted(rr.decide(text).proposals))


if __name__ == "__main__":
    unittest.main()

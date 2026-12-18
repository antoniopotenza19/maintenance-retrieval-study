"""Run every frozen configuration on every collection and write the result tables.

Usage (from the repository root)::

    python experiments/run_experiments.py --public        # all collections
    python experiments/run_experiments.py                 # synthetic collections only

Public data must first be fetched with ``python scripts/fetch_data.py``.
The full run writes to ``experiments/results/``: small CSV/JSON tables that
are versioned, plus per-request outcomes in ``experiments/results/runs/`` that
are not. A synthetic-only run writes to ``experiments/results/synthetic-only/``
(not versioned), so it never overwrites the published tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catalogue_retrieval import DEFAULT_LEXICON, __version__  # noqa: E402
from catalogue_retrieval.data import Dataset  # noqa: E402
from catalogue_retrieval.datasets.public import load_clinc150, load_maintie  # noqa: E402
from catalogue_retrieval.datasets.synthetic import generate  # noqa: E402
from catalogue_retrieval.evaluation import (  # noqa: E402
    Outcome,
    coverage_length_curve,
    first_ok,
    hit_at,
    metrics,
    paired_group_bootstrap,
    risk_coverage_curve,
    run,
    wilson,
)
from catalogue_retrieval.lexicon import EMPTY, Lexicon  # noqa: E402
from catalogue_retrieval.splits import group_kfold  # noqa: E402
from catalogue_retrieval.systems import FROZEN, build  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
OUT = RESULTS
SEEDS = {"synthetic-dev": 2026, "synthetic-test": 7}
K_FOLDS = 5
FOLD_SEED = 0
N_BOOT = 2000

LEXICAL = [f"{k}-{p}" for k in ("bm25", "tfidf", "ngram") for p in ("T", "V", "VS", "VSH")]
MAINTENANCE_SYSTEMS = LEXICAL + [
    "L-VSH", "K-V", "KL-VSH", "KL-VSH-clar", "K-clar", "R-wait", "R", "R-wait+frame", "R-wait+nearest",
]
CLINC_SYSTEMS = [f"{k}-{p}" for k in ("bm25", "tfidf", "ngram") for p in ("T", "H")] + ["L-H"]

COMPARISONS = (
    # (research question, reference, challenger)
    *[("RQ1", f"{k}-{a}", f"{k}-{b}") for k in ("bm25", "tfidf", "ngram") for a, b in (("T", "V"), ("V", "VS"), ("VS", "VSH"))],
    ("RQ2", "bm25-V", "K-V"),
    ("RQ2", "L-VSH", "KL-VSH"),
    ("RQ4", "R-wait", "R-wait+frame"),
    ("RQ4", "R-wait", "R-wait+nearest"),
    ("RQ6", "KL-VSH", "KL-VSH-clar"),
    ("RQ6", "R-wait", "R"),
    ("REF", "R-wait", "L-VSH"),
    ("REF", "R-wait", "KL-VSH"),
)
CLINC_COMPARISONS = (
    *[("RQ1", f"{k}-T", f"{k}-H") for k in ("bm25", "tfidf", "ngram")],
    ("RQ2", "bm25-H", "L-H"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: Sequence[Dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fields})


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def save_outcomes(name: str, system: str, outcomes: List[Outcome]) -> None:
    d = OUT / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{system}.jsonl").open("w", encoding="utf-8") as fh:
        for o in outcomes:
            fh.write(json.dumps(o.to_dict()) + "\n")


def summary_row(dataset: str, system: str, outcomes: List[Outcome], seconds: float) -> Dict:
    m = metrics(outcomes)
    lo, hi = wilson(int(m["first"]), int(m["in_scope"]))
    lo3, hi3 = wilson(int(m["hit@3"]), int(m["in_scope"]))
    return {
        "dataset": dataset, "system": system, **m,
        "first_rate": m["first"] / max(1, m["in_scope"]), "first_low": lo, "first_high": hi,
        "hit3_rate": m["hit@3"] / max(1, m["in_scope"]), "hit3_low": lo3, "hit3_high": hi3,
        "seconds": seconds,
    }


SUMMARY_FIELDS = [
    "dataset", "system", "requests", "in_scope", "out_of_scope", "labels", "first", "hit@1", "hit@2", "hit@3",
    "complete@3", "label_recall@3", "mrr@3", "empty_in_scope", "mean_length", "questions", "reachable",
    "oos_abstained", "coverage", "selective_risk", "first_rate", "first_low", "first_high", "hit3_rate",
    "hit3_low", "hit3_high", "seconds",
]


def compare(dataset: str, results: Dict[str, List[Outcome]], specs) -> List[Dict]:
    rows = []
    for rq, ref, new in specs:
        if ref not in results or new not in results:
            continue
        for metric, fn in (("first", first_ok), ("hit@3", lambda o: hit_at(o, 3))):
            b = paired_group_bootstrap(results[ref], results[new], fn, n_boot=N_BOOT)
            rows.append({"dataset": dataset, "question": rq, "reference": ref, "challenger": new, "metric": metric, **b})
    return rows


def rerank_rows(dataset: str, results: Dict[str, List[Outcome]]) -> List[Dict]:
    rows = []
    ref = results.get("R-wait")
    if not ref:
        return rows
    movable = [o for o in ref if o.in_scope and len(o.proposals) >= 2 and not o.question]
    ceiling = sum(1 for o in ref if o.in_scope and (first_ok(o) or (not o.question and hit_at(o, 3))))
    for name in ("R-wait", "R-wait+frame", "R-wait+nearest"):
        outs = {o.id: o for o in results[name]}
        changed = sum(1 for o in movable if outs[o.id].proposals[:1] != o.proposals[:1])
        rows.append({
            "dataset": dataset, "system": name, "in_scope": sum(1 for o in ref if o.in_scope),
            "movable": len(movable), "changed_first": changed,
            "first": sum(first_ok(o) for o in results[name] if o.in_scope), "ceiling": ceiling,
        })
    return rows


def breakdown(dataset: str, results: Dict[str, List[Outcome]], systems: Sequence[str]) -> List[Dict]:
    rows = []
    for s in systems:
        if s not in results:
            continue
        by: Dict[str, List[Outcome]] = {}
        for o in results[s]:
            by.setdefault(str(o.meta.get("kind", "all")), []).append(o)
            if o.meta.get("typo"):
                by.setdefault("typo", []).append(o)
        for kind, outs in sorted(by.items()):
            ins = [o for o in outs if o.in_scope]
            rows.append({
                "dataset": dataset, "system": s, "kind": kind, "requests": len(outs), "in_scope": len(ins),
                "first": sum(first_ok(o) for o in ins), "hit@3": sum(hit_at(o, 3) for o in ins),
                "empty": sum(1 for o in outs if not o.proposals), "questions": sum(1 for o in outs if o.question),
            })
    return rows


def evaluate_maintenance(name: str, ds: Dataset, lexicon: Lexicon, summary, comparisons, extra) -> None:
    folds = group_kfold(ds.requests, k=K_FOLDS, seed=FOLD_SEED)
    results: Dict[str, List[Outcome]] = {}
    for s in MAINTENANCE_SYSTEMS:
        t = time.perf_counter()
        results[s] = run(build(s), ds, lexicon, folds=folds)
        secs = time.perf_counter() - t
        summary.append(summary_row(name, s, results[s], secs))
        save_outcomes(name, s, results[s])
        print(f"  {name:15s} {s:16s} {secs:6.1f}s", flush=True)
    comparisons.extend(compare(name, results, COMPARISONS))
    extra["rerank"].extend(rerank_rows(name, results))
    extra["breakdown"].extend(breakdown(name, results, ("ngram-VSH", "KL-VSH", "R-wait", "R")))
    ratios = [i / 20 for i in range(21)]
    for s in ("KL-VSH", "L-VSH", "bm25-VSH", "ngram-VSH"):
        for row in coverage_length_curve(results[s], ratios):
            extra["coverage_length"].append({"dataset": name, "system": s, **row})
    thresholds = [i / 50 for i in range(51)]
    for s in ("ngram-VSH", "KL-VSH"):
        for row in risk_coverage_curve(results[s], thresholds):
            extra["risk_coverage"].append({"dataset": name, "system": s, **row})


def evaluate_clinc(root: Path, summary, comparisons, extra) -> None:
    splits = load_clinc150(root)
    memory = [r for r in splits["train"].requests]
    results: Dict[str, Dict[str, List[Outcome]]] = {"val": {}, "test": {}}
    for split in ("val", "test"):
        ds = splits[split]
        folds = [(memory, ds.requests)]
        for s in CLINC_SYSTEMS:
            t = time.perf_counter()
            results[split][s] = run(build(s), ds, EMPTY, folds=folds)
            secs = time.perf_counter() - t
            if split == "test":
                summary.append(summary_row("clinc150", s, results[split][s], secs))
                save_outcomes("clinc150", s, results[split][s])
            print(f"  clinc150-{split:4s}   {s:16s} {secs:6.1f}s", flush=True)
    comparisons.extend(compare("clinc150", results["test"], CLINC_COMPARISONS))
    thresholds = [i / 100 for i in range(101)]
    point = {}
    for s in ("ngram-H", "tfidf-H"):
        # choose the confidence threshold on validation, apply it once on test
        def score(outs, t):
            ok = 0
            for o in outs:
                answered = bool(o.candidates) and o.confidence >= t
                if o.in_scope:
                    ok += int(answered and o.candidates[0][0] in o.labels)
                else:
                    ok += int(not answered)
            return ok / len(outs)
        best_t = max(thresholds, key=lambda t: (score(results["val"][s], t), -t))
        test = results["test"][s]
        ins = [o for o in test if o.in_scope]
        outs = [o for o in test if not o.in_scope]
        acc_in = sum(1 for o in ins if o.candidates and o.confidence >= best_t and o.candidates[0][0] in o.labels)
        rec_oos = sum(1 for o in outs if not (o.candidates and o.confidence >= best_t))
        point[s] = {
            "threshold_from_val": best_t, "val_score": score(results["val"][s], best_t),
            "test_in_scope_accuracy": acc_in / len(ins), "test_in_scope": len(ins),
            "test_oos_recall": rec_oos / len(outs), "test_out_of_scope": len(outs),
            "test_in_scope_accuracy_without_abstention": sum(first_ok(o) for o in ins) / len(ins),
        }
        for row in risk_coverage_curve(test, [i / 50 for i in range(51)]):
            extra["risk_coverage"].append({"dataset": "clinc150", "system": s, **row})
    extra["clinc_operating_point"] = point
    for s in ("L-H", "ngram-H", "bm25-H"):
        for row in coverage_length_curve(results["test"][s], [i / 20 for i in range(21)]):
            extra["coverage_length"].append({"dataset": "clinc150", "system": s, **row})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--public", action="store_true", help="also run MaintIE and CLINC150")
    ap.add_argument("--data", default=str(ROOT / "data" / "external"), help="folder with the fetched public data")
    ap.add_argument("--out", default=None, help="output folder (default: experiments/results, or its synthetic-only subfolder)")
    args = ap.parse_args(argv)
    global OUT
    OUT = Path(args.out) if args.out else (RESULTS if args.public else RESULTS / "synthetic-only")
    assert set(MAINTENANCE_SYSTEMS + CLINC_SYSTEMS) <= set(FROZEN)

    lexicon = Lexicon.load(DEFAULT_LEXICON)
    summary: List[Dict] = []
    comparisons: List[Dict] = []
    extra: Dict = {"rerank": [], "breakdown": [], "coverage_length": [], "risk_coverage": []}
    inputs = {"lexicon": sha256(DEFAULT_LEXICON)}

    for name, seed in SEEDS.items():
        ds = generate(seed=seed)
        evaluate_maintenance(name, ds, lexicon, summary, comparisons, extra)
    if args.public:
        data = Path(args.data)
        maintie_root = data / "maintie"
        evaluate_maintenance("maintie", load_maintie(maintie_root), lexicon, summary, comparisons, extra)
        evaluate_clinc(data / "clinc150", summary, comparisons, extra)
        inputs["maintie_gold"] = sha256(maintie_root / "data" / "gold_release.json")
        inputs["maintie_scheme"] = sha256(maintie_root / "SCHEME.md")
        inputs["clinc150"] = sha256(data / "clinc150" / "data" / "data_full.json")

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "summary.csv", summary, SUMMARY_FIELDS)
    write_csv(OUT / "comparisons.csv", comparisons,
              ["dataset", "question", "reference", "challenger", "metric", "n", "groups", "diff", "low", "high", "gained", "lost"])
    write_csv(OUT / "rerank.csv", extra["rerank"], ["dataset", "system", "in_scope", "movable", "changed_first", "first", "ceiling"])
    write_csv(OUT / "breakdown.csv", extra["breakdown"],
              ["dataset", "system", "kind", "requests", "in_scope", "first", "hit@3", "empty", "questions"])
    write_csv(OUT / "coverage_length.csv", extra["coverage_length"], ["dataset", "system", "ratio", "mean_length", "hit", "first"])
    write_csv(OUT / "risk_coverage.csv", extra["risk_coverage"], ["dataset", "system", "threshold", "coverage", "risk", "oos_abstained"])
    if "clinc_operating_point" in extra:
        (OUT / "clinc_operating_point.json").write_text(json.dumps(extra["clinc_operating_point"], indent=1) + "\n")
    code = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__)]
    manifest = {
        "library_version": __version__,
        "python": platform.python_version(),
        "seeds": SEEDS, "folds": K_FOLDS, "fold_seed": FOLD_SEED, "bootstrap": N_BOOT,
        "inputs_sha256": inputs,
        "code_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in code)).hexdigest(),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

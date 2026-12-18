"""Regenerate every figure input from the result tables.

    python scripts/make_figures.py

* ``paper/data/*.csv`` - tidy tables read by PGFPlots in the report;
* ``docs/images/*.svg`` - README figures. Conceptual diagrams are drawn from
  fixed content; quantitative figures (``results-*.svg``) are computed from
  ``experiments/results/``.

Run ``experiments/run_experiments.py --public`` first.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from svgkit import AMBER, BLUE, GREEN, GREY, LINE, MUTED, RED, TEXT, WHITE, Svg  # noqa: E402

from catalogue_retrieval.evaluation import wilson  # noqa: E402

RES = ROOT / "experiments" / "results"
DATA = ROOT / "paper" / "data"
IMG = ROOT / "docs" / "images"


def read(name: str) -> List[Dict[str, str]]:
    with (RES / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(name: str, rows: List[Dict], fields: List[str]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in fields})


# ============================================================================ tables for PGFPlots
def paper_tables() -> Dict[str, Dict]:
    summary = read("summary.csv")
    by = {(r["dataset"], r["system"]): r for r in summary}

    def rate(r, key, den="in_scope"):
        k, n = int(r[key]), int(r[den])
        lo, hi = wilson(k, n)
        p = k / n if n else float("nan")
        return p, p - lo, hi - p

    # ablation T -> V -> VS -> VSH (maintenance collections), T -> H (CLINC150)
    for ds, profiles in (("synthetic-test", "T V VS VSH"), ("maintie", "T V VS VSH"), ("clinc150", "T H")):
        rows = []
        for i, prof in enumerate(profiles.split()):
            row = {"x": i, "profile": prof}
            for kind in ("bm25", "tfidf", "ngram"):
                r = by[(ds, f"{kind}-{prof}")]
                for key, name in (("first", "first"), ("hit@3", "hit3")):
                    p, em, ep = rate(r, key)
                    row[f"{kind}_{name}"], row[f"{kind}_{name}_m"], row[f"{kind}_{name}_p"] = p, em, ep
                row[f"{kind}_len"] = float(r["mean_length"])
            rows.append(row)
        fields = ["x", "profile"] + [f"{k}_{n}{s}" for k in ("bm25", "tfidf", "ngram") for n in ("first", "hit3") for s in ("", "_m", "_p")] + [f"{k}_len" for k in ("bm25", "tfidf", "ngram")]
        write(f"ablation_{ds}.csv", rows, fields)

    # configuration comparison
    systems = ["L-VSH", "K-V", "KL-VSH", "KL-VSH-clar", "R-wait", "R"]
    for ds in ("synthetic-test", "maintie"):
        rows = []
        for i, s in enumerate(systems):
            r = by[(ds, s)]
            row = {"y": len(systems) - 1 - i, "system": s}
            for key, name in (("first", "first"), ("hit@3", "hit3")):
                row[name], row[f"{name}_m"], row[f"{name}_p"] = rate(r, key)
            n_out = int(r["out_of_scope"])
            row["oos"] = int(r["oos_abstained"]) / n_out if n_out else float("nan")
            row["len"] = float(r["mean_length"])
            row["questions"] = int(r["questions"]) / int(r["requests"])
            rows.append(row)
        write(f"configs_{ds}.csv", rows, ["y", "system", "first", "first_m", "first_p", "hit3", "hit3_m", "hit3_p", "oos", "len", "questions"])

    # curves
    for name, key in (("coverage_length.csv", "ratio"), ("risk_coverage.csv", "threshold")):
        rows = read(name)
        groups: Dict[tuple, List[Dict]] = {}
        for r in rows:
            groups.setdefault((r["dataset"], r["system"]), []).append(r)
        for (ds, s), rs in groups.items():
            fields = [k for k in rs[0] if k not in ("dataset", "system")]
            out = [{k: (float(v) if v not in ("nan", "") else float("nan")) for k, v in r.items() if k in fields} for r in rs]
            stem = name.replace(".csv", "")
            write(f"{stem}_{ds}_{s}.csv", out, fields)

    # error categories on the synthetic test collection
    rows = []
    kinds = ["single", "multi", "typo", "implicit", "vague"]
    for i, kind in enumerate(kinds):
        row = {"x": i, "kind": kind}
        for s, tag in (("ngram-VSH", "ngram"), ("KL-VSH", "kl"), ("R-wait", "rwait")):
            r = next(x for x in read("breakdown.csv") if x["dataset"] == "synthetic-test" and x["system"] == s and x["kind"] == kind)
            n = int(r["in_scope"])
            row[f"{tag}_first"] = int(r["first"]) / n
            row[f"{tag}_hit3"] = int(r["hit@3"]) / n
            row["n"] = n
        rows.append(row)
    write("breakdown_synthetic-test.csv", rows, ["x", "kind", "n"] + [f"{t}_{m}" for t in ("ngram", "kl", "rwait") for m in ("first", "hit3")])

    # no-catalogue requests on the synthetic test collection: share left without suggestion
    rows = []
    for i, kind in enumerate(["out_of_catalogue", "observation", "not_done"]):
        row = {"x": i, "kind": kind}
        for s, tag in (("ngram-VSH", "ngram"), ("KL-VSH", "kl"), ("R-wait", "rwait"), ("R", "r")):
            r = next(x for x in read("breakdown.csv") if x["dataset"] == "synthetic-test" and x["system"] == s and x["kind"] == kind)
            row[f"{tag}_empty"] = int(r["empty"]) / int(r["requests"])
            row["n"] = int(r["requests"])
        rows.append(row)
    write("abstention_synthetic-test.csv", rows, ["x", "kind", "n", "ngram_empty", "kl_empty", "rwait_empty", "r_empty"])
    return by


# ============================================================================ README diagrams
def banner() -> None:
    s = Svg(1000, 250, "Maintenance task retrieval: short technician descriptions matched to a controlled catalogue")
    s.background("Exploratory study", "Hybrid retrieval for maintenance task identification")
    s.lines(32, 96, ["From short, informal technical descriptions to a short list of catalogue",
                     "entries, a clarification question, or no suggestion. A person always decides."], size=14, fill=TEXT, gap=21)
    s.panel(32, 150, 300, 70)
    s.text(48, 176, "TECHNICIAN WRITES", size=10.5, weight=700, fill=GREY, spacing=1.3)
    s.text(48, 202, "c/o brg on P-101 + greased", size=15, fill=WHITE, mono=True)
    s.arrow(340, 185, 395, 185, color=AMBER)
    s.panel(400, 140, 250, 90)
    for i, (label, color) in enumerate((("vocabulary", AMBER), ("activity-object frames", GREEN), ("BM25 · char n-grams", BLUE))):
        s.chip(414, 150 + i * 26, 222, 21, color, label, size=11.5)
    s.arrow(658, 185, 713, 185, color=AMBER)
    s.panel(718, 140, 250, 90)
    s.text(734, 164, "1  Rolling bearing replacement", size=12.5, fill=WHITE)
    s.text(734, 186, "2  Lubrication of rolling bearing", size=12.5, fill=WHITE)
    s.text(734, 212, "no entry is preselected", size=11.5, fill=MUTED, italic=True)
    s.save(IMG / "banner.svg")


def diagram_problem() -> None:
    s = Svg(1000, 470, "The task: three possible outcomes for each description; the technician confirms")
    s.background("The task", "One description, three acceptable behaviours")
    s.panel(24, 96, 300, 300)
    s.text(40, 122, "DESCRIPTIONS", size=11, weight=700, fill=AMBER, spacing=1.4)
    examples = [("chngd brg + greased", "two tasks, abbreviations"), ("vee belt retensioned", "synonym of 'adjust'"),
                ("bearing on line 3", "action missing"), ("seal to be replaced", "not done yet"),
                ("attended safety meeting", "not in the catalogue")]
    for i, (t, note) in enumerate(examples):
        s.text(40, 156 + i * 46, t, size=14, fill=WHITE, mono=True)
        s.text(40, 175 + i * 46, note, size=11.5, fill=MUTED)
    s.panel(350, 96, 250, 300)
    s.text(366, 122, "CONTROLLED CATALOGUE", size=11, weight=700, fill=AMBER, spacing=1.4)
    for i, t in enumerate(["T001 Rolling bearing replacement", "T002 Lubrication of rolling bearing",
                           "T003 Rolling bearing inspection", "T009 Adjustment of V-belt", "T004 Replacement of mech. seal",
                           "…   about 80 entries"]):
        s.text(366, 154 + i * 34, t, size=12.5, fill=TEXT if i < 5 else MUTED, mono=i < 5)
    s.arrow(328, 246, 346, 246, color=GREY)
    outcomes = [("SHORT LIST", GREEN, ["up to three entries,", "none preselected"]),
                ("QUESTION", AMBER, ["one question with", "its options"]),
                ("NO SUGGESTION", RED, ["free description", "stays possible"])]
    for i, (title, color, rows) in enumerate(outcomes):
        y = 96 + i * 104
        s.panel(640, y, 330, 92, stroke=color, opacity=0.04)
        s.text(658, y + 28, title, size=12, weight=700, fill=color, spacing=1.4)
        s.lines(658, y + 52, rows, size=13, fill=TEXT, gap=19)
        s.arrow(604, 246, 636, y + 46, color=color, width=1.3)
    s.text(500, 440, "The technician confirms, changes or rejects. A suggestion is never recorded as performed work by itself.",
           size=13, fill=MUTED, anchor="middle")
    s.save(IMG / "diagram-problem.svg")


def diagram_pipeline() -> None:
    s = Svg(1000, 430, "Pipeline: normalisation and vocabulary, retrieval channels, rank fusion, decision policy")
    s.background("Pipeline", "From a description to what the technician sees")
    cols = [("01", "NORMALISE", ["lower case, accents,", "separators", "technical vocabulary", "(variants → canonical)"]),
            ("02", "RETRIEVE", ["activity-object frames", "BM25 over entries", "character 3–5-grams", "titles · aliases · memory"]),
            ("03", "FUSE", ["Reciprocal Rank Fusion", "Σ 1 / (60 + rank)", "positions only,", "no score calibration"]),
            ("04", "DECIDE", ["truncate to ≤ 3", "ask one question", "or abstain", "nothing preselected"])]
    x0, w, gap = 24, 223, 13
    for i, (num, title, rows) in enumerate(cols):
        x = x0 + i * (w + gap)
        s.panel(x, 96, w, 250)
        s.text(x + 16, 120, num, size=11, weight=700, fill=AMBER, spacing=1.2)
        s.text(x + 36, 120, title, size=11, weight=700, fill=GREY, spacing=1.4)
        s.lines(x + 16, 160, rows, size=13.5, fill=WHITE if i else TEXT, gap=30)
        if i < 3:
            s.arrow(x + w + 1, 221, x + w + gap - 1, 221, color=BLUE)
    s.chip(260, 365, 170, 26, GREEN, "structured knowledge", size=12)
    s.chip(440, 365, 150, 26, BLUE, "lexical matching", size=12)
    s.chip(600, 365, 150, 26, AMBER, "historical memory", size=12)
    s.text(500, 412, "Each channel can be switched off; every configuration in the study is one combination of these blocks.",
           size=12.5, fill=MUTED, anchor="middle")
    s.save(IMG / "diagram-pipeline.svg")


def diagram_decision() -> None:
    s = Svg(1000, 400, "Decision policy: ask when the work is not declared done or the action is missing; abstain on low confidence")
    s.background("Decision policy", "When to propose, when to ask, when to stay silent")
    steps = [("Work declared as not done?", "ask: was it carried out?", AMBER),
             ("Object without action, several entries,\nconfidence below 0.5?", "ask: which action?", AMBER),
             ("Confidence below the threshold?", "no suggestion", RED)]
    y = 100
    for i, (q, a, color) in enumerate(steps):
        yy = y + i * 82
        s.panel(40, yy, 470, 62)
        for j, line in enumerate(q.split("\n")):
            s.text(60, yy + 27 + j * 18, line, size=13.5, fill=WHITE)
        s.arrow(512, yy + 31, 600, yy + 31, color=color)
        s.text(556, yy + 24, "yes", size=11, fill=color, anchor="middle")
        s.panel(606, yy + 8, 300, 46, stroke=color, opacity=0.05)
        s.text(624, yy + 37, a, size=13.5, weight=600, fill=color)
        if i < 2:
            s.arrow(275, yy + 63, 275, yy + 80, color=GREY)
            s.text(287, yy + 76, "no", size=11, fill=GREY)
    s.arrow(275, 328, 275, 346, color=GREY)
    s.panel(40, 348, 470, 36, stroke=GREEN, opacity=0.05)
    s.text(60, 371, "show up to three suggestions, none preselected", size=13.5, weight=600, fill=GREEN)
    s.save(IMG / "diagram-decision.svg")


# ============================================================================ README result figures
def results_ablation(by) -> None:
    s = Svg(1000, 470, "Ablation on BM25: titles only, plus vocabulary, plus aliases, plus historical memory, on two collections")
    s.background("Result · ablation", "What each knowledge source adds (BM25, top-3 lists)")
    panels = [("synthetic-test", "Synthetic test collection"), ("maintie", "MaintIE activity task")]
    for p, (ds, title) in enumerate(panels):
        x0, y0, w, h = 70 + p * 470, 120, 400, 260
        s.text(x0, 104, title, size=13, weight=700, fill=WHITE)
        for k in range(6):
            yy = y0 + h - k * h / 5
            s.line(x0, yy, x0 + w, yy, color=LINE, width=0.8)
            s.text(x0 - 8, yy + 4, f"{k * 20}%", size=10.5, fill=MUTED, anchor="end")
        for i, prof in enumerate(("T", "V", "VS", "VSH")):
            r = by[(ds, f"bm25-{prof}")]
            n = int(r["in_scope"])
            cx = x0 + 50 + i * 100
            for j, (key, color) in enumerate((("first", BLUE), ("hit@3", AMBER))):
                k_ = int(r[key])
                p_ = k_ / n
                lo, hi = wilson(k_, n)
                bx = cx - 30 + j * 32
                s.rect(bx, y0 + h - p_ * h, 26, p_ * h, color, opacity=0.85)
                s.line(bx + 13, y0 + h - hi * h, bx + 13, y0 + h - lo * h, color=WHITE, width=1.2)
                s.text(bx + 13, y0 + h - p_ * h - 8 - (hi - p_) * h, f"{p_ * 100:.0f}", size=10.5, fill=TEXT, anchor="middle")
            s.text(cx - 4, y0 + h + 22, prof, size=12.5, weight=700, fill=WHITE, anchor="middle")
            s.text(cx - 4, y0 + h + 39, f"len {float(r['mean_length']):.1f}", size=10.5, fill=MUTED, anchor="middle")
    s.chip(330, 428, 160, 24, BLUE, "first suggestion correct", size=11)
    s.chip(500, 428, 170, 24, AMBER, "expected entry in top 3", size=11)
    s.text(970, 444, "whiskers: Wilson 95% CI", size=10.5, fill=MUTED, anchor="end")
    s.save(IMG / "results-ablation.svg")


def results_coverage() -> None:
    s = Svg(1000, 470, "Coverage of the expected entry against the mean number of suggestions, when lists are truncated by score ratio")
    s.background("Result · list length", "Coverage against the number of suggestions shown")
    rows = read("coverage_length.csv")
    series = [("synthetic-test", "KL-VSH", AMBER, "synthetic test · KL"), ("maintie", "KL-VSH", GREEN, "MaintIE · KL"),
              ("clinc150", "L-H", BLUE, "CLINC150 · L")]
    x0, y0, w, h = 90, 100, 600, 300
    xmin, xmax, ymin, ymax = 0.8, 3.0, 0.5, 1.0
    X = lambda v: x0 + (v - xmin) / (xmax - xmin) * w
    Y = lambda v: y0 + h - (v - ymin) / (ymax - ymin) * h
    for k in range(6):
        v = ymin + k * 0.1
        s.line(x0, Y(v), x0 + w, Y(v), color=LINE, width=0.8)
        s.text(x0 - 8, Y(v) + 4, f"{v * 100:.0f}%", size=10.5, fill=MUTED, anchor="end")
    for v in (1.0, 1.5, 2.0, 2.5, 3.0):
        s.text(X(v), y0 + h + 20, f"{v:.1f}", size=10.5, fill=MUTED, anchor="middle")
    s.text(x0 + w / 2, y0 + h + 42, "mean number of suggestions per request", size=12, fill=TEXT, anchor="middle")
    s.text(x0 - 60, y0 - 10, "share of requests with an expected entry in the list", size=12, fill=TEXT)
    for ds, sysname, color, label in series:
        pts = sorted(((float(r["mean_length"]), float(r["hit"])) for r in rows if r["dataset"] == ds and r["system"] == sysname))
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(a):.1f},{Y(b):.1f}" for i, (a, b) in enumerate(pts))
        s.path(d, color=color, width=2.2)
        for a, b in pts[:: max(1, len(pts) // 8)]:
            s.circle(X(a), Y(b), 3.2, color)
    for i, (_, _, color, label) in enumerate(series):
        s.chip(740, 150 + i * 40, 200, 26, color, label, size=12)
    s.lines(740, 300, ["Lists are cut where the fused score", "falls below a ratio of the best one.",
                       "Most of the coverage is reached", "well before three suggestions."], size=12, fill=MUTED, gap=18)
    s.save(IMG / "results-coverage.svg")


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    by = paper_tables()
    banner()
    diagram_problem()
    diagram_pipeline()
    diagram_decision()
    results_ablation(by)
    results_coverage()
    print(f"wrote {DATA} and {IMG}")


if __name__ == "__main__":
    main()

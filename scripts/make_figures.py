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

from blueprint import AXIS, BLUE, MED, THICK, THIN, Sheet, polar  # noqa: E402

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
PROJECT = "Maintenance task retrieval"


def bearing(s: Sheet, cx, cy, xs) -> None:
    """Deep-groove ball bearing: front view on the left, section on the right."""
    for r in (112, 88, 62, 42):
        s.circle(cx, cy, r, THICK)
    s.circle(cx, cy, 75, THIN, dash=AXIS)
    for i in range(9):
        s.circle(*polar(cx, cy, 75, i * 40 - 90), 17, MED, BLUE)
    s.line(cx - 126, cy, cx + 126, cy, THIN, AXIS)
    s.line(cx, cy - 126, cx, cy + 126, THIN, AXIS)
    w = 52
    for up in (-1, 1):
        for r0, r1 in ((112, 88), (62, 42)):
            a, b = sorted((cy + up * r0, cy + up * r1))
            s.rect(xs, a, w, b - a, THICK)
            s.hatch_rect(xs, a, w, b - a, 7, 0.7, up if r0 == 112 else -up)
        s.circle(xs + w / 2, cy + up * 75, 17, THICK, BLUE)
        s.line(xs - 8, cy + up * 75, xs + w + 8, cy + up * 75, THIN, AXIS)
    for x in (xs, xs + w):
        s.line(x, cy - 42, x, cy + 42)
    s.line(xs - 14, cy, xs + w + 14, cy, THIN, AXIS)


def banner() -> None:
    s = Sheet(1280, 380, "Maintenance task retrieval: short technician descriptions matched to a controlled catalogue")
    s.border()
    s.text(64, 88, "Exploratory study", 10.5)
    s.text(61, 160, "Maintenance task", 37, b=True)
    s.text(61, 218, "identification", 37, b=True)
    s.line(64, 250, 600, 250)
    s.lines(64, 280, ("Hybrid retrieval: from a short technical description", "to a short list, a question, or no suggestion."), 11, 24)
    bearing(s, 782, 190, 926)
    s.poly([(952, 115), (1000, 76), (1014, 76)], THIN)
    s.dot(952, 115, 2.2)
    s.text(1022, 80, "The technician writes", 9)
    s.text(1022, 102, "c/o brg on P-101 + greased", 10.4, b=True)
    s.arrow([(1030, 120), (1030, 176)])
    s.text(1022, 200, "The catalogue answers", 9)
    s.text(1022, 224, "1  Rolling bearing replacement", 9.2, b=True)
    s.text(1022, 246, "2  Lubrication of rolling bearing", 9.2, b=True)
    s.text(1022, 272, "no entry is preselected", 9)
    s.save(IMG / "banner.svg")


def diagram_problem() -> None:
    s = Sheet(1000, 480, "The task: three possible outcomes for each description; the technician confirms")
    s.frame(PROJECT, "One description, three acceptable behaviours", 1)
    s.text(44, 64, "Descriptions", 10, b=True)
    s.table(44, 78, (188, 162), (("chngd brg + greased", "two tasks, abbreviations"), ("vee belt retensioned", "synonym of 'adjust'"),
                                 ("bearing on line 3", "action missing"), ("seal to be replaced", "not done yet"),
                                 ("attended safety meeting", "not in the catalogue")), rh=44, h=8.6)
    s.text(436, 64, "Controlled catalogue", 10, b=True)
    s.table(436, 78, (56, 214), (("T001", "Rolling bearing replacement"), ("T002", "Lubrication of rolling bearing"),
                                 ("T003", "Rolling bearing inspection"), ("T009", "Adjustment of V-belt"),
                                 ("T004", "Replacement of mech. seal")), rh=44, h=8.6)
    s.text(446, 318, "about 80 entries", 8.6)
    s.arrow([(394, 188), (436, 188)])
    s.line(706, 188, 726, 188)
    s.line(726, 112, 726, 264)
    for y, t, rows in ((112, "Short list", ("up to three entries,", "none preselected")), (188, "Question", ("one question with", "its options")),
                       (264, "No suggestion", ("free description", "stays possible"))):
        s.arrow([(726, y), (752, y)])
        s.box(752, y - 32, 204, 64, t, rows)
    s.text(44, 372, "The technician confirms, changes or rejects.", 9)
    s.text(44, 390, "A suggestion is never recorded as performed work by itself.", 9)
    s.save(IMG / "diagram-problem.svg")


def diagram_pipeline() -> None:
    s = Sheet(1000, 440, "Pipeline: normalisation and vocabulary, retrieval channels, rank fusion, decision policy")
    s.frame(PROJECT, "From a description to what the technician sees", 2)
    for x, n, t in ((44, 1, "Normalise"), (268, 2, "Retrieve"), (580, 3, "Fuse"), (786, 4, "Decide")):
        s.balloon(x + 11, 62, n)
        s.text(x + 30, 66, t, 10, b=True)
    s.box(44, 134, 176, 96, "Description", ("lower case, accents,", "separators; variants to", "the technical vocabulary"))
    s.line(220, 182, 248, 182)
    s.line(248, 118, 248, 246)
    s.dot(248, 182)
    for y, t, kind in ((118, "Activity-object frames", "structured knowledge"), (182, "BM25 over entries", "lexical matching"),
                       (246, "Character 3–5-grams", "lexical matching")):
        s.line(248, y, 270, y)  # one switch per channel
        s.circle(273, y, 3, MED, BLUE)
        s.line(275, y - 2, 298, y - 13, THICK)
        s.circle(302, y, 3, MED, BLUE)
        s.arrow([(305, y), (326, y)])
        s.box(326, y - 24, 190, 48, t, (kind,))
        s.line(516, y, 546, y)
    s.line(546, 118, 546, 246)
    s.dot(546, 182)
    s.arrow([(546, 182), (580, 182)])
    s.box(580, 134, 176, 96, "Reciprocal Rank Fusion", ("Σ 1 / (60 + rank)", "positions only,", "no score calibration"), th=8.6)
    s.arrow([(756, 182), (786, 182)])
    s.box(786, 134, 170, 96, "At most 3 entries", ("or one question,", "or abstain;", "nothing preselected"), double=True)
    s.text(326, 292, "Channels search titles, aliases and historical memory.", 8.8)
    s.text(44, 340, "Each channel can be switched off;", 9)
    s.text(44, 358, "every configuration in the study is one combination of these blocks.", 9)
    s.save(IMG / "diagram-pipeline.svg")


def diagram_decision() -> None:
    s = Sheet(1000, 480, "Decision policy: ask when the work is not declared done or the action is missing; abstain on low confidence")
    s.frame(PROJECT, "When to propose, ask or stay silent", 3)
    x, prev = 92, 84
    s.box(58, 48, 200, 36, "Ranked entries", align="start")
    steps = (("Work declared as not done?", "", "Ask: was it carried out?"),
             ("Object without action, several entries,", "confidence below 0.5?", "Ask: which action?"),
             ("Confidence below the threshold?", "", "No suggestion"))
    for i, (q, q2, a) in enumerate(steps, 1):
        y = 48 + i * 88
        s.arrow([(x, prev), (x, y - 24)], THICK)
        if i > 1:
            s.text(x + 10, prev + 21, "no", 8.4)
        s.diamond(x, y, str(i))
        s.arrow([(x + 28, y), (640, y)])
        s.text(138, y - 9, q, 9.4)
        s.text(138, y + 18, q2, 9.4)
        s.text(600, y - 8, "yes", 8.4)
        s.box(640, y - 20, 250, 40, a)
        prev = y + 24
    s.arrow([(x, prev), (x, 388)], THICK)
    s.text(x + 10, prev + 24, "no", 8.4)
    s.box(58, 388, 330, 46, "Up to three suggestions, none preselected", align="start", double=True)
    s.save(IMG / "diagram-decision.svg")


# ============================================================================ README result figures
def results_ablation(by) -> None:
    s = Sheet(1000, 540, "Ablation on BM25: titles only, plus vocabulary, plus aliases, plus historical memory, on two collections")
    s.frame(PROJECT, "What each knowledge source adds", 4)
    panels = [("synthetic-test", "Synthetic test collection"), ("maintie", "MaintIE activity task")]
    for p, (ds, title) in enumerate(panels):
        x0, y0, w, h = 84 + p * 462, 92, 410, 270
        s.text(x0, 64, title, 10, b=True)
        for k in range(6):
            yy = y0 + h - k * h / 5
            s.line(x0, yy, x0 + w, yy, THIN if k else THICK, "2 5" if k else None)
            s.text(x0 - 8, yy + 4, f"{k * 20}%", 8.2, "end")
        for i, prof in enumerate(("T", "V", "VS", "VSH")):
            r = by[(ds, f"bm25-{prof}")]
            n = int(r["in_scope"])
            cx = x0 + 52 + i * 102
            for j, key in enumerate(("first", "hit@3")):
                k_ = int(r[key])
                p_ = k_ / n
                lo, hi = wilson(k_, n)
                top = y0 + h - p_ * h
                bx = cx - 34 + j * 36
                s.rect(bx, top, 32, p_ * h, THICK, "#fff" if j else BLUE)
                s.line(bx + 16, y0 + h - hi * h, bx + 16, top, MED)
                s.add(f'<path d="M{bx + 16:.1f} {top + 1:.1f}V{y0 + h - lo * h:.1f}" stroke="{BLUE if j else "#fff"}" stroke-width="{MED}"/>')
                s.text(bx + 16, y0 + h - hi * h - 6, f"{p_ * 100:.0f}", 8.4, "middle", mask=True)
            s.text(cx, y0 + h + 20, prof, 9.4, "middle", True)
            s.text(cx, y0 + h + 36, f"length {float(r['mean_length']):.1f}", 8, "middle")
    s.rect(44, 424, 22, 12)
    s.text(74, 434, "first suggestion correct", 8.4)
    s.rect(250, 424, 22, 12, MED, "#fff")
    s.text(280, 434, "expected entry in the top 3", 8.4)
    s.text(44, 462, "BM25, lists of at most 3. Whiskers: Wilson 95% interval. Length: mean number of suggestions.", 8.4)
    s.text(44, 480, "T titles, V vocabulary, S aliases, H historical memory", 8.4)
    s.save(IMG / "results-ablation.svg")


def results_coverage() -> None:
    s = Sheet(1000, 540, "Coverage of the expected entry against the mean number of suggestions, when lists are truncated by score ratio")
    s.frame(PROJECT, "Coverage against suggestions shown", 5)
    rows = read("coverage_length.csv")
    series = [("synthetic-test", "KL-VSH", None, "circle", "Synthetic test, KL"), ("maintie", "KL-VSH", "9 5", "square", "MaintIE, KL"),
              ("clinc150", "L-H", "2 4", "open", "CLINC150, L")]
    x0, y0, w, h = 96, 76, 600, 330
    xmin, xmax, ymin, ymax = 0.8, 3.0, 0.5, 1.0
    X = lambda v: x0 + (v - xmin) / (xmax - xmin) * w
    Y = lambda v: y0 + h - (v - ymin) / (ymax - ymin) * h

    def mark(x, y, kind):
        if kind == "square":
            s.rect(x - 4, y - 4, 8, 8, MED, BLUE)
        else:
            s.circle(x, y, 4, MED, "#fff" if kind == "circle" else BLUE)

    for k in range(6):
        v = ymin + k * 0.1
        s.line(x0, Y(v), x0 + w, Y(v), THIN if k else THICK, "2 5" if k else None)
        s.text(x0 - 8, Y(v) + 4, f"{v * 100:.0f}%", 8.4, "end")
    s.line(x0, y0, x0, y0 + h, THICK)
    for v in (1.0, 1.5, 2.0, 2.5, 3.0):
        s.line(X(v), y0 + h, X(v), y0 + h + 6)
        s.text(X(v), y0 + h + 20, f"{v:.1f}", 8.4, "middle")
    s.text(x0 + w / 2, y0 + h + 42, "Mean number of suggestions per request", 8.8, "middle")
    s.text(x0, 60, "Requests with the expected entry in the list", 8.8)
    for i, (ds, sysname, dash, kind, label) in enumerate(series):
        pts = sorted(((float(r["mean_length"]), float(r["hit"])) for r in rows if r["dataset"] == ds and r["system"] == sysname))
        s.poly([(X(a), Y(b)) for a, b in pts], THICK, dash=dash)
        for a, b in pts[:: max(1, len(pts) // 8)]:
            mark(X(a), Y(b), kind)
        y = 104 + i * 34
        s.line(734, y, 784, y, THICK, dash)
        mark(759, y, kind)
        s.text(796, y + 4, label, 9.2, b=True)
    s.lines(734, 236, ("Lists are cut where the fused", "score falls below a ratio of the", "best one. Most of the coverage",
                       "is reached well before three", "suggestions."), 8.8, 18)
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

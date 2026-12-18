"""Write the LaTeX tables of the report from the result tables.

    python scripts/make_tables.py

Reads ``experiments/results/*.csv|json`` and writes ``paper/tables/*.tex``.
Every number in a report table comes from here, so a rerun of the
experiments followed by this script keeps the report consistent.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "paper" / "tables"

DATASETS = {
    "synthetic-dev": "synthetic development collection (seed 2026)",
    "synthetic-test": "synthetic test collection (seed 7)",
    "maintie": "MaintIE activity task",
    "clinc150": "CLINC150 test split",
}


def read(name: str) -> List[Dict[str, str]]:
    with (RES / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def tt(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------- summary
def summary_table(dataset: str, rows: List[Dict[str, str]]) -> str:
    rows = [r for r in rows if r["dataset"] == dataset]
    n_in, n_out = int(rows[0]["in_scope"]), int(rows[0]["out_of_scope"])
    has_q = any(int(r["questions"]) for r in rows)
    head = [r"\begin{tabular}{@{}lrrrrrrr" + ("r" if has_q else "") + r"r@{}}", r"\toprule",
            r"System & first & 95\% CI & hit@3 & MRR@3 & compl.@3 & empty & length"
            + (" & questions" if has_q else "") + r" & no-answer empty \\",
            r"\midrule"]
    body = []
    prev_family = None
    for r in rows:
        family = r["system"].split("-")[0] if r["system"].split("-")[0] in ("bm25", "tfidf", "ngram") else "other"
        if prev_family is not None and family != prev_family:
            body.append(r"\addlinespace")
        prev_family = family
        cells = [
            tt(r["system"]),
            pct(float(r["first_rate"])),
            f"[{pct(float(r['first_low']))}, {pct(float(r['first_high']))}]",
            pct(float(r["hit3_rate"])),
            f"{float(r['mrr@3']):.3f}",
            pct(int(r["complete@3"]) / n_in),
            str(int(r["empty_in_scope"])),
            f"{float(r['mean_length']):.2f}",
        ]
        if has_q:
            cells.append(str(int(r["questions"])))
        cells.append(f"{int(r['oos_abstained'])}/{n_out}" if n_out else "--")
        body.append(" & ".join(cells) + r" \\")
    tail = [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(head + body + tail) + "\n"


# ---------------------------------------------------------------------------- comparisons
def comparisons_table(rows: List[Dict[str, str]], datasets: List[str]) -> str:
    out = [r"\begin{tabular}{@{}lllrrr@{}}", r"\toprule",
           r"RQ & Reference $\rightarrow$ challenger & Metric & $\Delta$ (pp) & 95\% interval & gained / lost \\",
           r"\midrule"]
    first = True
    for ds in datasets:
        sel = [r for r in rows if r["dataset"] == ds]
        if not sel:
            continue
        if not first:
            out.append(r"\addlinespace")
        first = False
        for r in sel:
            out.append(" & ".join([
                r["question"], f"{tt(r['reference'])} $\\rightarrow$ {tt(r['challenger'])}",
                r["metric"].replace("hit@3", "hit@3"),
                f"{100 * float(r['diff']):+.1f}",
                f"[{100 * float(r['low']):+.1f}, {100 * float(r['high']):+.1f}]",
                f"{r['gained']} / {r['lost']}",
            ]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------- rerank
def rerank_table(rows: List[Dict[str, str]]) -> str:
    out = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
           r"Collection & System & in scope & movable & first changed & first & ceiling \\", r"\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r["dataset"] != prev:
            out.append(r"\addlinespace")
        prev = r["dataset"]
        out.append(" & ".join([r["dataset"], tt(r["system"]), r["in_scope"], r["movable"],
                               r["changed_first"], r["first"], r["ceiling"]]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------- breakdown
KIND_ORDER = ["single", "multi", "typo", "implicit", "vague", "out_of_catalogue", "observation", "not_done"]
KIND_NAME = {"single": "one task", "multi": "two tasks", "typo": "with a typo", "implicit": "implicit object",
             "vague": "vague verb", "out_of_catalogue": "out of catalogue", "observation": "observation",
             "not_done": "not done"}


def breakdown_table(rows: List[Dict[str, str]], dataset: str = "synthetic-test") -> str:
    systems = ["ngram-VSH", "KL-VSH", "R-wait", "R"]
    sel = {(r["system"], r["kind"]): r for r in rows if r["dataset"] == dataset}
    out = [r"\begin{tabular}{@{}lr" + "rr" * len(systems) + r"@{}}", r"\toprule",
           r"& & " + " & ".join(r"\multicolumn{2}{c}{" + tt(s) + "}" for s in systems) + r" \\",
           "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(systems))),
           r"Kind of line & $n$ & " + " & ".join(["first", "hit@3"] * len(systems)) + r" \\", r"\midrule"]
    for kind in KIND_ORDER[:5]:
        n = int(sel[(systems[0], kind)]["in_scope"])
        cells = [KIND_NAME[kind], str(n)]
        for s in systems:
            r = sel[(s, kind)]
            cells += [pct(int(r["first"]) / n), pct(int(r["hit@3"]) / n)]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\midrule",
            r"& & " + " & ".join(r"\multicolumn{2}{c}{empty}" for _ in systems) + r" \\", r"\midrule"]
    for kind in KIND_ORDER[5:]:
        n = int(sel[(systems[0], kind)]["requests"])
        cells = [KIND_NAME[kind], str(n)]
        for s in systems:
            cells.append(r"\multicolumn{2}{c}{" + pct(int(sel[(s, kind)]["empty"]) / n) + "}")
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------- CLINC operating point
def clinc_table(op: Dict[str, Dict[str, float]]) -> str:
    out = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           r"System & threshold (val) & in-scope accuracy & \ldots{} without abstention & out-of-scope abstained \\",
           r"\midrule"]
    for name, r in op.items():
        out.append(" & ".join([tt(name), f"{r['threshold_from_val']:.2f}", pct(r["test_in_scope_accuracy"]),
                               pct(r["test_in_scope_accuracy_without_abstention"]), pct(r["test_oos_recall"])])
                   + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def main() -> None:
    summary = read("summary.csv")
    for ds in DATASETS:
        if any(r["dataset"] == ds for r in summary):
            write(f"summary_{ds}.tex", summary_table(ds, summary))
    comps = read("comparisons.csv")
    for ds in DATASETS:
        if any(r["dataset"] == ds for r in comps):
            write(f"comparisons_{ds}.tex", comparisons_table(comps, [ds]))
    write("rerank.tex", rerank_table(read("rerank.csv")))
    write("breakdown.tex", breakdown_table(read("breakdown.csv")))
    op_path = RES / "clinc_operating_point.json"
    if op_path.exists():
        write("clinc_operating_point.tex", clinc_table(json.loads(op_path.read_text())))
    overlap = json.loads((RES / "vocabulary_overlap.json").read_text())
    write("overlap.tex", "".join(
        rf"\newcommand{{\overlap{k.capitalize()}}}{{{v['covered']}/{v['variants']}}}" + "\n" for k, v in overlap.items()))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

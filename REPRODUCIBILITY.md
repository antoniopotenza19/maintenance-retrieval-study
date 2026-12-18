# Reproducibility

Every table and figure in the README and in the report is produced by the commands below from a fresh clone. Nothing is downloaded except the two public datasets, at pinned commits.

## Environment

| Requirement | Version used for the published results |
| --- | --- |
| Python | 3.9.6 (any 3.9+ should give identical tables) |
| Third-party Python packages | none; `pytest` only for the tests |
| Operating system | macOS 26 (arm64) |
| LaTeX (report only) | Tectonic 0.17 |

The library uses no randomness at query time. Randomness appears in three seeded places only: the synthetic generator (`random.Random(seed)`), the fold assignment (seed 0) and the bootstrap (seed 2026).

## Steps

```bash
python -m pytest -q
```

Expected: `41 passed`.

```bash
python scripts/fetch_data.py
```

Downloads MaintIE and CLINC150 into `data/external/` and checks five SHA-256 digests. Use `--check` to verify an existing copy without network access.

```bash
python experiments/run_experiments.py --public
```

Runs 21 configurations on the synthetic development and test collections and MaintIE, and 7 on CLINC150, in about one minute on a laptop. It writes the tables in `experiments/results/` and the per-request outcomes in `experiments/results/runs/` (not versioned, about 40 MB). Without `--public` only the synthetic collections run, and the output goes to `experiments/results/synthetic-only/`, so the published tables are left alone.

```bash
python experiments/analysis/vocabulary_overlap.py
python scripts/make_figures.py
python scripts/make_tables.py
```

The first writes `vocabulary_overlap.json`. The second writes the README figures in `docs/images/` and the report data in `paper/data/`; the third writes the report tables in `paper/tables/`. Both read only the result tables.

## Checking a rerun

`experiments/results/manifest.json` of the published run contains:

| Field | Value |
| --- | --- |
| `inputs_sha256.lexicon` | `b72d3fba4ceb14bab9d5d06edf71041f52503a98525157a75b3154c44bcd4bb4` |
| `inputs_sha256.maintie_gold` | `ef811cf4ffd0c90e6a13b1369e24e9d1d08f9a294d873ab4fb1a580096d7d6e0` |
| `inputs_sha256.maintie_scheme` | `5fe24b49a2dc14309db17f9314883f5481c76ebed8785b9bd5fe15e93d97cf73` |
| `inputs_sha256.clinc150` | `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0` |

If your inputs match, every column of `summary.csv` except `seconds`, and every other table, should be byte-identical after a rerun:

```bash
git diff --stat experiments/results paper/data docs/images
```

`code_sha256` changes with any edit of the library or the runner, and tells you whether a set of tables came from the published code.

## Compiling the report

```bash
cd paper
tectonic -X compile main.tex --outdir build
```

Tectonic downloads the LaTeX packages it needs on first use. The figures are drawn by TikZ and PGFPlots from the CSV files in `paper/data/`, so they follow any rerun. `paper/build/` is not versioned; the compiled PDF of each release is attached to the GitHub release.

## Known sources of variation

- `seconds` in `summary.csv` measures wall time and varies between machines.
- Python's `random` module is stable across 3.x versions for the functions used (`shuffle`, `choice`, `choices`, `random`), so the synthetic collections and the folds should not change. If they do, `tests/test_reproducibility.py` fails.
- MaintIE and CLINC150 are read from the pinned commits only; a different copy is refused by `fetch_data.py --check`.

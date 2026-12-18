# Evaluation protocol

## Order of work

1. The vocabulary was written and frozen.
2. The synthetic generator was written, with its own worker vocabulary.
3. All components and configurations were developed on the **synthetic development collection** (seed 2026). Two changes came out of that phase: the 0.5 confidence limit for clarification questions, and the restriction of `fitted new` / `put in new` to sentence patterns where the object follows the verb.
4. The configurations, the comparisons and the metrics were frozen in [`systems.py`](../src/catalogue_retrieval/systems.py) and [`run_experiments.py`](../experiments/run_experiments.py).
5. The synthetic **test** collection (seed 7), MaintIE and CLINC150 were then run once with the frozen code. No configuration was changed after that run.

The development results are reported too (`synthetic-dev` rows), but they are not evidence: they are the data the configurations were shaped on.

## Splits

| Collection | Split | Memory for a query |
| --- | --- | --- |
| Synthetic dev / test | 5 folds of whole jobs, assigned greedily by size after a seeded shuffle (seed 0) | labelled lines of the other four folds |
| MaintIE | 5 folds of groups of identical normalised texts (1 057 groups for 1 076 texts) | labelled texts of the other four folds |
| CLINC150 | official train / val / test | train utterances |

`splits.check_disjoint` aborts a run if a group appears on both sides. Systems without memory are fitted on the same folds, so every comparison is paired on the same requests.

## Metrics

Computed by `evaluation.metrics` from the stored per-request outcomes. Counts are kept as integers in [`summary.csv`](../experiments/results/summary.csv); rates are derived with explicit denominators.

| Metric | Over | Definition |
| --- | --- | --- |
| `first` | in scope | first proposal is an expected entry |
| `hit@k` | in scope | an expected entry among the first $k$ proposals |
| `complete@3` | in scope | all expected entries among the first 3 |
| `label_recall@3` | expected labels | share of expected entries found in the first 3 |
| `mrr@3` | in scope | mean of $1/\text{rank}$ of the first expected entry, 0 if beyond 3 |
| `empty_in_scope` | in scope | no proposal at all |
| `mean_length` | all | proposals shown, capped at 3 |
| `questions` | all | a clarification question was asked |
| `reachable` | in scope | an expected entry among the proposals **or** the question options |
| `oos_abstained` | out of scope | no proposal |
| `coverage` | all | share of requests with at least one proposal |
| `selective_risk` | answered | first proposal wrong, or any proposal on an out-of-scope request |

Options of a question are **not** proposals. A request answered only by a question scores 0 on `first` and `hit@k`. `reachable` is the score a perfect answer to every question would allow; it is an upper bound, not a result.

## Uncertainty

- **Single rates**: 95% Wilson score intervals (`first_low`, `first_high`, `hit3_low`, `hit3_high`).
- **Paired differences**: cluster bootstrap over groups. Whole groups are resampled with replacement (2 000 resamples, seed 2026), and both systems are evaluated on the same resample. The interval is the 2.5–97.5 percentile. `gained` and `lost` count the requests that only the challenger, or only the reference, got right.

The bootstrap interval is descriptive. With few discordant requests it can be too narrow, and `[0, 0]` only means no discordance was observed. No correction for multiple comparisons is applied; all pre-specified comparisons are reported, significant or not.

## Pre-specified comparisons

| Question | Reference → challenger | Collections |
| --- | --- | --- |
| RQ1 | `{bm25,tfidf,ngram}`: T → V, V → VS, VS → VSH | synthetic, MaintIE |
| RQ1 | `{bm25,tfidf,ngram}`: T → H | CLINC150 |
| RQ2 | bm25-V → K-V; L-VSH → KL-VSH | synthetic, MaintIE |
| RQ2 | bm25-H → L-H | CLINC150 |
| RQ4 | R-wait → R-wait+frame; R-wait → R-wait+nearest | synthetic, MaintIE |
| RQ6 | KL-VSH → KL-VSH-clar; R-wait → R | synthetic, MaintIE |
| REF | R-wait → L-VSH; R-wait → KL-VSH | synthetic, MaintIE |

Each comparison is reported on `first` and `hit@3`, over in-scope requests, in [`comparisons.csv`](../experiments/results/comparisons.csv).

## Post-hoc analyses

These were planned as descriptive curves, not as tests:

- **Coverage–length** (`coverage_length.csv`): stored candidate lists truncated where the fused score falls below a ratio $r \in \{0, 0.05, \dots, 1\}$ of the best score. Reports mean length, hit and first.
- **Risk–coverage** (`risk_coverage.csv`): answer only when the confidence of the first candidate is at least $t \in \{0, 0.01, \dots, 1\}$.
- **CLINC150 operating point** (`clinc_operating_point.json`): the threshold $t$ maximising $(\text{correct in-scope first} + \text{abstained out-of-scope}) / N$ on the validation split, smallest $t$ on ties, applied once to the test split.
- **Rerank headroom** (`rerank.csv`): for R-wait, the number of in-scope requests whose list has at least two proposals (*movable*), and the *ceiling*: requests with an expected entry anywhere in the list, i.e. the best `first` any permutation could reach.
- **Breakdown by kind** (`breakdown.csv`): synthetic results per kind of line (single, multi, implicit, typo, vague, observation, not done, out of catalogue).
- **Vocabulary overlap** (`vocabulary_overlap.json`): share of the generator's worker variants that the vocabulary knows.

## Run manifest

[`manifest.json`](../experiments/results/manifest.json) records the library version, the Python version, the seeds, the SHA-256 of every input (vocabulary, MaintIE gold file and scheme, CLINC150 data) and a SHA-256 over the source code of the library and the runner. A rerun with the same manifest must give identical tables; the `seconds` column is the only one that varies.

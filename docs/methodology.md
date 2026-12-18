# Methodology

This page describes each component as implemented in [`src/catalogue_retrieval/`](../src/catalogue_retrieval/). The [README](../README.md) gives the overview; the [report](../paper/) gives the motivation and related work.

## Data model

| Object | Fields | File |
| --- | --- | --- |
| `CatalogueEntry` | `id`, `title`, `aliases`, `attributes` (`action`, `object`, `family`), `generic` | `data.py` |
| `Request` | `id`, `text`, `labels` (a set of entry ids, possibly empty), `group`, `meta` | `data.py` |
| `Dataset` | `name`, `catalogue`, `requests`; saved as `catalogue.json` + `requests.jsonl` | `data.py` |

A request with an empty label set is *out of scope*: the correct behaviour is to show nothing. `group` ties together requests that must stay on the same side of a split, such as several descriptions of one job or identical texts.

`attributes` values may hold alternatives separated by `|` (`lubricate|grease`). Generic entries (`generic=True`) such as *Machine start-up assistance* have no object.

## Text normalisation

`text.normalize` lowercases, strips accents and replaces every non-alphanumeric character with a space. `text.tokens` then removes English stop words. **Negations and modal words are kept** (`not`, `no`, `will`), because they decide whether work was done.

## Technical vocabulary

[`resources/maintenance_en.json`](../src/catalogue_retrieval/resources/maintenance_en.json) lists canonical terms, each with a category and its variants:

```json
{"canonical": "replace", "category": "action", "variants": ["replaced", "repl", "c/o", "changed out", "swap", "r&r", "..."]}
```

It holds 67 canonical terms (27 actions, 40 objects) with 337 variants, plus two marker lists: `not_done` (`to be`, `pending`, `next shift`, …) and `partial` (`started`, `in progress`, …). `Lexicon.canonicalize` replaces the **longest** matching variant at each position with its canonical form, so `changed out` and `c/o` both become `replace`. Adding a variant that already maps to a different term raises an error, so the vocabulary has no silent conflicts.

The vocabulary was written for this study from general maintenance knowledge. It was frozen (SHA-256 `b72d3fba…4bb4`, recorded in every run manifest) before the synthetic generator was written and before any MaintIE text other than the two examples in the MaintIE documentation was read. The activity class table of the MaintIE scheme was known when it was written.

**Profiles.** `V` applies the vocabulary to both queries and catalogue texts. Without `V`, the lexical channels see raw tokens only.

## Lexical channels

All lexical channels share `index.SparseIndex`: an inverted index over *units*, each unit a token list tied to one entry. With `units="entry"` (the default) the title, aliases and remembered descriptions of an entry form one document; with `units="form"` each is scored separately and the entry keeps the best. Ties are broken by catalogue order, so every ranking is deterministic.

| Channel | Features | Score |
| --- | --- | --- |
| `bm25` | word tokens | BM25, $k_1 = 1.2$, $b = 0.75$, IDF $\ln(1 + \frac{N - n_t + 0.5}{n_t + 0.5})$, each query term counted once |
| `tfidf` | word tokens | cosine of $(1 + \ln f)\cdot(1 + \ln\frac{N+1}{n_t+1})$ vectors |
| `ngram` | character 3–5-grams of each token, padded `#tok#` | same TF-IDF cosine |

TF-IDF and n-gram scores lie in $[0, 1]$; BM25 scores do not, and are never used as a confidence.

## Structured channel

**Clauses.** `structure.split_clauses` splits the normalised text at `, ; . + &`, at a spaced hyphen, and at the connectives `and`, `then`, `plus`, `also`, `after`, `before`, `followed`.

**Frames.** Each clause becomes a `Frame(actions, objects, not_done, partial)` after vocabulary canonicalisation. Two inheritance rules recover elliptic text:

- a clause with objects but no action inherits the actions of the previous clause (`replaced belt and pulley`);
- a clause with an action but no object inherits the objects of the previous clause (`replaced bearing and greased`).

`not_done` is set when a `not_done` marker occurs in the clause, and is carried over together with an inherited action.

**Matching.** `StructuredMatcher` scores each entry against each frame and keeps the best frame:

| Frame confirms | Score | Reason label |
| --- | --- | --- |
| an action and the object of the entry | 1.0 | `action+object` |
| an action, and an object of the same family as the entry's object (`replaced coupling` against a bearing entry: both *rotating*) | 0.6 | `action+family` |
| the object, but no action | 0.4 | `object-only` |
| an action, for an entry with no object | 0.35 | `action-only` |

The reason label is kept with the candidate; the decision policy uses it. Families are read from the catalogue attributes, never inferred.

## Memory

With profile `H`, every labelled request of the training folds is added as an extra text of each of its labels. On CLINC150 the training split is the memory. Memory is the only component fitted on data, and it is refitted for every fold.

## Fusion

`fusion.rrf` combines the channel rankings by Reciprocal Rank Fusion with $k = 60$:

$$\mathrm{RRF}(d) = \sum_c \frac{w_c}{k + \mathrm{rank}_c(d)}$$

All weights $w_c$ are 1 in the frozen configurations. Only the top `depth = 10` of each channel are fused. Ties keep the order of first appearance.

The **confidence** of a fused candidate is the highest bounded score it received (TF-IDF cosine, n-gram cosine or structured score). It is used for abstention and for the clarification rule. It is not calibrated as a probability.

## Decision policy

`pipeline.decide(candidates, frames, policy)` applies, in order:

1. **Truncation.** Keep the candidates whose fused score is at least `ratio` × the best score, at most `max_items` (3). With `ratio = 0` the list is always full.
2. **Abstention.** If `min_confidence > 0` and the first candidate's confidence is lower, show nothing.
3. **Clarification** (only with `clarify=True`):
   - *state*: every frame that has an action is `not_done`. The kept candidates become the options of the question *was it carried out?*; nothing is proposed.
   - *action* / *object*: no candidate has a complete match, at least two have an incomplete one, the first is incomplete, and its confidence is below `clarify_below` (0.5). The incomplete candidates become the options.

A `Decision` holds `proposals`, `question`, `options`, `abstained`, `confidence` and the candidate list. Nothing is ever preselected.

## Reference system

`AdaptiveConsensus` wraps a base system (here `K-clar`: structured matching with clarification) and may add **one** lexical alternative. The alternative must be in the top 2 of both BM25 and n-grams (profile VSH), and is considered only when the base list is empty, when a question is open, or when it has one item with confidence below 0.5.

- `R-wait` leaves the decision untouched while a question is open. Its scores measure retrieval without guessing the technician's answer.
- `R` may add the alternative next to an open question, but only from that question's options.

The design follows the *structure* of a rule-based assistant built in the industrial project that motivated the study. Its rules, vocabulary and thresholds are not those of that assistant.

## Rerankers

A reranker receives a decision and may only permute its proposals. It does nothing when a question is open or when fewer than two items are proposed.

- **Frame overlap** (`R-wait+frame`): orders proposals by the share of words of the entry's attributes (action, object, family) that occur in the analysed request, keeping the original order on ties.
- **Nearest form** (`R-wait+nearest`): orders proposals by the best character n-gram cosine between the request and any single text of the entry (title, alias or remembered description), keeping the original order on ties.

## Synthetic collection

[`datasets/synthetic.py`](../src/catalogue_retrieval/datasets/synthetic.py) invents a plant with 30 object types in 8 families, 12 actions and 75 allowed action–object pairs, plus 4 generic entries. Each *job* is a report on one machine (`P-101`, `CV-7`, `line 3`, …) with one to five lines. Each line is drawn independently and written with a separate **worker vocabulary**: past tenses, abbreviations, slang such as `nipped up`, and six sentence patterns.

| Kind of line | Probability per line | Expected entries |
| --- | --- | --- |
| out-of-catalogue work (`attended safety meeting`) | 0.05 | none |
| observation (`pump noisy on P-101`) | 0.04 | none |
| work not done (`seal to be replaced next shift`) | 0.04 | none |
| vague verb (`sorted pump on P-204`) | 0.04 | one |
| two tasks joined by `and`, `,`, `+` or `then` | 0.15 | both |
| one task | the rest | one |

A single-task line leaves the object implicit (`replaced it`) with probability 0.06. Every line then receives a typo in one word of five or more letters with probability 0.15.

The generator never imports the retrieval vocabulary; a unit test checks the syntax tree. Seed 2026 is the development collection (shipped in [`examples/synthetic/`](../examples/synthetic/)); seed 7 is the test collection.

## Public collections

**MaintIE.** The catalogue is the 16 leaf *Activity* classes of the MaintIE scheme (`A-Replace`, `A-Inspect`, …). Titles are the class names; aliases are the example terms in the scheme table. The structured attributes come from a fixed mapping of classes to vocabulary actions (`MAINTIE_ACTIONS` in `datasets/public.py`); `Admin` and `Perform` have no action. Labels are the activity classes annotated in each text. Texts that are identical after normalisation form one group.

**CLINC150.** The catalogue is the 150 intents, titled by their names (`transfer`, `pin_change`, …), with no aliases. The training utterances form the memory. The validation split is used once, to choose an abstention threshold; the test split is used once, to report it.

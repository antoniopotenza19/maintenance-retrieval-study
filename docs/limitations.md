# Limitations

The study is exploratory. These limits bound what its numbers can support.

## Validity of the data

- **Synthetic labels are the generator's assumptions.** The expected entries of a synthetic line are what the generator decided. A high synthetic score means agreement with those assumptions, not with how technicians write.
- **One author wrote both sides.** The vocabulary and the generator were written by the same author, in that order, with separate word lists. About a quarter of the worker variants are unknown to the vocabulary, but the two still share one person's idea of maintenance English.
- **MaintIE is a proxy task.** Its 16 *Activity* classes are much coarser than a plant's task catalogue, and an annotated activity is not the task a planner would have recorded. Texts without an annotated activity are treated as requests with no answer, although many describe a fault that would lead to work.
- **The vocabulary knew the MaintIE scheme.** The activity class table of the MaintIE scheme was known when the vocabulary was written, and the class-to-action table in `datasets/public.py` was written for this study. The structured channel is therefore favoured on MaintIE. No MaintIE text beyond the two examples in its documentation was read before the run.
- **CLINC150 is not maintenance.** It checks the lexical and abstention code on a standard dataset with out-of-scope queries; it says nothing about the domain.
- **English only.** The vocabulary, the stop words and the generator are English.

## Validity of the protocol

- **Questions are never answered.** Every clarification question is scored as if the technician had not replied. `reachable` gives the optimistic bound. The real value of asking depends on answer rate, answer quality and interruption cost, none of which was measured.
- **No user study.** No technician used the suggestions. Effects such as anchoring on the first suggestion, or ignoring a list of three, are argued from the literature and from the design of the industrial project, not measured.
- **One development collection.** Configurations were shaped on one synthetic seed. They may be tuned to that seed's quirks in ways that the test seed, drawn from the same generator, does not reveal.
- **Descriptive intervals.** Bootstrap intervals are not corrected for the number of comparisons and can be narrow when few requests differ.
- **Fixed hyper-parameters.** BM25 $k_1$, $b$, the RRF $k$, the n-gram range and the structured scores were chosen once, before or during development, and never searched over a grid. Other values could change the ranking of close configurations.

## Scope of the methods

- **No dense or neural model is run here.** The library stays on the Python standard library. It has a `FunctionReranker` hook for such models, but the repository reports no result for them.
- **No graph.** The structured channel uses a flat vocabulary with object families, not a knowledge graph.
- **No learning to rank.** Memory is the only component fitted on data.

## Relation to the industrial project

The method was developed in an industrial project on maintenance reports. That project's data, vocabulary, catalogue, code and quantitative results are confidential and are not in this repository. None of the public numbers should be read as an estimate of its performance.

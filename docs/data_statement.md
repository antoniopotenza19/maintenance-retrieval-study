# Data statement

## What is in this repository

| Item | Origin | Licence |
| --- | --- | --- |
| `src/catalogue_retrieval/resources/maintenance_en.json` | written for this study from general maintenance knowledge | MIT (with the code) |
| `src/catalogue_retrieval/datasets/synthetic.py` and its output | invented for this study: plant, tags, catalogue, every line | MIT (with the code) |
| `examples/synthetic/` | output of the generator, seed 2026 | MIT (with the code) |
| `experiments/results/` | aggregate tables computed from synthetic and public data | CC BY 4.0 |
| `paper/data/` | the subsets of those tables drawn in the report | CC BY 4.0 |

Equipment tags such as `P-101` or `CV-7` are generic placeholders used in many textbooks; they do not refer to any plant.

## What is not in this repository

- **Public datasets.** MaintIE and CLINC150 are downloaded by [`scripts/fetch_data.py`](../scripts/fetch_data.py) into `data/external/`, which is never versioned. Per-request outputs (`experiments/results/runs/`), which quote the public texts, are not versioned either.
- **Industrial data.** No record, text, code, identifier, vocabulary, catalogue, configuration, model, embedding, screenshot or result of the industrial project that motivated the study is included, in any form. The repository was written from scratch; it has no history in common with any private repository.

## Public datasets

| Dataset | Version | Files and SHA-256 | Licence | Use here |
| --- | --- | --- | --- | --- |
| MaintIE (Bikaun et al., LREC-COLING 2024) | `nlp-tlp/maintie`, commit `825e7710` | `data/gold_release.json` `ef811cf4…d7d6e0`; `SCHEME.md` `5fe24b49…cf73`; `LICENSE.md` `a406579c…` | MIT | activity identification over 16 classes |
| CLINC150 (Larson et al., EMNLP 2019) | `clinc/oos-eval`, commit `828f8093` | `data/data_full.json` `36923c37…56e0`; `LICENSE` `e6bc9e9c…` | CC BY 3.0 | intent retrieval with out-of-scope queries |

Full digests are in `scripts/fetch_data.py` and in every run manifest. MaintIE's licence file carries a template copyright line; the dataset is credited to its authors as above.

## Confidentiality checks

Before every release:

1. `.gitignore` is an **allowlist**: only named top-level files and folders can be versioned.
2. [`scripts/check_public.py`](../scripts/check_public.py) scans the versioned files and the Git metadata for secrets, local paths, e-mail addresses, binary and archive files, PDF metadata, large files and non-allowlisted paths. It exits with an error on any finding.
   [`scripts/release_manifest.py`](../scripts/release_manifest.py) writes `PUBLIC_RELEASE.json`, the SHA-256 and size of every published file; `--check` verifies a checkout against it.
3. A second, private list of confidential terms is checked by the maintainer outside this repository. That list is not published, because publishing it would disclose what it protects.
4. The tracked files are reviewed by hand, and `PUBLIC_RELEASE.json` records the SHA-256 and size of each.

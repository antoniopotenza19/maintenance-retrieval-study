# Contributing

This repository accompanies a finished exploratory study. Its results are frozen at release v1.0.0, so changes that alter a published number are not merged into that release.

Issues are welcome for:

- errors in the code, the report or the documentation;
- results that do not reproduce with the steps in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md);
- unclear or missing descriptions of the method.

When you report a reproduction problem, include your Python version, your operating system, and the `code_sha256` and `inputs_sha256` fields of `experiments/results/manifest.json` after your run.

Pull requests should keep the library on the Python standard library only, and add a test in `tests/` for any change in behaviour. Run `python -m pytest -q` and `python scripts/check_public.py` before opening one.

Do not submit real maintenance records, company names, plant identifiers or any text you are not allowed to publish, not even in an issue.

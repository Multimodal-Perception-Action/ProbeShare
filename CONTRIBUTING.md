# Contributing to ProbeShare

Run the CPU example and tests from the repository root before submitting a change.

```bash
python -m pip install -e .
python -m examples.quickstart
python -m unittest discover -s tests -v
```

Use `ruff check .` and `ruff format --check .` to check style. Include a regression test for changes to probe selection, action preprocessing, scoring or the paired evaluation protocol.

For simulator results, include the task, start, search settings, GPU model and software versions. Keep timing runs separate from prediction audits. Share the smallest example that reproduces the issue and omit personal paths, access credentials, raw demonstrations and third-party weights.

The [evaluation](docs/evaluation.md) and [training](docs/training.md) guides describe the optional research environment.

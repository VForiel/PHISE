# Contributing to PHISE

Thank you for helping! Reports of wrong results are as valuable as code: open an issue with a minimal script and a
seed.

## How PHISE is developed

- The model and its approximations are described in `docs/design.md`; a change of the model updates that page.
- **No silent change of results.** The results of version 0.1.1 are frozen in `tests/reference/`. A change of a
  numerical result is accepted only with an entry `Cn` in `CHANGELOG.md` (cause, effect on the results).
- **Tests first**, with expected values from independent sources (analytical results, publications, astropy,
  scipy), never from running the code under test. Test commits are separate: `test(scope): …`; changing an
  existing test needs `test(scope)!: …` and a justification in the commit body.
- **Readable code**: a physicist should read the code like the equations. Units at every public boundary
  (`astropy.units`), Greek names with ASCII aliases, explicit random generators, no `print`.

## Setting up

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev,docs]"   # .venv\Scripts\python.exe on Windows
.venv/bin/python -m pytest                          # fast tests; add -m slow for the long ones
.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check . && .venv/bin/python -m pyright
.venv/bin/python -m sphinx -W -b html docs docs/_build/html
```

Commits follow Conventional Commits in English (`fix: …`, `feat: …`, `test: …`).

# Contributing to CATCH

Bug reports and pull requests are welcome on
[GitHub](https://github.com/laltman2/CATCH/issues).

## Setting up

Keep the virtual environment **outside** the repository:

```sh
python3 -m venv ~/python/venvs/catch
~/python/venvs/catch/bin/pip install -e ".[dev,train]"
~/python/venvs/catch/bin/python -m pytest
```

The package is in `src/CATCH`; the editable install makes `import CATCH` work
from anywhere, and the tests import the installed package.  The `train` extra
installs pylorenzmie, for the fits, the training and the evaluation harness;
without it the tests that need it are skipped.  The tests use models with
random weights (`tests/random_models.py`), except the few that check the
shipped ones.

Other commands: `python -m pytest --cov` (coverage), `ruff check .` (lint),
`pyright` (types; CI pins the version, `pip install pyright==1.1.414`),
`python -m sphinx -W -b html docs docs/_build/html` (the documentation, after
`pip install -r docs/requirements.txt`) and `pre-commit install` (runs ruff
before each commit).

## Style

* Python 3.11 or later. Lines are at most 79 characters.
* Single quotes, including in docstrings. American spelling.
* NumPy-style docstrings with `Parameters`, `Returns`, `Raises` and `Notes`;
  give the default and the units of every parameter.  Lengths are in
  micrometers, except coordinates in an image, which are in pixels.
* `snake_case` for attributes. Annotate public signatures.
* Fix lint findings rather than silencing them.

## Tests

Tests are in `tests/`, use `unittest`, and run under pytest.  Mock hardware
and heavy models (trained weights).  Mark `if __name__ == '__main__':`
guards `# pragma: no cover`.  Test data go under `tests/data/`.

## Media

Media files (PNG, JPG, GIF, AVI, MP4) belong under `docs/`.

## Releasing (maintainers)

The package is published on PyPI as `catch-python`; the import name stays
`CATCH`.
`pyproject.toml` holds the only copy of the version.  To release: update
`CHANGELOG.md`, change `version` in `pyproject.toml`, push to `master`, wait
for the Tests workflow to pass, then tag and push the tag.  The macOS workflow
is apart and does not hold up a release, because GitHub often has no macOS
runner: run the tests on a Mac before tagging if it did not run.

```sh
git tag -a vX.Y.Z -m "CATCH X.Y.Z" && git push origin vX.Y.Z
```

The tag builds the package and publishes it to PyPI (`publish.yml`, which
waits for the Tests workflow on that commit, and creates the GitHub release
after the upload) and updates the version and date in `CITATION.cff`
(`update-citation.yml`; do not edit them by hand).  A version
cannot be published twice.  Before the first release, the PyPI project
`catch-python` needs a trusted publisher (owner `laltman2`, repository
`CATCH`, workflow `publish.yml`, environment `pypi`), and the repository
needs an environment named `pypi`.

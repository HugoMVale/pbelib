# Repository instructions

## Start here

- `specs/design.md` is the design, and `specs/PLAN.md` tracks progress. Read both before changing code.
- One milestone of `specs/PLAN.md` is one branch and one pull request. Tick its boxes in the same pull
  request, and do not start a milestone before those it depends on are reviewed.
- If the work departs from the design, update `specs/design.md` and the decision log of `specs/PLAN.md`.
- Never publish on crates.io or PyPI without explicit approval by Hugo.

## Project structure

- `crates/pbelib/`: the Rust library. All numerical code is here.
- `crates/pbelib-python/`: PyO3 bindings, the module `pbelib._core`. It only converts data.
- `crates/pbelib-wasm/`: calculations of the interactive gallery, compiled to WebAssembly. Not published. The
  figures are in `docs/_static/gallery.js`, without other libraries.
- `python/pbelib/`: the public Python API. `_core.pyi` has the types of the native module.
- `tests/python/`: tests of the Python package. Rust tests are next to the code or in
  `crates/pbelib/tests/`.
- `scripts/reference/`: Fortran program that generates `crates/pbelib/tests/data/pbepack.json` with
  pbepack and HR-WENO. It needs the mamba environment `fortran`; the command is in `app/main.f90`.
- `docs/`: the site, in reStructuredText. `docs/python/` is for Python, `docs/rust.rst` leads to rustdoc, and
  the rest is for both languages. The examples in `docs/python/guide.rst` and in `README.md` are tested.
- `crates/pbelib/src/guide.md`: the user guide for Rust, part of rustdoc. If a function or its use changes,
  update both guides; each is written in the style of its language.
- `docs/build.py` builds the site and the rustdoc below it, and checks the links between them.
- `examples/` (Python) and `crates/pbelib/examples/` (Rust): scripts shown in `docs/gallery/`, all tested. The
  figures are drawn by the Python scripts when the site is built. `benchmarks/run.py` writes the
  tables of `docs/benchmarks.rst`; run it again if the speed or the methods change.

## Setup and checks

```sh
uv sync                      # also compiles the native module; add `--group docs` for the site
cargo test --workspace
cargo test --package pbelib --no-default-features    # only the embedded mode
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run --group browser pyrefly check
uv run --group docs docs/build.py    # `--static` without the interactive gallery
uv run --group browser pytest tests/browser    # the site must be built; see the file for the browser
uv run pre-commit install    # runs the lint and type checks before each push
```

## Code conventions

- The minimum Rust version is `rust-version` in `Cargo.toml`; CI tests it.
- No unsafe code in `crates/pbelib`, and no panics on invalid input: return an error.
- Public items need documentation. Cite the equation and the paper of numerical methods.
- Verify numerical changes against analytical solutions or conservation laws, not only against stored
  results. Every error corrected needs a test.
- Reference data in `tests/` is never edited by hand, nor regenerated just to make a test pass.
- Public Python functions need full NumPy-style docstrings, with one entry per parameter. Tests need a
  one-line docstring. All Python code has type hints and passes Pyrefly.
- Exceptions raised by functions of the user in Python must reach the caller unchanged.

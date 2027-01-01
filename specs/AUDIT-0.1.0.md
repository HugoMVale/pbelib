# Audit for version 0.1.0

Date: 2027-01-01. Commit: `87d2cf7`. Scope: what [design.md](design.md) includes in 0.1.0. Only this file was added.

## Verdict

**Almost ready. Fix 1 to 4 before publishing.** No error was found in the numerical methods. There are two bugs in
`solve`, one cosmetic defect in the README of the crate, and a risk in the order of the release steps. The other
findings are small, and can be fixed now or in 0.1.1.

| # | Finding | Priority |
|:--|:--|:--|
| 1 | `tsit45` fails if a requested time is just after a step | Before release |
| 2 | `stop` ends the integration at once if its value stays 0, e.g. `lambda t, u, y: t > 5` | Before release |
| 3 | Hidden doctest lines are visible in the README on crates.io | Before release |
| 4 | The crate is published before the release workflow has tested that commit | Before release |
| 5 | Negative fragment distributions are accepted | Should fix |
| 6 | Python: a second `Flow` is ignored silently | Should fix |
| 7 | Python: errors of `t_eval` name `times` | Should fix |
| 8 | Without default features, a doctest and rustdoc fail | Should fix |
| 9 | The wheels have no license texts of the linked crates | Should fix |
| 10 | The unit tests of the published crate do not compile | Minor |
| 11 | Very long time spans fail, with a misleading message | Minor |
| 12 | Short events can be missed, and this is not documented | Minor |
| 13 | Small inconsistencies of the interface and documents | Minor |

## Before release

### 1. `tsit45` fails if a requested time is just after a step

[solve.rs:860](../crates/pbelib/src/solve.rs#L860). `normalized(t)` can be rounded to slightly before the start of the
current step. The solver then refuses to interpolate:

```text
IntegrationError: the integration failed at t = 0.088...: ODE solver error: Interpolation time is not
within the current step. Step size is zero after calling state_mut()
```

| Times requested (`tsit45`) | Solves that fail |
|:--|:--|
| Interior steps of an earlier solution, rounded to 15 digits | 71 of 3062 |
| The next floating-point number after each interior step | 306 of 3062 |
| The steps themselves, unchanged | 0 of 4252 |
| `linspace` with 50 to 5000 points | 0 of 5789 |

`bdf` did not fail in any of these cases. It is rare, but a valid input gives an error, and the typical trigger is times
that were saved to a text file.

**Fix**, tested in a copy (0 failures in 4634 solves of each of the first two types):

```rust
let previous = guard.time.get(); // before `guard.time.set(reached)`
...
store(&mut solution, t, normalized(t).max(previous).min(reached))?;
```

Add a regression test with the next floating-point number after each step.

### 2. `stop` ends the integration at once if its value stays 0

The documentation says that the integration stops when the function *changes sign*, and that it can be 0 at the initial
time. However, `diffsol` also reports a root if the value is still 0 after the first step:

| `stop` | `bdf` stops at | `tsit45` stops at |
|:--|:--|:--|
| `lambda t, u, y: t > 5` | 1.8e-6 | 4.1e-4 |
| `lambda t, u, y: 0.0` | 1.8e-6 | 4.1e-4 |

`stop_reason` is `'condition'`, so the result looks correct. A Boolean condition is an easy mistake in Python. The
same happens with a numerical function that is 0 for some time, such as the density in a cell that is still empty.
Rust is also affected by the latter.

**Fix**: ignore a root if the function has been 0 since the start. In Python, also raise `TypeError` if `stop` returns
a Boolean, with a message that explains what to return. Test both.

### 3. Hidden doctest lines are visible in the README on crates.io

[crates/pbelib/README.md:25-26](../crates/pbelib/README.md#L25). Only rustdoc hides lines that begin with `# `. On
crates.io and GitHub, the example ends with

```text
# assert!(numbers[solution.len() - 1] < numbers[0]);
# Ok::<(), pbelib::Error>(())
```

The README of a published version cannot be changed. **Fix**: put the example in a visible
`fn main() -> pbelib::Result<()>`, and move the assertion to a test. `test_readme_rust` compares both READMEs, so
change them together.

### 4. The crate is published before the release workflow has tested that commit

In [RELEASE.md](RELEASE.md), the first step is `cargo publish` by hand. The workflow *Release*, with the wheels for all
platforms, comes later. If it finds a problem, version 0.1.0 of the crate is already permanent, and the fix needs
0.1.1, or the crate and the Python package will differ.

**Fix**: make this the order for the first release:

1. Start *Release* on `main` **without** *publish*, and wait until it is green.
2. Check out exactly that commit, and run `cargo publish --locked --package pbelib`.
3. Configure trusted publishing, and start *Release* with *publish* on the same commit.

## Should fix

### 5. Negative fragment distributions are accepted

[breakage.rs](../crates/pbelib/src/terms/breakage.rs) checks only the total volume of the fragments. With
`Daughters.self_similar(lambda z: 2 + 40 * (z - 2/3))`, which is negative for z < 0.62 but has the right volume, there is
no error, and 0.2 particles become -40 at t = 2. Negative *discrete* fragments and invariant frequencies are errors, so
this is also inconsistent. **Fix**: an error for negative values. If a small negative value from rounding is a concern,
allow a tolerance relative to the largest value.

### 6. Python: a second `Flow` is ignored silently

[_pbe.py:166-173](../python/pbelib/_pbe.py#L166). `Pbe1(grid, flow=[flow1, flow2])` uses only `flow1`. Rust returns an
error. **Fix**: accept only a `Flow` or `None`, or raise an error for more than one.

### 7. Python: errors of `t_eval` name `times`

`t_eval=[0, 2]` for a final time of 1 gives ``invalid `times`: ...``, which is not an argument in Python. **Fix**: check
`t_eval` in `_pbe.py`, or change the name in the bindings.

### 8. Without default features, a doctest and rustdoc fail

The guides recommend `default-features = false` for the embedded mode. The library works, but:

- `cargo test -p pbelib --no-default-features`: the example of the README does not compile, because it uses `solve`.
- `cargo doc -p pbelib --no-deps --no-default-features` with `-D warnings`: unresolved links in
  [pbe.rs:23](../crates/pbelib/src/pbe.rs#L23) and [terms/mod.rs:237](../crates/pbelib/src/terms/mod.rs#L237).

CI runs only Clippy for this configuration. docs.rs is not affected, because it uses all features. **Fix**: include the
README in `lib.rs` only with `solver`, or make its example conditional, and add the tests to CI.

### 9. The wheels have no license texts of the linked crates

The dependency tree of the native module has about 106 crates. Most are MIT or Apache-2.0, and two are only
BSD-2-Clause. These licenses require their text in binary distributions. The wheel has only the license of pbelib, and
an SBOM with the names of the licenses. **Fix**: generate a file with all texts, for example with `cargo-about`, and
add it to `license-files`.

## Minor

### 10. The unit tests of the published crate do not compile

`exclude = ["tests/"]` removes `pbepack.json`, but the unit tests in [weno.rs:252](../crates/pbelib/src/weno.rs#L252)
and [growth.rs:403](../crates/pbelib/src/terms/growth.rs#L403) include it. Users are not affected, only those who test the
package itself, such as Linux distributions. **Fix**: include that file in the package, or move these tests.

### 11. Very long time spans fail, with a misleading message

The time is normalized, and the smallest step of `diffsol` is about 2e-16 of the span. Breakage with a linear
frequency worked until (rate constant) × (time span) = 1e9, and failed from 1e12, with "the steps became too small; the
solution may become infinite, or the absolute tolerances may be too small". **Fix**: mention a shorter time span in
that message, and the limit in the guides. Also, very small times are shown as `t = 0.00000000003514048502934202`; use
the format `{t:e}` for them.

### 12. Short events can be missed, and this is not documented

A source that is active only for 50 < t < 51 was ignored in an integration from 0 to 100, with both methods and without
any warning. This is normal for solvers with adaptive steps, but there is no option for the largest step. **Fix**: add a
sentence to both guides: split the integration at such times. An option `max_step` can come later.

### 13. Small inconsistencies

- Python: negative `max_steps` and `ncells` raise `OverflowError`; the docstring of `solve` promises `ValueError`.
- An invalid invariant frequency is found by `build` for breakage, but only in the first calculation for aggregation and
  nucleation. This includes constants in Python, such as `Aggregation(-1.0)`.
- Rust: `Solution` has no accessor for its grid; the Python class has `grid`.
- Rust: `Problem` is not `Send`, because its functions do not need to be. `Pbe1` is.
- [design.md:88](design.md#L88) still says that "M6 will need" finite differences; M6 is done.
- [design.md:89](design.md#L89) says that the Jacobian costs 4 to 6 times as much as `rhs`. The published tables give
  about 2 to 5.5 times.
- `CITATION.cff` has no `version` or `date-released`. Add them in the release, and to the steps in `RELEASE.md`.

## What was checked

All Rust and Python code of the library was read, with the tests, documentation, examples and workflows. The commands
ran in a clean copy of the repository, on Linux with Rust 1.101.

| Check | Result |
|:--|:--|
| `cargo fmt`, Clippy (with and without `solver`) | Pass |
| `cargo test --workspace` | Pass |
| `cargo test --no-default-features` | 1 doctest fails (8) |
| Ruff, Pyrefly | Pass |
| `pytest` | 87 pass; 100% coverage of the Python code |
| Site with `--static`, including links between its parts | Builds without warnings |
| `pbelib-wasm` for `wasm32-unknown-unknown` | Compiles; its native tests pass |
| `cargo package`, with verification | Pass |
| Source package → wheel → all tests in a clean Python 3.12 | Pass |
| `benchmarks/run.py` | Same errors as published; similar times on the same type of processor |
| Conservation for aggregation, breakage and growth, both methods, including losses | Agrees to at least 6 digits |
| `Ctrl-C`, several threads, grids of 1 to 4 cells, pickling of grids and solutions | Work |
| DOIs of the two main papers | Resolve |

## What was not checked

- The state of CI, and whether the name `pbelib` is free on crates.io and PyPI. No query with the name of the project was
  sent to external services. Check both by hand before publishing.
- The interactive gallery in a browser: `wasm-bindgen` and the browser are not installed here.
- Rust 1.90, macOS, Windows, ARM, and the oldest versions of the Python dependencies. CI tests most of these, and the
  workflow *Release* the wheels. The wheel for Intel Macs is built but never tested.
- Security advisories of the dependencies: `cargo-deny` is not installed here, but runs in CI.
- The reference data was not generated again with Fortran.

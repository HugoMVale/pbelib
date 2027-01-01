# How to release

Nothing is published without explicit approval by Hugo.

## Only for the first release

A published version cannot be changed, and the crate has to be published by hand. Therefore, the workflow must
test the commit first. Merge nothing into `main` between steps 3 and 6, so that the crate, the Python package and
the tag are all from the same commit.

1. **PyPI**: in the settings of the account, under *Publishing*, add a pending publisher: project `pbelib`,
   repository `HugoMVale/pbelib`, workflow `release.yml`, environment `pypi`.
2. **GitHub** (recommended): in the settings of the repository, create the environments `crates-io` and `pypi`,
   with Hugo as required reviewer. Each publication then needs another confirmation.
3. **Test**: prepare the version as in step 1 of [every release](#every-release). After it is merged, start the
   workflow *Release* on `main` **without** the option *publish*, and wait until all jobs are green. If one fails,
   correct it in a pull request and repeat this step.
4. **crates.io**: check out exactly the commit that was tested, which the page of the workflow shows. Run
   `cargo login` and `cargo publish --locked --package pbelib`.
5. In the settings of the crate, add a trusted publisher: repository `HugoMVale/pbelib`, workflow `release.yml`,
   environment `crates-io`.
6. Start *Release* on `main` again, now with *publish*. The commit must still be the same. The workflow finds
   that the crate is published, and skips that step.

## Every release

1. In a pull request, set `version` in `Cargo.toml` and write the entry `## x.y.z` in `CHANGELOG.md`.
   Set `version` and `date-released` in `CITATION.cff`, with the day of the publication. Run `cargo update --workspace` and `uv lock` to update the lock files.
2. After it is merged, start the workflow *Release* on `main` with the option *publish*. It runs all tests,
   builds and tests the packages, publishes them, and creates the tag and the release on GitHub. If this version
   is already on crates.io, that step is skipped.

# How to release

Nothing is published without explicit approval by Hugo.

## Only for the first release

1. **crates.io**: the first version of a crate must be published by hand. In an updated copy of `main`, run
   `cargo login` and `cargo publish --package pbelib`. Then, in the settings of the crate, add a trusted
   publisher: repository `HugoMVale/pbelib`, workflow `release.yml`, environment `crates-io`.
2. **PyPI**: in the settings of the account, under *Publishing*, add a pending publisher: project `pbelib`,
   repository `HugoMVale/pbelib`, workflow `release.yml`, environment `pypi`.
3. **GitHub** (recommended): in the settings of the repository, create the environments `crates-io` and `pypi`,
   with Hugo as required reviewer. Each publication then needs another confirmation.

## Every release

1. In a pull request, set `version` in `Cargo.toml` and write the entry `## x.y.z` in `CHANGELOG.md`.
   Run `cargo update --workspace` and `uv lock` to update the lock files.
2. After it is merged, start the workflow *Release* on `main` with the option *publish*. It runs all tests,
   builds and tests the packages, publishes them, and creates the tag and the release on GitHub. If this version
   is already on crates.io, that step is skipped.

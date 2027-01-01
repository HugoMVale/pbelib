"""Build the site: the pages of Sphinx, and those of the Rust library in `rust/`.

Usage: `uv run --group docs docs/build.py [--static] [output]`

With `--static`, the gallery has no interactive figures. They need the target
`wasm32-unknown-unknown` of Rust, and the program `wasm-bindgen`.

Warnings are errors, and so are links between the two parts that have no target.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urldefrag

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://hugomvale.github.io/pbelib/"


def build_wasm(output: Path) -> None:
    """Compile the calculations of the gallery to WebAssembly."""
    target = "wasm32-unknown-unknown"
    lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    match = re.search(r'name = "wasm-bindgen"\nversion = "(.+)"', lock)
    assert match
    version = match[1]
    program = shutil.which("wasm-bindgen")
    if program is None or version not in subprocess.check_output(
        [program, "-V"], text=True
    ):
        sys.exit(
            f"The interactive gallery needs wasm-bindgen {version}:\n"
            f"  rustup target add {target}\n"
            f"  cargo install --locked wasm-bindgen-cli@{version}\n"
            "To build the site without it, use `--static`."
        )
    cargo = ["cargo", "build", "--quiet", "--locked", "--release", "--target", target]
    subprocess.run([*cargo, "--package", "pbelib-wasm"], cwd=ROOT, check=True)
    module = ROOT / "target" / target / "release/pbelib_wasm.wasm"
    directory = output / "_static/wasm"
    options = ["--target", "web", "--no-typescript", "--out-dir", str(directory)]
    subprocess.run([program, *options, str(module)], check=True)


def build(output: Path) -> None:
    """Build both parts at the same time."""
    # With its own directory, so that there are no pages of other crates
    target = ROOT / "target/site"
    cargo = ["cargo", "doc", "--quiet", "--locked", "--package", "pbelib", "--no-deps"]
    flags = os.environ.get("RUSTDOCFLAGS", "") + " -D warnings"
    rust = subprocess.Popen(
        [*cargo, "--target-dir", str(target)],
        cwd=ROOT,
        env=os.environ | {"RUSTDOCFLAGS": flags.strip()},
    )
    sphinx = [sys.executable, "-m", "sphinx", "-W", "--keep-going", "docs", str(output)]
    failed = subprocess.run(sphinx, cwd=ROOT).returncode
    if rust.wait() or failed:
        sys.exit("The documentation has errors")

    shutil.rmtree(output / "rust", ignore_errors=True)
    shutil.copytree(target / "doc", output / "rust")
    (output / "rust/index.html").write_text(
        '<!DOCTYPE html><meta http-equiv="refresh" content="0; url=pbelib/index.html">\n'
    )


def broken_links(output: Path) -> list[str]:
    """Links between the pages of Sphinx and of the Rust library that have no target."""
    broken = []
    rust = output / "rust"
    for page in output.rglob("*.html"):
        in_rust = page.is_relative_to(rust)
        for link in re.findall(r'href="([^"]+)"', page.read_text(encoding="utf-8")):
            path, fragment = urldefrag(link)
            if path.startswith(SITE):
                target = output / unquote(path.removeprefix(SITE))
            elif not in_rust and re.match(r"(\.\./)*rust/", path):
                target = page.parent / unquote(path)
            else:
                continue
            if target.is_dir():
                target /= "index.html"
            if not target.is_file() or (
                fragment and f'id="{fragment}"' not in target.read_text(encoding="utf-8")
            ):
                broken.append(f"{page.relative_to(output)}: {link}")
    return broken


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "docs/_build")
    parser.add_argument("--static", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.static:
        build_wasm(output)
    build(output)
    if broken := broken_links(output):
        sys.exit("Links without target:\n" + "\n".join(broken))

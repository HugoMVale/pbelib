"""Build the site: the pages of Sphinx, and those of the Rust library in `rust/`.

Usage: `uv run --group docs docs/build.py [output]`

Warnings are errors, and so are links between the two parts that have no target.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urldefrag

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://hugomvale.github.io/pbelib/"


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
    output = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs/_build").resolve()
    build(output)
    if broken := broken_links(output):
        sys.exit("Links without target:\n" + "\n".join(broken))

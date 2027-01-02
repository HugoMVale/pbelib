"""Tests of the interactive gallery in a browser.

Build the site first with `docs/build.py`. They need the group `browser`, and the browser
installed by `playwright install --only-shell chromium`.
"""

import functools
import re
import threading
from collections.abc import Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, expect, sync_playwright

ROOT = Path(__file__).parents[2]
SITE = ROOT / "docs/_build"
# The pages that have an interactive figure
CASES = sorted(
    path.stem
    for path in (ROOT / "docs/gallery").glob("*.rst")
    if f'data-case="{path.stem}"' in path.read_text(encoding="utf-8")
)


class Handler(SimpleHTTPRequestHandler):
    """Server without messages."""

    def log_message(self, format: str, *args: object) -> None:
        """Ignore the message."""


@pytest.fixture(scope="module")
def address() -> Iterator[str]:
    """Address of the site."""
    handler = functools.partial(Handler, directory=str(SITE))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """Browser without window."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        yield browser
        browser.close()


@pytest.fixture
def page(browser: Browser) -> Iterator[Page]:
    """Page where problems of the gallery are errors."""
    problems = []
    page = browser.new_page()
    page.on("pageerror", lambda error: problems.append(str(error)))

    def message(text: str) -> None:
        if "interactive figure" in text:
            problems.append(text)

    page.on("console", lambda event: message(event.text))
    yield page
    page.close()
    assert not problems


def curve(page: Page) -> str:
    """Path of the distribution."""
    return page.locator(".pbe-figures path.pbe-current").get_attribute("d") or ""


def test_all_cases_are_tested():
    """All pages with an interactive figure are found."""
    assert len(CASES) == 6


@pytest.mark.parametrize("name", CASES)
def test_case(page: Page, address: str, name: str):
    """The time and all parameters change the figure, which has only finite numbers."""
    page.goto(f"{address}/gallery/{name}.html")
    expect(page.locator(".pbe-ready")).to_be_visible()

    start = curve(page)
    time = page.get_by_role("slider", name="Time", exact=True)
    time.press("End")
    final = curve(page)
    assert final != start
    expect(page.locator(".pbe-readout")).to_contain_text("number of particles")

    for control in page.locator(".pbe-controls input, .pbe-controls select").all():
        before = curve(page)
        if control.evaluate("element => element.tagName") == "SELECT":
            options = control.locator("option").count()
            selected = int(control.input_value())
            control.select_option(index=(selected + 1) % options)
        else:
            control.press("ArrowRight")
        page.wait_for_function(
            "before => document.querySelector('.pbe-figures path.pbe-current')"
            ".getAttribute('d') !== before",
            arg=before,
        )
    figure = page.locator(".pbe-ready").inner_html()
    assert not re.search("NaN|Infinity|undefined", figure)


def test_play(page: Page, address: str):
    """The animation advances, and can be stopped."""
    page.goto(f"{address}/gallery/aggregation.html")
    page.get_by_role("button", name="Play").click()
    page.wait_for_function("document.querySelector('.pbe-time input').value > 5")
    page.get_by_role("button", name="Pause").click()
    stopped = curve(page)
    page.wait_for_timeout(200)
    assert curve(page) == stopped


def test_values_below_the_pointer(page: Page, address: str):
    """The value of the distribution is shown next to the legend."""
    page.goto(f"{address}/gallery/aggregation.html")
    page.locator(".pbe-figures svg").nth(1).hover(position={"x": 200, "y": 100})
    expect(page.locator(".pbe-tip")).to_contain_text("Volume")
    page.mouse.move(0, 0)
    expect(page.locator(".pbe-tip")).to_be_empty()


def test_narrow_screen(page: Page, address: str):
    """The page is not wider than the screen of a phone."""
    page.set_viewport_size({"width": 390, "height": 800})
    for name in CASES:
        page.goto(f"{address}/gallery/{name}.html")
        expect(page.locator(".pbe-ready")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_without_module(browser: Browser, address: str):
    """Without the module, the page has only the static figure."""
    page = browser.new_page()
    page.route("**/wasm/*", lambda route: route.abort())
    with page.expect_console_message(lambda event: "not available" in event.text):
        page.goto(f"{address}/gallery/growth.html")
    expect(page.locator(".pbe-demo")).to_be_empty()
    expect(page.locator("figure img, img.plot-directive").first).to_be_visible()
    page.close()

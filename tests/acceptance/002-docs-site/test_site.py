"""AC1-AC7: the built pages. Tests marked `site` read site/dist."""

import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import pytest

DIST = Path(__file__).parents[3] / "site" / "dist"
STATUSES = {"Planned", "In progress", "Done"}
NARRATIVE = ["overview", "data", "retrieval", "ranking", "app", "deployment"]
DOCS = [f"/docs/{name}/" for name in [*NARRATIVE, "glossary", "references"]]
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input"} | {
    "link",
    "meta",
    "source",
    "track",
    "wbr",
}


class Page(HTMLParser):
    """The parts of an HTML page that the tests look at."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.html = html
        self.ids: set[str] = set()
        self.targets: set[str] = set()
        self.links: list[tuple[str, str]] = []
        self.status = ""
        self.notice = ""
        self.notice_links: set[str] = set()
        self._open: list[dict[str, str | None]] = []
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        self.ids.add(values.get("id") or "")
        self.targets |= {values[k] or "" for k in ("href", "src") if k in values}
        self.status = values.get("data-page-status") or self.status
        if tag == "a":
            self.links.append((values.get("href") or "", ""))
            if self._in_notice():
                self.notice_links.add(values.get("href") or "")
        if tag not in VOID:
            self._open.append({**values, "tag": tag})

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self._open.pop()

    def handle_endtag(self, tag: str) -> None:
        while self._open and self._open.pop()["tag"] != tag:
            pass

    def handle_data(self, data: str) -> None:
        if any(element["tag"] == "a" for element in self._open):
            href, text = self.links[-1]
            self.links[-1] = (href, f"{text} {data}".strip())
        if self._in_notice():
            self.notice += data

    def _in_notice(self) -> bool:
        return any("data-site-notice" in element for element in self._open)


def read_pages(dist: Path) -> dict[str, Page]:
    """Map each route, such as /docs/data/, to its page."""
    return {
        "/" + path.relative_to(dist).as_posix().removesuffix("index.html"): Page(
            path.read_text(encoding="utf-8")
        )
        for path in dist.rglob("*.html")
    }


def broken_links(dist: Path, pages: dict[str, Page]) -> list[str]:
    broken = []
    for route, page in pages.items():
        for target in sorted(page.targets):
            if urlsplit(target).scheme or target.startswith("//"):
                continue
            url = urlsplit(urljoin(route, target))
            path = unquote(url.path)
            exists = path in pages or (dist / path.lstrip("/")).is_file()
            fragment = unquote(url.fragment)
            if not exists or (
                fragment and path in pages and fragment not in pages[path].ids
            ):
                broken.append(f"{route} -> {target}")
    return broken


@pytest.fixture(scope="module")
def pages() -> dict[str, Page]:
    if not (DIST / "index.html").exists():
        pytest.fail("No built site. Run `npm run build --prefix site` first.")
    return read_pages(DIST)


@pytest.mark.site
@pytest.mark.parametrize("route", ["/", "/404.html", *DOCS])
def test_ac1_route_exists(pages: dict[str, Page], route: str) -> None:
    assert route in pages


@pytest.mark.site
def test_ac2_no_broken_links(pages: dict[str, Page]) -> None:
    assert broken_links(DIST, pages) == []


def test_ac3_link_check_reports_missing_page_and_fragment(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "index.html").write_text('<h1 id="top">Docs</h1>')
    (tmp_path / "index.html").write_text(
        '<a href="/docs/">ok</a> <a href="docs/#top">ok</a> <a href="/gone/">bad</a>'
        '<a href="/docs/#gone">bad</a> <a href="https://example.com/x">outside</a>'
    )
    assert broken_links(tmp_path, read_pages(tmp_path)) == [
        "/ -> /docs/#gone",
        "/ -> /gone/",
    ]


@pytest.mark.site
@pytest.mark.parametrize("route", DOCS)
def test_ac4_status_is_the_same_everywhere(pages: dict[str, Page], route: str) -> None:
    status = pages[route].status
    assert status in STATUSES
    for place in ["/", *DOCS]:  # The home page list, then the sidebar of each page.
        shown = {
            known
            for href, text in pages[place].links
            for known in STATUSES
            if href == route and text.endswith(known)
        }
        assert shown == {status}, place


@pytest.mark.site
def test_ac5_every_page_has_the_notice(pages: dict[str, Page]) -> None:
    for route, page in pages.items():
        notice = " ".join(page.notice.split())
        for text in [
            "Item Recommendation on Monotonic Behavior Chains",
            "Fine-Grained Spoiler Detection from Large-Scale Review Corpora",
            "non-commercial",
            "Not affiliated with Goodreads",
        ]:
            assert text in notice, (route, text)
        # Not page.targets: the GitHub icon in the header has the same address.
        repository = "https://github.com/ctoruno/gr-book-recommender"
        assert repository in page.notice_links, route


@pytest.mark.site
def test_ac6_decision_log_is_not_published(pages: dict[str, Page]) -> None:
    assert not [route for route in pages if "decision" in route]
    for route, page in pages.items():
        found = re.search(r"\bD-\d{3}\b|TODO|kickoff interview", page.html)
        assert not found, (route, found)


@pytest.mark.site
def test_ac7_nothing_outdated_is_published(pages: dict[str, Page]) -> None:
    outdated = r"w&b|w&amp;b|wandb|weights (&|&amp;) biases|yourdomain|\bbookrec\b"
    for route, page in pages.items():
        found = re.search(outdated, page.html, re.IGNORECASE)
        assert not found, (route, found)

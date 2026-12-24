"""AC10 and AC14: the committed report, and the page that shows it."""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[3]
REPORT = ROOT / "site" / "src" / "data" / "data-probe.json"
PAGE = ROOT / "site" / "dist" / "docs" / "data" / "index.html"

SECTIONS = {
    "files",
    "schemas",
    "dates",
    "uncertainty",
    "bulk_imports",
    "reads_per_year",
    "reads_per_month",
    "windows",
    "missing",
    "languages",
    "language_options",
    "series",
    "disk",
}
# What each text value may look like, by its key.
TEXT = {
    "file": r"goodreads_[a-z_]+\.json",
    "sha256": r"[0-9a-f]{64}",
    "field": r"[a-z0-9_]+",
    "type": r"text|number|boolean|list|object",
    "rule": r"added|updated|read_only|read_else_added|later",
    "period": r"before 2007|20\d\d(-\d\d)?|after 2017",
    "last_update": r"\d{4}-\d\d-\d\d",
    "code": r"[A-Za-z]{2,3}(-[A-Za-z]{2,4})?|--|other",
    "option": r"english_edition|english_or_uncoded|all",
}


def texts(value: Any, key: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for name, item in value.items():
            yield from texts(item, name)
    elif isinstance(value, list):
        for item in value:
            yield from texts(item, key)
    elif isinstance(value, str):
        yield key, value


def test_ac10_report_holds_only_schemas_and_aggregates() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert set(report) == SECTIONS
    assert all(report.values())
    for key, value in texts(report):
        assert key in TEXT and re.fullmatch(TEXT[key], value), (key, value)


@pytest.mark.site
def test_ac14_page_shows_the_report() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    assert 'data-page-status="In progress"' in html
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    for row in report["reads_per_year"]:
        for rule in ("added", "updated", "read_only", "read_else_added", "later"):
            assert f"{row[rule]:,}" in html, (row["period"], rule)
    for row in report["language_options"]:
        assert f"{row['works']:,}" in html

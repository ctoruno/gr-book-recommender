"""AC10 and AC14: the committed report, and the page that shows it."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]
REPORT = ROOT / "site" / "src" / "data" / "ingest.json"
PAGE = ROOT / "site" / "dist" / "docs" / "data" / "index.html"
TABLES = ["books", "authors", "works", "series", "genres", "interactions"]


def test_ac10_report_holds_only_names_and_numbers() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert set(report) == {"tables"}
    assert [row["table"] for row in report["tables"]] == TABLES
    for row in report["tables"]:
        assert set(row) == {"table", "file", "rows", "raw_bytes", "parquet_bytes"}
        assert re.fullmatch(r"goodreads_[a-z_]+\.json", row["file"])
        for key in ("rows", "raw_bytes", "parquet_bytes"):
            assert isinstance(row[key], int) and row[key] > 0


@pytest.mark.site
def test_ac14_page_shows_the_report() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    assert 'data-page-status="In progress"' in html
    table = html[html.index("Each table after the conversion") :]
    table = table[: table.index("</table>")]
    for row in json.loads(REPORT.read_text(encoding="utf-8"))["tables"]:
        assert f"{row['rows']:,}" in table
        assert row["table"] in table
        assert f"{row['raw_bytes'] / 1e6:,.0f} MB" in table
        assert f"{row['parquet_bytes'] / 1e6:,.0f} MB" in table

"""The time windows, and how to load what was known before each and what happened in it.

Only this module and `pipelines/split.py` may read `data/interim/clean/reads/`.
"""

import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb

from grbookrec.config import Settings
from grbookrec.data.raw import sha256

ROOT = Path(__file__).parents[3]
LOG = ROOT / "docs" / "window-c-log.jsonl"

CORE_READS = 5
CATALOG_RATINGS = 50


@dataclass(frozen=True)
class Window:
    """A period to predict. Its first day is the cutoff, and its last day is in it."""

    start: date
    end: date


# Window A has no entry, because nothing comes before it: its reads are the history
# of B. The last two months of A are `validation`.
WINDOWS = {
    "validation": Window(date(2015, 11, 1), date(2015, 12, 31)),
    "B": Window(date(2016, 1, 1), date(2016, 12, 31)),
    "C": Window(date(2017, 1, 1), date(2017, 10, 31)),
}

_reporting = ContextVar("reporting", default=False)


def history(
    db: duckdb.DuckDBPyConnection,
    window: str,
    *,
    core_only: bool = False,
    interim: Path | None = None,
) -> duckdb.DuckDBPyRelation:
    """Every read before the window. `core_only` keeps the 5-core, for training."""
    interim = interim or Settings().data_dir / "interim"
    core = ""
    if core_only:
        folder = (interim / "split" / window).as_posix()
        core = f"""
            and user_id in (from '{folder}/users.parquet' select user_id where in_core)
            and work_id in (from '{folder}/works.parquet' select work_id where in_core)
        """
    return _reads(db, interim, f"event_date < '{WINDOWS[window].start}' {core}")


def targets(
    db: duckdb.DuckDBPyConnection, window: str, *, interim: Path | None = None
) -> duckdb.DuckDBPyRelation:
    """The reads in the window to predict: all but bulk imports."""
    if window == "C" and not _reporting.get():
        raise PermissionError(
            "Window C is for reporting only. Load it inside `reporting_run(purpose)`."
        )
    period = WINDOWS[window]
    return _reads(
        db,
        interim or Settings().data_dir / "interim",
        f"event_date between '{period.start}' and '{period.end}' and not bulk_import",
    )


@contextmanager
def reporting_run(purpose: str, *, log: Path = LOG) -> Iterator[None]:
    """Unlock window C inside a `with` block, and log it."""
    if not purpose.strip():
        raise ValueError("A reporting run needs a purpose")
    line = {
        "date": date.today().isoformat(),
        "purpose": purpose,
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
    }
    with log.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(line, ensure_ascii=False) + "\n")
    token = _reporting.set(True)
    try:
        yield
    finally:
        _reporting.reset(token)


def _reads(
    db: duckdb.DuckDBPyConnection, interim: Path, condition: str
) -> duckdb.DuckDBPyRelation:
    """Some of the clean reads, if the split tables were made from them."""
    clean, manifest = interim / "clean", interim / "split" / "manifest.json"
    made_from = None
    if manifest.exists():
        content = json.loads(manifest.read_text(encoding="utf-8"))
        made_from = content["clean_manifest_sha256"]
    if made_from != sha256(clean / "manifest.json"):
        raise ValueError(
            "The split tables are missing or were made from other clean tables. "
            "Run pipelines/split.py."
        )
    return db.sql(f"""
        select user_id, work_id, rating, event_date
        from read_parquet('{clean.as_posix()}/reads/*/*.parquet')
        where {condition}
    """)


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()

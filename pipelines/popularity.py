"""The popularity baseline: suggest what everyone has been reading lately.

Run with `uv run python pipelines/popularity.py`, after pipelines/evaluation.py.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

import duckdb
from evaluation import WINDOWS, score_model

from grbookrec.config import Settings
from grbookrec.data.windows import WINDOWS as PERIODS
from grbookrec.eval.metrics import DEPTH

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "site" / "src" / "data" / "results" / "popularity.json"

# Chosen on `validation`, where it did better than 6 months, 12 months and all time.
MONTHS = 3


def recommend(
    db: duckdb.DuckDBPyConnection, window: str, profile: str, interim: Path
) -> None:
    """Create `lists`: for each reader, the most read books that they haven't read."""
    db.execute(f"""
        create or replace table popular as
        select work_id,
            row_number() over (order by coalesce(recent, 0) desc, work_id)::int as place
        from catalog left join (
            select work_id, count(*) as recent from known
            where event_date >= date '{PERIODS[window].start}' - interval {MONTHS} month
            group by work_id
        ) using (work_id)
    """)
    # `skipped` counts the reader's own books down to each of them. As long as fewer
    # than 200 others come before it, the reader's list has to go one place deeper.
    db.execute(f"""
        create or replace table lists as
        with own as (
            select reader, place,
                row_number() over (partition by reader order by place) as skipped
            from profile_{profile} join popular using (work_id)
        ),
        depths as (
            select reader, {DEPTH} + count(place) filter (place - skipped < {DEPTH})
                as depth
            from readers left join own using (reader)
            where has_demo or '{profile}' = 'full'
            group by reader
        )
        select reader, work_id,
            row_number() over (partition by reader order by place)::int as rank
        from depths join popular on place <= depth
        anti join profile_{profile} using (reader, work_id)
    """)


def main(
    names: Sequence[str] = WINDOWS, interim: Path | None = None, report: Path = REPORT
) -> int:
    interim = interim or Settings().data_dir / "interim"
    settings = {"months": MONTHS}
    return score_model("popularity", settings, recommend, names, interim, report)


if __name__ == "__main__":
    sys.exit(main())

"""Choose who and what is scored, in data/interim/evaluation/, and score any model.

Never looks at window C. Run with `uv run python pipelines/evaluation.py`.
"""

import json
import shutil
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from clean import write_table
from ingest import git, rename, replace, write_json
from probe import MEMORY_LIMIT, query

from grbookrec.config import Settings
from grbookrec.data.raw import sha256
from grbookrec.data.windows import history, targets
from grbookrec.eval import bootstrap
from grbookrec.eval.metrics import (
    COVERAGE_AT,
    DEPTH,
    GROUPS,
    check_lists,
    coverage,
    score_readers,
)
from grbookrec.eval.results import Evaluation, Results

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "site" / "src" / "data" / "evaluation.json"

WINDOWS = ("validation", "B")
PROFILES = ("full", "demo")
# The metrics to show when one model is compared with another.
COMPARED = ("recall_at_10", "recall_at_200", "ndcg_at_10", "mrr")
MIN_READS = 3
SHORT_HISTORY = 7
DEMO_BOOKS = (5, 7)
DEMO_RATING = 4
SEED = 42

GROUP = f"case {
    ' '.join(f'when ratings >= {least} then {least}' for least in sorted(GROUPS)[::-1])
} end"

# Makes the `lists` table for one window and profile. Its arguments are the connection
# that `open_window` prepared, the window, the profile and the data/interim folder.
Recommend = Callable[[duckdb.DuckDBPyConnection, str, str, Path], None]


def connect(folder: Path) -> duckdb.DuckDBPyConnection:
    """A connection that spills to `folder` when it runs out of memory."""
    db = duckdb.connect()
    db.execute(f"set memory_limit = '{MEMORY_LIMIT}'")
    db.execute(f"set temp_directory = '{(folder / 'spill').as_posix()}'")
    db.execute("set preserve_insertion_order = false")
    return db


def refuse_window_c(names: Sequence[str]) -> None:
    if "C" in names:
        raise ValueError("Window C is for reporting only. Feature 017 opens it.")


def catalog(window: str, interim: Path) -> str:
    works = (interim / "split" / window / "works.parquet").as_posix()
    return f"(select work_id, ratings from '{works}' where in_catalog)"


def choose_readers(db: duckdb.DuckDBPyConnection, window: str, interim: Path) -> None:
    """Create `everyone`, `asked`, `demo` and `readers`."""
    targets(db, window, interim=interim).create_view("found", replace=True)
    history(db, window, interim=interim).create_view("known", replace=True)
    users = (interim / "split" / window / "users.parquet").as_posix()
    db.execute(f"""
        create or replace table catalog as from {catalog(window, interim)};
        create or replace table everyone as
        select row_number() over (order by user_id)::int as number, user_id,
            coalesce(reads, 0) as reads, targets, reachable,
            coalesce(reads, 0) >= {MIN_READS} as enough,
            enough and reachable > 0 as scored
        from (
            select user_id, count(*) as targets, count(ratings) as reachable
            from found left join catalog using (work_id) group by user_id
        ) left join '{users}' using (user_id);
        create or replace table numbers as
        select user_id, reads, row_number() over (order by user_id)::int as reader
        from everyone where scored;
        create or replace table asked as
        select reader, work_id, {GROUP} as popularity_group,
            case rating when 5 then 3 when 4 then 2 else 1 end as grade
        from found join numbers using (user_id) join catalog using (work_id);
    """)
    # The draw depends only on the seed, the user and the book, not on other rows.
    fewest, most = DEMO_BOOKS
    db.execute(f"""
        create or replace table demo as
        select reader, work_id, rating from (
            select reader, work_id, rating,
                count(*) over (partition by reader) as liked,
                row_number() over (partition by reader order by draw, work_id) as place,
                {fewest} + md5_number_lower('{SEED}:' || user_id) % {most - fewest + 1}
                    as size
            from (
                select reader, user_id, work_id, rating,
                    md5_number_lower('{SEED}:' || user_id || ':' || work_id) as draw
                from known join numbers using (user_id)
                semi join catalog using (work_id)
                where rating >= {DEMO_RATING}
            )
        ) where liked >= {fewest} and place <= size;
        create or replace table readers as
        select reader, user_id, reads,
            reader in (select reader from demo) as has_demo
        from numbers;
    """)


def describe(db: duckdb.DuckDBPyConnection, window: str) -> dict[str, Any]:
    [counts] = query(
        db,
        f"""
        select count(*) as readers,
            count(*) filter (not enough) as too_few_reads,
            count(*) filter (enough and not scored) as nothing_to_predict,
            count(*) filter (scored) as scored,
            count(*) filter (scored and reads <= {SHORT_HISTORY}) as short_history,
            (select count(*) from readers where has_demo) as demo,
            (select count(*) from asked) as books_to_predict,
            round(sum(reachable) filter (scored) / sum(targets) filter (scored), 6)
                as share_in_catalog
        from everyone
        """,
    )
    groups = query(
        db,
        f"""
        select popularity_group, count(*) as works, sum(asked)::bigint as asked
        from (
            select work_id, {GROUP} as popularity_group,
                (select count(*) from asked where asked.work_id = catalog.work_id)
                    as asked
            from catalog
        ) group by 1 order by 1
        """,
    )
    return {
        "window": window,
        **counts,
        "popularity_groups": [
            {
                "group": GROUPS[row["popularity_group"]],
                "works": row["works"],
                "books_to_predict": row["asked"],
            }
            for row in groups
        ],
    }


def build(names: Sequence[str], interim: Path, folder: Path) -> Evaluation:
    """Write every table and the manifest to `folder`. Return the report."""
    folder.mkdir(parents=True)
    tables, described = [], []
    with connect(folder) as db:
        for window in names:
            print(f"Window {window}", flush=True)
            choose_readers(db, window, interim)
            (folder / window).mkdir()
            for name, select in {
                "readers": "from readers order by reader",
                "targets": "from asked order by reader, work_id",
                "demo": "from demo order by reader, work_id",
            }.items():
                written = write_table(db, folder / window, name, select)
                tables.append({"window": window, **written})
            described.append(describe(db, window))
    shutil.rmtree(folder / "spill", ignore_errors=True)
    manifest = {
        "split_manifest_sha256": sha256(interim / "split" / "manifest.json"),
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "duckdb_version": duckdb.__version__,
        "seed": SEED,
        "settings": {
            "min_reads": MIN_READS,
            "short_history": SHORT_HISTORY,
            "demo_books": DEMO_BOOKS,
            "demo_rating": DEMO_RATING,
            "popularity_groups": GROUPS,
            "memory_limit": MEMORY_LIMIT,
        },
        "tables": tables,
    }
    write_json(folder / "manifest.json", manifest)
    return Evaluation.model_validate({"seed": SEED, "windows": described})


def open_window(db: duckdb.DuckDBPyConnection, window: str, interim: Path) -> None:
    """Create `catalog`, `readers`, `targets`, `profile_full` and
    `profile_demo`."""
    folder = interim / "evaluation"
    made_from = None
    if (folder / "manifest.json").exists():
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        made_from = manifest["split_manifest_sha256"]
    split = interim / "split" / "manifest.json"
    if not split.exists() or made_from != sha256(split):
        raise ValueError(
            "The evaluation tables are missing or were made from other split tables. "
            "Run pipelines/evaluation.py."
        )
    history(db, window, interim=interim).create_view("known", replace=True)
    db.execute(f"create or replace table catalog as from {catalog(window, interim)}")
    for name, table in {
        "readers": "readers",
        "targets": "targets",
        "demo": "profile_demo",
    }.items():
        path = (folder / window / f"{name}.parquet").as_posix()
        db.execute(f"create or replace table {table} as from '{path}'")
    db.execute("""
        create or replace table profile_full as
        select reader, work_id, rating from known join readers using (user_id)
    """)


def reader_scores(
    db: duckdb.DuckDBPyConnection, path: Path, profile: str
) -> dict[tuple[str, str], np.ndarray]:
    """The score of every reader, for each slice or popularity group, and metric.

    It is empty (NaN) for the readers who aren't in the slice.
    """
    table = db.sql(f"""
        select scores.* exclude (reader), reads <= {SHORT_HISTORY} as short
        from '{path.as_posix()}' as scores join readers using (reader)
        order by reader
    """).fetchnumpy()
    short = np.asarray(table.pop("short"), dtype=bool)
    columns = {
        name: np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)
        for name, values in table.items()
    }
    metrics = {k: v for k, v in columns.items() if not k.startswith("group_")}
    wanted = {
        ("all" if profile == "full" else profile, k): v for k, v in metrics.items()
    }
    if profile == "full":
        wanted |= {
            ("short_history", name): np.where(short, values, np.nan)
            for name, values in metrics.items()
        }
        wanted |= {
            (label, "recall_at_200"): columns[f"group_{least}"]
            for least, label in GROUPS.items()
            if not np.isnan(columns[f"group_{least}"]).all()
        }
    return wanted


def averages(
    wanted: dict[tuple[str, str], np.ndarray],
) -> dict[str, dict[str, dict[str, float]]]:
    """The mean of each metric in each slice or popularity group, with its interval."""
    ends = bootstrap.intervals(np.column_stack(list(wanted.values())))
    found: dict[str, dict[str, dict[str, float]]] = {}
    for (name, metric), value, low, high in zip(wanted, *ends, strict=True):
        interval = {"value": value, "low": low, "high": high}
        found.setdefault(name, {})[metric] = {
            end: round(float(number), 6) for end, number in interval.items()
        }
    return found


def compare_window(
    db: duckdb.DuckDBPyConnection, window: str, folder: Path, other: Path
) -> dict[str, Any]:
    """The scores in `folder` minus the ones in `other`, reader by reader."""
    slices, groups = [], []
    for profile in PROFILES:
        name = f"{window}-{profile}.parquet"
        if not (other / name).exists():
            raise ValueError(f"There are no scores to compare with in {other}")
        [(unmatched,)] = db.sql(f"""
            select count(*) from '{(folder / name).as_posix()}' as ours
            full join '{(other / name).as_posix()}' as theirs using (reader)
            where ours.reader is null or theirs.reader is null
        """).fetchall()
        if unmatched:
            raise ValueError(f"{other.name} was not scored on the same readers")
        ours = reader_scores(db, folder / name, profile)
        theirs = reader_scores(db, other / name, profile)
        # The same seed and readers give the resamples of `paired_difference`.
        found = averages(
            {
                key: values - theirs[key]
                for key, values in ours.items()
                if key[1] in COMPARED
            }
        )
        for label, values in found.items():
            if label in GROUPS.values():
                groups.append({"group": label, **values})
            else:
                slices.append({"slice": label, **values})
    return {"window": window, "slices": slices, "popularity_groups": groups}


def score_window(
    db: duckdb.DuckDBPyConnection,
    window: str,
    recommend: Recommend,
    interim: Path,
    folder: Path,
) -> dict[str, Any]:
    """Score both profiles, one after the other, because the lists are big."""
    slices, groups = [], []
    for profile in PROFILES:
        recommend(db, window, profile, interim)
        readers = "readers" if profile == "full" else "(from readers where has_demo)"
        check_lists(
            db,
            lists="lists",
            readers=readers,
            catalog="catalog",
            profile=f"profile_{profile}",
        )
        scores = score_readers(db, lists="lists", readers=readers, targets="targets")
        path = folder / f"{window}-{profile}.parquet"
        scores.write_parquet(path.as_posix(), compression="zstd")
        wanted = reader_scores(db, path, profile)
        for name, values in averages(wanted).items():
            counted = int((~np.isnan(wanted[name, "recall_at_200"])).sum())
            if name in GROUPS.values():
                groups.append({"group": name, "readers": counted, **values})
                continue
            lists = "lists"
            if name == "short_history":
                lists = f"""(from lists semi join (
                    from readers where reads <= {SHORT_HISTORY}
                ) using (reader))"""
            covered = {
                f"coverage_at_{k}": round(
                    coverage(db, k, lists=lists, catalog="catalog"), 6
                )
                for k in COVERAGE_AT
            }
            slices.append(
                {"slice": name, "readers": counted, "metrics": values, **covered}
            )
        scored = len(next(iter(wanted.values())))
        print(f"{window}, {profile}: {scored:,} readers", flush=True)
    return {"window": window, "slices": slices, "popularity_groups": groups}


@contextmanager
def swapped(folder: Path, new: Path) -> Iterator[None]:
    """Put `new` in the place of `folder`. If the block fails, put `folder` back."""
    old = folder.with_name(f"{folder.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if folder.exists():
        rename(folder, old)
    try:
        rename(new, folder)
        yield
    except BaseException:
        if folder.exists():
            rename(folder, new)
        if old.exists():
            rename(old, folder)
        raise
    shutil.rmtree(old, ignore_errors=True)


def score_model(
    model: str,
    settings: dict[str, Any],
    recommend: Recommend,
    names: Sequence[str],
    interim: Path,
    report: Path,
    compare_with: str | Sequence[str] | None = None,
    around: Callable[[Results], AbstractContextManager[None]] | None = None,
) -> int:
    """Score a model on every window, and write its results. Return the exit code.

    `compare_with` names a model that was scored before, to subtract from this one, or
    several of them.
    `around` runs around the moment when the results replace the earlier ones, so that
    a model can change other files too. If any of it fails, the results don't change.
    """
    folder = interim / "results" / model
    new = folder.with_name(f"{model}.new")
    others = [compare_with] if isinstance(compare_with, str) else compare_with or []
    shutil.rmtree(new, ignore_errors=True)
    try:
        refuse_window_c(names)
        new.mkdir(parents=True)
        scored: list[dict[str, Any]] = []
        compared: dict[str, list[dict[str, Any]]] = {other: [] for other in others}
        with connect(new) as db:
            for window in names:
                open_window(db, window, interim)
                scored.append(score_window(db, window, recommend, interim, new))
                for other, found in compared.items():
                    earlier = folder.with_name(other)
                    found.append(compare_window(db, window, new, earlier))
        shutil.rmtree(new / "spill", ignore_errors=True)
        comparisons = [
            {"model": other, "windows": found} for other, found in compared.items()
        ]
        one = isinstance(compare_with, str)
        results = Results.model_validate(
            {
                "model": model,
                "git_commit": git("rev-parse", "HEAD"),
                "uncommitted_changes": bool(git("status", "--porcelain")),
                "seed": bootstrap.SEED,
                "settings": {
                    **settings,
                    "list_length": DEPTH,
                    "resamples": bootstrap.RESAMPLES,
                },
                "windows": scored,
                "compared_with": comparisons[0] if one else None,
                "comparisons": comparisons if comparisons and not one else None,
            }
        )
        with around(results) if around else nullcontext(), swapped(folder, new):
            results.save(report)
    except (ValueError, OSError, duckdb.Error) as error:
        shutil.rmtree(new, ignore_errors=True)
        print(f"FAILED: {error}\nThe earlier results, if any, were not changed.")
        return 1
    print(f"Wrote {folder} and {report}")
    return 0


def main(
    names: Sequence[str] = WINDOWS, interim: Path | None = None, report: Path = REPORT
) -> int:
    """Build the tables beside the old ones, then swap them in. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    folder = interim / "evaluation"
    new = folder.with_name("evaluation.new")
    shutil.rmtree(new, ignore_errors=True)
    try:
        refuse_window_c(names)
        content = build(names, interim, new)
        replace(folder, new)
    except (ValueError, OSError, duckdb.Error) as error:
        shutil.rmtree(new, ignore_errors=True)
        print(f"FAILED: {error}\nThe earlier tables, if any, were not changed.")
        return 1
    content.save(report)
    print(f"Wrote {folder} and {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

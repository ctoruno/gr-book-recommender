"""AC9-AC14: no future data, the same rows as 013, reruns, and failures."""

import json
import shutil
from typing import Any

import duckdb
import numpy as np
import pytest
import ranker_features as pipeline

from grbookrec.data import windows
from grbookrec.features import ranking

VERSIONS = ["with-tags", "without-tags"]
PARTS = ["training", "tuning"]


def test_ac9_later_reads_change_nothing(
    made: Any, copied: Any, facts: Any, load_facts: Any, same_tables: Any
) -> None:
    """In 2016, ratings change, every fifth read is gone, and as many others appear."""
    rows = made.rows(
        "select user_id, work_id, rating, event_date::varchar from {reads} order by all"
    )
    earlier = [row for row in rows if row[3] < "2016"]
    later = [row for row in rows if row[3] >= "2016"]
    changed = [(user, work, 5 - rating, day) for user, work, rating, day in later]
    added = [(f"new-{n}", 101, 1, "2016-01-01") for n in range(len(later[::5]))]
    kept = [row for number, row in enumerate(changed) if number % 5]
    copied.write_reads([*earlier, *kept, *added])
    # Count again what was known before the cutoff. The manifest also covers window C,
    # so the old one is put back.
    manifest = copied.interim / "split" / "manifest.json"
    before = manifest.read_bytes()
    assert copied.split() == 0
    assert manifest.read_bytes() != before
    manifest.write_bytes(before)
    found = load_facts(copied)
    for name, values in vars(facts).items():
        np.testing.assert_array_equal(getattr(found, name), values, err_msg=name)
    assert copied.run() == 0
    for version in VERSIONS:
        assert same_tables(made, copied, version)


def test_ac9_earlier_reads_do_change_the_facts(
    copied: Any, facts: Any, load_facts: Any
) -> None:
    """A check of the test above: one day earlier, the same reads count."""
    rows = copied.rows(
        "select user_id, work_id, rating, event_date::varchar from {reads} order by all"
    )
    added = [(f"new-{n}", 101, 1, "2015-12-31") for n in range(20)]
    copied.write_reads([*rows[20:], *added])
    place = np.searchsorted(facts.works, 101)
    found = load_facts(copied)
    assert found.recent_popularity[place] > facts.recent_popularity[place]


def test_ac10_window_c_is_never_loaded(copied: Any) -> None:
    logged = windows.LOG.exists()
    shutil.rmtree(copied.interim / "split" / "C")
    for path in (copied.interim / "clean" / "reads").glob("year=2017*"):
        shutil.rmtree(path)
    assert copied.run() == 0
    assert windows.LOG.exists() == logged


def test_ac10_late_counts_are_no_features(
    made: Any, copied: Any, load_facts: Any, facts: Any
) -> None:
    late = ("ratings_count", "series_works_count", "primary_work_count")
    assert not set(late) & set(ranking.FEATURES)
    path = (copied.interim / "ingest" / "series.parquet").as_posix()
    duckdb.execute(f"""
        create or replace table grown as select * replace (
            9 as series_works_count, 8 as primary_work_count
        ) from '{path}';
        copy grown to '{path}';
    """)
    found = load_facts(copied)
    for name, values in vars(facts).items():
        np.testing.assert_array_equal(getattr(found, name), values, err_msg=name)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("part", PARTS)
def test_ac11_the_rows_are_those_of_the_candidates(
    made: Any, version: str, part: str
) -> None:
    table = f"{version.replace('-', '_')}_{part}"
    columns = "reader, profile, work_id, rank, score, grade, already_read"
    ours = made.rows(f"select {columns} from {{features_{table}}}")
    theirs = made.rows(f"select {columns} from {{lists_{table}}}")
    assert len(ours) > 1000
    assert ours == theirs


def test_ac12_tags_and_genres_stay_out(
    made: Any, copied: Any, same_tables: Any
) -> None:
    missing = set(pipeline.names("with-tags")) - set(pipeline.names("without-tags"))
    assert missing == {"genre_share", "genre_rating", "genre_spread", "tag_match"}
    columns = made.rows("describe from {features_without_tags_tuning}")
    assert not missing & {row[0] for row in columns}
    path = (copied.interim / "clean" / "works.parquet").as_posix()
    duckdb.execute(f"""
        create or replace table other as select * replace (
            [{{'name': 'poetry', 'share': 1::double}}] as genres,
            [{{'name': 'tag-' || work_id % 2, 'share': 1::double}}] as tags
        ) from '{path}';
        copy other to '{path}';
    """)
    assert copied.run() == 0
    assert same_tables(made, copied, "without-tags")
    assert not same_tables(made, copied, "with-tags")


def test_ac13_a_rerun_gives_the_same_tables(
    made: Any, copied: Any, same_tables: Any
) -> None:
    assert copied.run() == 0
    for version in VERSIONS:
        assert same_tables(made, copied, version)
    assert made.report.read_text() == copied.report.read_text()


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("no candidates", "ranker_data.py"),
        ("old candidates", "ranker_data.py"),
        ("candidates of other models", "ranker_data.py"),
        ("no model", "--fetch points-full"),
        ("other embeddings", "--fetch points-full"),
        ("no split tables", "--fetch points-full"),
        ("old evaluation", "evaluation.py"),
        ("other series", "ingest.py"),
        ("no series", "ingest.py"),
    ],
)
def test_ac14_problems_are_named(
    copied: Any, capsys: pytest.CaptureFixture[str], problem: str, message: str
) -> None:
    def edit(path: Any, name: str, value: object) -> None:
        path.write_text(json.dumps(json.loads(path.read_text()) | {name: value}))

    interim = copied.interim
    lists = interim / "ranking" / "manifest.json"
    if problem == "no candidates":
        shutil.rmtree(lists.parent)
    elif problem == "old candidates":
        edit(lists, "evaluation_manifest_sha256", "another")
    elif problem == "candidates of other models":
        edit(lists, "models", {"with-tags": "another", "without-tags": "another"})
    elif problem == "no model":
        (copied.models / "B" / "without-tags" / "manifest.json").unlink()
    elif problem == "other embeddings":
        (interim / "embeddings" / "vectors.npy").write_bytes(b"others")
    elif problem == "no split tables":
        shutil.rmtree(interim / "split")
    elif problem == "old evaluation":
        evaluated = interim / "evaluation" / "manifest.json"
        edit(evaluated, "split_manifest_sha256", "another")
        # The candidates were made from the same old tables.
        edit(lists, "evaluation_manifest_sha256", pipeline.sha256(evaluated))
    elif problem == "other series":
        edit(interim / "ingest" / "manifest.json", "raw_files", [])
    else:
        (interim / "ingest" / "manifest.json").unlink()
    before = copied.kept()
    assert copied.run() == 1
    assert message in capsys.readouterr().out
    assert copied.kept() == before

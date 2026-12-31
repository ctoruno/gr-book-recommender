"""AC6-AC12: scoring both versions of the two-tower, next to the baselines."""

import json
from typing import Any

import duckdb
import pytest
import retrieval as pipeline

from grbookrec.data import windows
from grbookrec.eval.results import Results

VERSIONS = ("two-tower-without-tags", "two-tower")
BASELINES = ["popularity", "als", "content"]


@pytest.mark.parametrize("version", VERSIONS)
def test_ac6_every_slice_and_group(scored: Any, version: str) -> None:
    results = Results.load(scored.reports / f"{version}.json")
    assert results.model == version
    assert results.settings["tags_and_genres"] == (version == "two-tower")
    assert set(results.settings["models"]) == {"validation", "B"}
    assert [row.window for row in results.windows] == ["validation", "B"]
    for window in results.windows:
        baseline = Results.load(scored.root / "popularity.json").windows
        [same] = [row for row in baseline if row.window == window.window]
        assert [(row.slice, row.readers) for row in window.slices] == [
            (row.slice, row.readers) for row in same.slices
        ]
        assert {row.slice for row in window.slices} == {"all", "short_history", "demo"}
        assert window.popularity_groups
        assert [(row.group, row.readers) for row in window.popularity_groups] == [
            (row.group, row.readers) for row in same.popularity_groups
        ]


@pytest.mark.parametrize("version", VERSIONS)
def test_ac7_paired_differences(scored: Any, version: str) -> None:
    results = Results.load(scored.reports / f"{version}.json")
    assert results.compared_with is None and results.comparisons
    extra = ["two-tower-without-tags"] if version == "two-tower" else []
    assert [row.model for row in results.comparisons] == BASELINES + extra
    folder = scored.interim / "results"
    for other in results.comparisons:
        assert [row.window for row in other.windows] == ["validation", "B"]
        for window in other.windows:
            for profile, name in (("full", "all"), ("demo", "demo")):
                file = f"{window.window}-{profile}.parquet"
                [(recall, mrr, group)] = duckdb.execute(f"""
                    select avg(ours.recall_at_200 - theirs.recall_at_200),
                        avg(ours.mrr - theirs.mrr), avg(ours.group_50 - theirs.group_50)
                    from '{(folder / version / file).as_posix()}' as ours
                    join '{(folder / other.model / file).as_posix()}' as theirs
                    using (reader)
                """).fetchall()
                [found] = [row for row in window.slices if row.slice == name]
                assert found.recall_at_200.value == pytest.approx(recall, abs=1e-6)
                assert found.mrr.value == pytest.approx(mrr, abs=1e-6)
                if profile == "full":
                    first = window.popularity_groups[0]
                    assert first.group == "50–199"
                    assert first.recall_at_200.value == pytest.approx(group, abs=1e-6)


def test_ac7_the_models_differ(scored: Any) -> None:
    """Otherwise the comparisons above would prove nothing."""
    with_tags = scored.lists("two-tower", "full")
    assert with_tags != scored.lists("two-tower-without-tags", "full")


@pytest.mark.parametrize("version", VERSIONS)
def test_ac8_a_reader_without_catalog_books_scores_zero(
    scored: Any, version: str
) -> None:
    lists = scored.lists(version, "full")
    assert len(lists) == 800 and "nobody" not in lists
    folder = scored.interim
    rows = duckdb.execute(f"""
        select recall_at_200, mrr
        from '{(folder / "results" / version / "B-full.parquet").as_posix()}'
        join '{(folder / "evaluation" / "B" / "readers.parquet").as_posix()}'
        using (reader) where user_id = 'nobody'
    """).fetchall()
    assert rows == [(0, 0)]


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("profile", ["full", "demo"])
def test_ac9_the_future_changes_nothing(
    scored: Any, changed_future: Any, version: str, profile: str
) -> None:
    before = scored.lists(version, profile)
    assert before and changed_future.lists(version, profile) == before


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("no model", "--fetch full"),
        ("other split tables", "--fetch full"),
        ("other embeddings", "--fetch full"),
        ("damaged model", "damaged"),
        ("no baseline", "als"),
    ],
)
def test_ac10_problems_are_named(
    copied: Any, capsys: pytest.CaptureFixture[str], problem: str, message: str
) -> None:
    # The version that is scored last, so that nothing may start before the check.
    folder = copied.models / "B" / "with-tags"
    manifest = folder / "manifest.json"
    if problem == "no model":
        manifest.unlink()
    elif problem == "damaged model":
        (folder / "model.pt").write_bytes(b"damaged")
    elif problem == "no baseline":
        (copied.interim / "results" / "als" / "B-demo.parquet").unlink()
    else:
        content = json.loads(manifest.read_text())
        name = "split_manifest" if problem == "other split tables" else "embeddings"
        content[f"{name}_sha256"] = "another"
        manifest.write_text(json.dumps(content))
    before = copied.kept()
    assert copied.run() == 1
    assert message in capsys.readouterr().out
    assert copied.kept() == before


def test_ac11_window_c_is_refused(
    copied: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    logged, before = windows.LOG.exists(), copied.kept()
    assert copied.run("C") == 1
    assert "Window C" in capsys.readouterr().out
    assert copied.kept() == before
    assert windows.LOG.exists() == logged


def test_ac12_a_rerun_gives_the_same_numbers(scored: Any, copied: Any) -> None:
    assert copied.run() == 0
    for version in VERSIONS:
        first, second = (
            Results.load(space.reports / f"{version}.json")
            for space in (scored, copied)
        )
        assert first.windows == second.windows
        assert first.comparisons == second.comparisons
        assert first.settings == second.settings


def test_ac12_measuring_the_search(copied: Any) -> None:
    path = copied.root / "search.json"
    found = []
    for _ in range(2):
        assert pipeline.measure(copied.interim, path) == 0
        found.append(pipeline.SearchCheck.load(path))
    first, second = found
    assert first.books == 120
    assert 0 < first.readers <= first.lists
    assert first.same_books == 1
    assert first.median_milliseconds > 0
    assert first.model_dump(exclude={"median_milliseconds"}) == second.model_dump(
        exclude={"median_milliseconds"}
    )

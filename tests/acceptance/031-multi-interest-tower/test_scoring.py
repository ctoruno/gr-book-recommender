"""AC16-AC20: the comparison, the split by breadth of taste, and the choice."""

import json
from typing import Any

import duckdb
import evaluation
import numpy as np
import pytest
import retrieval as pipeline
import two_tower

from grbookrec.data import windows
from grbookrec.eval.results import Difference, Results

COMPARED = {
    "multi-interest-without-tags": [
        "two-tower-without-tags",
        "popularity",
        "als",
        "content",
    ],
    "multi-interest": [
        "two-tower",
        "popularity",
        "als",
        "content",
        "multi-interest-without-tags",
    ],
}


@pytest.mark.parametrize("version", COMPARED)
def test_ac16_every_slice_and_difference(scored: Any, version: str) -> None:
    results = Results.load(scored.reports / "results" / f"{version}.json")
    simple = Results.load(scored.reports / "results" / "two-tower.json")
    assert results.model == version
    assert results.settings["points"] == 2
    assert results.settings["tags_and_genres"] == (version == "multi-interest")
    assert [row.window for row in results.windows] == ["validation", "B"]
    for ours, theirs in zip(results.windows, simple.windows, strict=True):
        assert [(row.slice, row.readers) for row in ours.slices] == [
            (row.slice, row.readers) for row in theirs.slices
        ]
        assert [(row.group, row.readers) for row in ours.popularity_groups] == [
            (row.group, row.readers) for row in theirs.popularity_groups
        ]
    assert [row.model for row in results.comparisons or []] == COMPARED[version]
    folder = scored.interim / "results"
    for other in results.comparisons or []:
        for window in other.windows:
            for profile, name in (("full", "all"), ("demo", "demo")):
                file = f"{window.window}-{profile}.parquet"
                [(recall,)] = duckdb.execute(f"""
                    select avg(ours.recall_at_200 - theirs.recall_at_200)
                    from '{(folder / version / file).as_posix()}' as ours
                    join '{(folder / other.model / file).as_posix()}' as theirs
                    using (reader)
                """).fetchall()
                [found] = [row for row in window.slices if row.slice == name]
                assert found.recall_at_200.value == pytest.approx(recall, abs=1e-6)


def test_ac16_the_lists_come_from_several_points(scored: Any) -> None:
    """Otherwise the comparisons above would prove nothing."""
    lists = {}
    for version in ("two-tower", "multi-interest"):
        with duckdb.connect() as db:
            evaluation.open_window(db, "B", scored.interim)
            pipeline.recommend(db, "B", "full", scored.interim, version)
            lists[version] = db.sql("from lists order by all").fetchall()
    assert lists["two-tower"] != lists["multi-interest"]
    folder = pipeline.model_folder(scored.interim, "B", "multi-interest")
    with duckdb.connect() as db:
        _, model = two_tower.load_model(db, "B", scored.interim, folder)
    assert model.params.points == 2


def test_ac17_thirds_by_hand() -> None:
    text = np.array([[1, 0], [1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    history = np.array([[0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 1, 2], [2, 0, 0]])
    weights = np.array([[2, 1, 0], [1, 1, 0], [1, 2, 0], [1, 1, 1], [1, 0, 0]])
    found = pipeline.alike(text, history, weights.astype(np.float32))
    # The third pair of the fourth reader is alike, and the other two aren't.
    assert found[:4] == pytest.approx([1, 0, 0.6, 1 / 3], abs=1e-6)
    # One book has nothing to be compared with.
    assert np.isnan(found[4])
    values = np.array([0.5, np.nan, 0.1, 0.9, 0.3, 0.2, 0.7])
    groups = {name: rows.tolist() for name, rows in pipeline.thirds(values).items()}
    assert groups == {"broad": [2, 5], "middle": [4, 0], "narrow": [6, 3]}


def test_ac17_the_gain_of_each_third(scored: Any) -> None:
    found = pipeline.MultiInterest.load(scored.reports / "multi-interest.json")
    assert found.points == 2
    assert [row.window for row in found.tastes] == ["validation", "B"]
    results = Results.load(scored.reports / "results" / "multi-interest.json")
    for row, window in zip(found.tastes, results.windows, strict=True):
        assert [third.breadth for third in row.thirds] == ["broad", "middle", "narrow"]
        counts = [third.readers for third in row.thirds]
        [everyone] = [part for part in window.slices if part.slice == "all"]
        assert sum(counts) + row.left_out == everyone.readers
        assert max(counts) - min(counts) <= 1
        alike = [third.alike for third in row.thirds]
        assert alike == sorted(alike)
        if not row.left_out:
            [simple] = [
                part.windows
                for part in results.comparisons or []
                if part.model == "two-tower"
            ]
            [same] = [part for part in simple if part.window == row.window]
            total = sum(third.gain.value * third.readers for third in row.thirds)
            assert total / sum(counts) == pytest.approx(
                same.slices[0].recall_at_200.value, abs=1e-5
            )


def test_ac17_the_search_is_exact(scored: Any) -> None:
    found = pipeline.MultiInterest.load(scored.reports / "multi-interest.json").search
    assert found.window == "validation"
    assert found.same_books == 1
    assert found.median_milliseconds > 0


def test_ac17_only_earlier_reads_count(scored: Any) -> None:
    """The histories are the profiles of 012, and they end at the cutoff."""
    with duckdb.connect() as db:
        evaluation.open_window(db, "B", scored.interim)
        [(latest,)] = db.sql("select max(event_date) from known").fetchall()
        [(others,)] = db.sql("""
            select count(*) from profile_full anti join (
                from known join readers using (user_id)
            ) using (reader, work_id)
        """).fetchall()
    assert latest < windows.WINDOWS["B"].start
    assert others == 0


@pytest.mark.parametrize(
    ("everyone", "visitors", "expected"),
    [
        ((0.009, 0.007, 0.011), (0.001, -0.001, 0.003), True),
        # Exactly the least that is asked for.
        ((0.005, 0.001, 0.009), (0.0, -0.002, 0.002), True),
        ((0.0049, 0.004, 0.006), (0.01, 0.008, 0.012), False),
        ((0.009, 0.0, 0.018), (0.01, 0.008, 0.012), False),
        # Worse for visitors, but the interval still reaches zero.
        ((0.009, 0.007, 0.011), (-0.002, -0.004, 0.0), True),
        ((0.009, 0.007, 0.011), (-0.002, -0.004, -0.0001), False),
        ((-0.01, -0.012, -0.008), (0.0, -0.002, 0.002), False),
    ],
)
def test_ac18_the_rule(
    everyone: tuple[float, ...], visitors: tuple[float, ...], expected: bool
) -> None:
    names = ("value", "low", "high")
    differences = [
        Difference.model_validate(dict(zip(names, row, strict=True)))
        for row in (everyone, visitors)
    ]
    assert pipeline.replaces(*differences) == expected


def test_ac18_the_rule_uses_validation(scored: Any) -> None:
    found = pipeline.MultiInterest.load(scored.reports / "multi-interest.json")
    results = Results.load(scored.reports / "results" / "multi-interest.json")
    [simple] = [row for row in results.comparisons or [] if row.model == "two-tower"]
    [window] = [row for row in simple.windows if row.window == "validation"]
    slices = {row.slice: row.recall_at_200 for row in window.slices}
    won = pipeline.replaces(slices["all"], slices["demo"])
    assert found.chosen == ("multi-interest" if won else "two-tower")


def test_ac19_window_c_is_refused(
    copied: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    logged, before = windows.LOG.exists(), copied.kept()
    assert copied.score("C") == 1
    assert "Window C" in capsys.readouterr().out
    assert copied.kept() == before
    content = copied.plan("points-tune").model_dump()
    content["plans"][0]["window"] = "C"
    with pytest.raises(ValueError, match="window"):
        type(copied.plan("points-tune")).model_validate(content)
    assert windows.LOG.exists() == logged


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("no model", "--fetch points-full"),
        ("other split tables", "--fetch points-full"),
        ("damaged model", "damaged"),
        ("no baseline", "als.py"),
        ("no simple tower", "retrieval.py"),
    ],
)
def test_ac20_problems_are_named(
    copied: Any, capsys: pytest.CaptureFixture[str], problem: str, message: str
) -> None:
    # The version that is scored last, so that nothing may start before the check.
    folder = copied.folder / "multi-interest" / "B" / "with-tags"
    manifest = folder / "manifest.json"
    if problem == "no model":
        manifest.unlink()
    elif problem == "damaged model":
        (folder / "model.pt").write_bytes(b"damaged")
    elif problem == "no baseline":
        (copied.interim / "results" / "als" / "B-demo.parquet").unlink()
    elif problem == "no simple tower":
        (copied.interim / "results" / "two-tower" / "B-demo.parquet").unlink()
    else:
        content = json.loads(manifest.read_text())
        manifest.write_text(json.dumps({**content, "split_manifest_sha256": "other"}))
    before = copied.kept()
    assert copied.score() == 1
    assert message in capsys.readouterr().out
    assert copied.kept() == before

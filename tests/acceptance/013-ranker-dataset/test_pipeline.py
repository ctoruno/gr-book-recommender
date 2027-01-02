"""AC11-AC14: no future data, reruns, and failures that change nothing."""

import json
import shutil
from typing import Any

import pytest

from grbookrec.data import windows

TABLES = ["drawn"] + [
    f"{part}_{version}"
    for part in ("training", "tuning")
    for version in ("with_tags", "without_tags")
]


def test_ac11_later_ratings_change_only_the_grades(
    made: Any, other_ratings: Any
) -> None:
    assert other_ratings.run() == 0
    for version in ("with_tags", "without_tags"):
        query = f"""
            select reader, profile, rank, work_id, score, already_read
            from {{tuning_{version}}} order by all
        """
        assert made.rows(query) == other_ratings.rows(query)
        query = f"select grade from {{tuning_{version}}} order by reader, profile, rank"
        assert made.rows(query) != other_ratings.rows(query)


def test_ac12_window_c_is_never_loaded(copied: Any) -> None:
    logged = windows.LOG.exists()
    shutil.rmtree(copied.interim / "split" / "C")
    for path in (copied.interim / "clean" / "reads").glob("year=2017*"):
        shutil.rmtree(path)
    assert copied.run() == 0
    assert windows.LOG.exists() == logged


def test_ac13_a_rerun_gives_the_same_tables(made: Any, copied: Any) -> None:
    assert copied.run() == 0
    for name in TABLES:
        query = f"from {{{name}}}"
        assert made.rows(query) == copied.rows(query), name
    assert made.report.read_text() == copied.report.read_text()


def test_ac13_another_seed_draws_others(made: Any, copied: Any) -> None:
    copied.configure(seed=7)
    assert copied.run() == 0
    query = "select reader from {drawn} where part = 'tuning' order by all"
    assert made.rows(query) != copied.rows(query)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("no model", "--fetch points-full"),
        ("other split tables", "--fetch points-full"),
        ("damaged model", "damaged"),
        ("no evaluation", "evaluation.py"),
        ("old evaluation", "evaluation.py"),
        ("share above 1", "short_share"),
        ("share below 0", "short_share"),
        ("no readers", "training_readers"),
        ("no config", "ranker.toml"),
    ],
)
def test_ac14_problems_are_named(
    copied: Any, capsys: pytest.CaptureFixture[str], problem: str, message: str
) -> None:
    # The version that is made last, so that nothing may start before the check.
    folder = copied.models / "B" / "without-tags"
    evaluated = copied.interim / "evaluation" / "manifest.json"
    config = copied.config.read_text()
    if problem == "no model":
        (folder / "manifest.json").unlink()
    elif problem == "damaged model":
        (folder / "model.pt").write_bytes(b"damaged")
    elif problem == "no evaluation":
        evaluated.unlink()
    elif problem in ("other split tables", "old evaluation"):
        path = evaluated if problem == "old evaluation" else folder / "manifest.json"
        content = json.loads(path.read_text())
        content["split_manifest_sha256"] = "another"
        path.write_text(json.dumps(content))
    elif problem == "share above 1":
        copied.config.write_text(config.replace("0.4", "1.1"))
    elif problem == "share below 0":
        copied.config.write_text(config.replace("0.4", "-0.1"))
    elif problem == "no readers":
        copied.config.write_text(config.replace("= 401", "= 0"))
    else:
        copied.config.unlink()
    before = copied.kept()
    assert copied.run() == 1
    assert message in capsys.readouterr().out
    assert copied.kept() == before

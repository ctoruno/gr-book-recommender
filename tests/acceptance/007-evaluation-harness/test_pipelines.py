"""AC1-AC4, AC9, AC12-AC17: who is scored, and the popularity baseline."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from random import Random
from typing import Any

import duckdb
import evaluation
import popularity
import pytest
import split

from grbookrec.data import windows
from grbookrec.eval.results import Evaluation, Results

Read = tuple[str, int, int, str]
CUTOFF = "2016-01-01"


def read(user: str, work: int, day: str = "2015-01-01", rating: int = 5) -> Read:
    return user, work, rating, day


def catalog(works: Iterable[int]) -> list[Read]:
    """Fifty old ratings for each work, which puts it in the catalog."""
    return [read(f"fan-{n:02}", work, rating=3) for work in works for n in range(50)]


def reader(user: str, books: Iterable[int], *later: int, rating: int = 5) -> list[Read]:
    """Someone with these books in their history, who reads the later ones in 2016."""
    known = [read(user, work, rating=rating) for work in books]
    return known + [read(user, work, "2016-05-01") for work in later]


# Reader `ann` is in every slice, so each run has something to report.
ANN = reader("ann", range(1, 6), 8)


@dataclass
class Workspace:
    root: Path

    @property
    def interim(self) -> Path:
        return self.root / "interim"

    @property
    def report(self) -> Path:
        return self.root / "evaluation.json"

    @property
    def results(self) -> Path:
        return self.root / "popularity.json"

    def split(self, reads: Iterable[Read], note: str = "") -> None:
        clean = self.interim / "clean"
        clean.mkdir(parents=True, exist_ok=True)
        rows = list(reads)
        source = self.root / "reads.json"
        names = ("user_id", "work_id", "rating", "event_date")
        source.write_text(
            "\n".join(json.dumps(dict(zip(names, row, strict=True))) for row in rows)
        )
        with duckdb.connect() as db:
            db.execute(f"""
                copy (
                    select user_id, work_id::int as work_id, rating::tinyint as rating,
                        event_date::date as event_date, false as bulk_import,
                        year(event_date::date) as year
                    from '{source.as_posix()}'
                ) to '{(clean / "reads").as_posix()}'
                (format parquet, partition_by (year), overwrite true)
            """)
        manifest = {"note": note, "tables": [{"table": "reads", "rows": len(rows)}]}
        (clean / "manifest.json").write_text(json.dumps(manifest))
        assert split.main(clean, self.interim / "split", self.root / "split.json") == 0

    def evaluate(self, *names: str) -> int:
        return evaluation.main(names or ("B",), self.interim, self.report)

    def popularity(self, *names: str) -> int:
        return popularity.main(names or ("B",), self.interim, self.results)

    def run(self, reads: Iterable[Read]) -> None:
        self.split(reads)
        assert self.evaluate() == 0

    def table(self, name: str) -> list[dict[str, Any]]:
        """A table of window B, with user IDs in place of reader numbers."""
        folder = (self.interim / "evaluation" / "B").as_posix()
        with duckdb.connect() as db:
            join = "" if name == "readers" else "join readers using (reader)"
            db.execute(f"create view readers as from '{folder}/readers.parquet'")
            found = db.sql(f"select * from '{folder}/{name}.parquet' {join}")
            rows = [dict(zip(found.columns, r, strict=True)) for r in found.fetchall()]
        return [{k: v for k, v in row.items() if k != "reader"} for row in rows]

    def demo(self) -> dict[str, set[int]]:
        profiles: dict[str, set[int]] = {}
        for row in self.table("demo"):
            profiles.setdefault(row["user_id"], set()).add(row["work_id"])
        return profiles

    def lists(self, profile: str = "full") -> dict[str, list[int]]:
        """The popularity lists, best book first."""
        with duckdb.connect() as db:
            evaluation.open_window(db, "B", self.interim)
            popularity.recommend(db, "B", profile, self.interim)
            rows = db.execute("""
                select user_id, list(work_id order by rank)
                from lists join readers using (reader) group by 1
            """).fetchall()
        return dict(rows)

    def files(self) -> dict[str, bytes]:
        return {
            str(path.relative_to(self.root)): path.read_bytes()
            for path in sorted(self.root.rglob("*"))
            if path.is_file() and "clean" not in path.parts
        }


@pytest.fixture
def space(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path)


def test_ac1_ac2_who_and_what_is_scored(space: Workspace) -> None:
    space.run(
        [
            *catalog(range(1, 11)),
            *ANN,
            *reader("two", [1, 2], 9),
            *reader("three", [1, 2, 3], 9, 90, 91),
            *reader("obscure", [1, 2, 3], 90),
            *reader("new", [], 9),
        ]
    )
    assert {row["user_id"] for row in space.table("readers")} == {"ann", "three"}
    asked = {(row["user_id"], row["work_id"]) for row in space.table("targets")}
    assert asked == {("ann", 8), ("three", 9)}
    [window] = Evaluation.load(space.report).windows
    assert window.readers == 5
    assert (window.too_few_reads, window.nothing_to_predict) == (2, 1)
    assert window.scored == 2
    assert window.books_to_predict == 2
    # `ann` read one book and `three` read three, and two of the four can be suggested.
    assert window.share_in_catalog == 0.5


def test_ac2_grades_follow_the_rating(space: Workspace) -> None:
    ratings = {6: 5, 7: 4, 8: 3, 9: 0}
    later = [read("ann", work, "2016-02-01", r) for work, r in ratings.items()]
    space.run([*catalog(range(1, 11)), *reader("ann", range(1, 6)), *later])
    grades = {row["work_id"]: row["grade"] for row in space.table("targets")}
    assert grades == {6: 3, 7: 2, 8: 1, 9: 1}


def test_ac3_demo_profiles(space: Workspace) -> None:
    rng = Random(0)
    rows = [*catalog(range(1, 41)), *reader("four", range(1, 5), 30)]
    rows += [read("four", work, rating=3) for work in range(5, 15)]
    rows += [read("four", work) for work in range(90, 95)]  # Not in the catalog.
    rows += [read("four", 15, "2016-03-01")]
    for n in range(40):
        liked = rng.sample(range(1, 30), 12)
        rows += reader(f"reader-{n}", liked, 35, rating=rng.choice([4, 5]))
        rows += reader(f"reader-{n}", {31, 32, 33}, rating=2)
    space.run(rows)
    profiles = space.demo()
    assert set(profiles) == {f"reader-{n}" for n in range(40)}
    assert {len(books) for books in profiles.values()} == {5, 6, 7}
    for user, books in profiles.items():
        allowed = {w for u, w, r, day in rows if u == user and r >= 4 and day < CUTOFF}
        assert books <= allowed
    assert len(space.table("demo")) == sum(map(len, profiles.values()))
    marked = {row["user_id"] for row in space.table("readers") if row["has_demo"]}
    assert marked == set(profiles)

    rng.shuffle(rows)
    space.run(rows)
    assert space.demo() == profiles


def test_ac3_another_seed_gives_other_profiles(
    space: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    space.run([*catalog(range(1, 41)), *reader("ann", range(1, 31), 35)])
    first = space.demo()
    monkeypatch.setattr(evaluation, "SEED", evaluation.SEED + 1)
    assert space.evaluate() == 0
    assert space.demo() != first


def test_ac4_the_future_changes_nothing_a_model_knows(space: Workspace) -> None:
    known = [*catalog(range(1, 41))]
    known += [read(f"recent-{work}", work, "2015-12-01") for work in range(9, 20)]
    known += [r for n in range(9) for r in reader(f"reader-{n}", range(n + 1, n + 20))]
    later = [read(f"reader-{n}", 35, "2016-02-01") for n in range(9)]

    def facts() -> tuple[Any, ...]:
        groups = {
            (row["user_id"], row["work_id"], row["popularity_group"])
            for row in space.table("targets")
            if row["work_id"] == 35
        }
        return space.demo(), groups, space.lists("full"), space.lists("demo")

    space.run(known + later)
    before = facts()
    changed = [(user, work, 1, "2016-11-30") for user, work, _, _ in later]
    changed += [read(f"new-{n}", w, CUTOFF) for n in range(200) for w in (35, 36, 90)]
    space.run(known + changed)
    assert facts() == before


def test_ac9_short_histories(space: Workspace) -> None:
    space.run(
        [
            *catalog(range(1, 13)),
            *reader("three", range(1, 4), 12),
            *reader("seven", range(1, 8), 12),
            *reader("eight", range(1, 9), 12),
        ]
    )
    assert space.popularity() == 0
    [window] = Results.load(space.results).windows
    readers = {row.slice: row.readers for row in window.slices}
    assert readers == {"all": 3, "short_history": 2, "demo": 2}
    [counts] = Evaluation.load(space.report).windows
    assert (counts.scored, counts.short_history, counts.demo) == (3, 2, 2)


def test_ac12_popularity_counts_three_months(space: Workspace) -> None:
    rows = [*catalog(range(1, 11)), *reader("ann", [1, 2, 3, 4, 7], 10)]
    # Read in the 3 months: book 7 three times, books 6 and 9 twice, book 5 once.
    recent = {7: 3, 9: 2, 6: 2, 5: 1}
    rows += [
        read(f"r{n}", w, "2015-10-01") for w, c in recent.items() for n in range(c)
    ]
    # One day too early, and one day too late.
    rows += [read(f"early-{n}", 8, "2015-09-30") for n in range(9)]
    rows += [read(f"late-{n}", 8, CUTOFF) for n in range(9)]
    space.run(rows)
    assert space.lists()["ann"] == [6, 9, 5, 8, 10]
    # Only the books in the profile are excluded, and all five were rated 5.
    assert space.demo()["ann"] == {1, 2, 3, 4, 7}
    assert space.lists("demo")["ann"] == [6, 9, 5, 8, 10]


def test_ac12_demo_excludes_only_the_profile(space: Workspace) -> None:
    space.run([*catalog(range(1, 41)), *reader("ann", range(1, 31), 35)])
    profile = space.demo()["ann"]
    assert space.lists()["ann"] == list(range(31, 41))
    assert space.lists("demo")["ann"] == [w for w in range(1, 41) if w not in profile]


def test_ac13_heavy_readers_still_get_200_books(space: Workspace) -> None:
    works = range(1, 421)
    books = [*range(1, 150), *range(200, 260)]
    space.run([*catalog(works), *reader("heavy", books, 400), *ANN])
    lists = space.lists()
    expected = [work for work in works if work not in books][:200]
    assert lists["heavy"] == expected
    assert lists["ann"] == list(range(6, 206))


def random_reads() -> list[Read]:
    rng, start = Random(3), date(2015, 1, 1)
    rows = catalog(range(1, 61))
    for n in range(80):
        for work in rng.sample(range(1, 70), rng.randrange(3, 40)):
            day = start + timedelta(days=rng.randrange(700))
            rows.append(read(f"reader-{n}", work, day.isoformat(), rng.randrange(6)))
    return rows


def test_ac14_ac15_records(
    space: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    names = ("validation", "B")
    rows = random_reads()
    space.split(rows)
    (space.interim / "split").rename(space.root / "elsewhere")
    assert space.evaluate(*names) == 1
    assert "pipelines/split.py" in capsys.readouterr().out
    assert not (space.interim / "evaluation").exists()
    (space.root / "elsewhere").rename(space.interim / "split")
    assert space.popularity(*names) == 1
    assert "pipelines/evaluation.py" in capsys.readouterr().out
    assert not space.results.exists()

    assert space.evaluate(*names) == 0
    assert space.popularity(*names) == 0
    first = space.files()
    assert space.evaluate(*names) == 0
    assert space.popularity(*names) == 0
    assert space.files() == first
    assert [w.window for w in Results.load(space.results).windows] == list(names)

    scores = space.interim / "results" / "popularity"
    assert {path.name for path in scores.iterdir()} == {
        f"{window}-{profile}.parquet"
        for window in names
        for profile in ("full", "demo")
    }
    manifest = json.loads((space.interim / "evaluation" / "manifest.json").read_text())
    assert set(manifest) == {
        *("split_manifest_sha256", "git_commit", "uncommitted_changes"),
        *("duckdb_version", "seed", "settings", "tables"),
    }
    assert len(manifest["tables"]) == 6

    # Missing split tables leave the earlier tables and results as they were.
    (space.interim / "split").rename(space.root / "elsewhere")
    before = space.files()
    assert space.evaluate(*names) == 1
    assert "pipelines/split.py" in capsys.readouterr().out
    assert space.files() == before
    (space.root / "elsewhere").rename(space.interim / "split")

    space.split(rows, note="made again")
    before = space.files()
    assert space.popularity(*names) == 1
    assert "pipelines/evaluation.py" in capsys.readouterr().out
    assert space.files() == before


def test_ac17_window_c_is_refused(
    space: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    space.run([*catalog(range(1, 11)), *ANN, read("ann", 9, "2017-02-01")])
    logged = windows.LOG.exists()
    before = space.files()
    for run in (space.evaluate, space.popularity):
        assert run("C") == 1
        assert "Window C" in capsys.readouterr().out
    assert space.files() == before
    assert windows.LOG.exists() == logged

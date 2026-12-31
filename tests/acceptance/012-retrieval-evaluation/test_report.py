"""AC13, AC15, AC16 and AC18: the committed files, the real models and the page."""

import re
from pathlib import Path

import duckdb
import evaluation
import numpy as np
import pytest
import retrieval as pipeline
import two_tower
from als import average_scores

from grbookrec.eval.results import Difference, Evaluation, Results
from grbookrec.models.search import Search
from grbookrec.training import Trainings

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
PAGE = ROOT / "site" / "dist" / "docs" / "retrieval" / "index.html"
INTERIM = ROOT / "data" / "interim"
VERSIONS = ("two-tower-without-tags", "two-tower")
CAPTIONS = {"validation": "at the end of 2015", "B": "in 2016"}


@pytest.mark.parametrize("version", VERSIONS)
def test_ac13_committed_results(version: str) -> None:
    path = DATA / "results" / f"{version}.json"
    counted = Evaluation.load(DATA / "evaluation.json")
    results = Results.load(path)
    assert results.model == version
    assert [row.window for row in results.windows] == ["validation", "B"]
    for counts, found in zip(counted.windows, results.windows, strict=True):
        assert {row.slice: row.readers for row in found.slices} == {
            "all": counts.scored,
            "short_history": counts.short_history,
            "demo": counts.demo,
        }
    text = path.read_text(encoding="utf-8")
    for word in ("user_id", "work_id", "description", '"C"'):
        assert word not in text
    # The only long texts are the commit and the checksums of the two models.
    assert len(re.findall(r"[0-9a-f]{32,}", text)) == 3


def test_ac13_committed_search() -> None:
    path = DATA / "search.json"
    found = pipeline.SearchCheck.load(path)
    assert found.window == "validation"
    assert found.readers == Trainings.load(DATA / "two-tower-training.json").scored
    text = path.read_text(encoding="utf-8")
    for word in ("user_id", "work_id", "description", '"C"'):
        assert word not in text


@pytest.mark.parametrize("name", ["popularity", "als", "content"])
def test_ac13_the_baselines_are_as_they_were(name: str) -> None:
    """They gain no new field, and are still valid."""
    path = DATA / "results" / f"{name}.json"
    assert Results.load(path).comparisons is None
    assert "comparisons" not in path.read_text(encoding="utf-8")


@pytest.mark.live
@pytest.mark.parametrize("version", VERSIONS)
def test_ac15_the_logged_recall_again(tmp_path: Path, version: str) -> None:
    [logged] = [
        row.points[-1]
        for row in Trainings.load(DATA / "two-tower-training.json").trainings
        if (row.window, row.tags_and_genres) == ("validation", version == "two-tower")
    ]
    with evaluation.connect(tmp_path) as db:
        two_tower.open_sample(db, "validation", INTERIM)
        for profile, name, value in (
            ("full", "all", logged.recall_at_200_all),
            ("demo", "demo", logged.recall_at_200_demo),
        ):
            pipeline.recommend(db, "validation", profile, INTERIM, version)
            measured = average_scores(db, profile)[f"{name}.recall_at_200"]
            assert measured == pytest.approx(value, abs=0.001)


@pytest.mark.live
@pytest.mark.parametrize("version", VERSIONS)
def test_ac16_real_lists_are_exact(tmp_path: Path, version: str) -> None:
    folder = pipeline.model_folder(INTERIM, "validation", version)
    with duckdb.connect() as db:
        _, model = two_tower.load_model(db, "validation", INTERIM, folder)
    with evaluation.connect(tmp_path) as db:
        two_tower.open_sample(db, "validation", INTERIM)
        works = db.sql("select work_id from catalog order by work_id").fetchnumpy()
        profiles = two_tower.load_profile(db, "full", np.asarray(works["work_id"]))
    books = model.book_vectors()
    some = slice(0, 1_000)
    readers = model.reader_vectors(profiles.history[some], profiles.weights[some])
    rows, columns, ranks = Search(books).find(readers, profiles.read[some], 200)
    found = np.full((1_000, 200), -1)
    found[rows, ranks - 1] = columns
    assert (found >= 0).all()
    for number, reader in enumerate(readers):
        own = profiles.read[number].indices
        assert len(set(found[number].tolist())) == 200
        assert not np.isin(found[number], own).any()
        scores = books @ reader
        best = np.sort(np.delete(scores, own))[::-1][:200]
        assert np.abs(scores[found[number]] - best).max() < 1e-6


@pytest.mark.site
def test_ac18_page_shows_the_results() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")

    def table(caption: str) -> str:
        start = html.index(caption)
        return html[start : html.index("</table>", start)]

    with_tags, without = (
        Results.load(DATA / "results" / f"{name}.json")
        for name in ("two-tower", "two-tower-without-tags")
    )
    for window in with_tags.windows:
        recall = table(f"Recall {CAPTIONS[window.window]}")
        assert ">Two-tower<" in recall
        for row in window.slices:
            interval = row.metrics.recall_at_200
            assert f"{interval.value:.3f}" in recall
            assert f"{interval.low:.3f}–{interval.high:.3f}" in recall
        if window.window == "B":
            groups = table("Recall@200 in 2016")
            for row in window.popularity_groups:
                assert f"{row.recall_at_200.value:.3f}" in groups

    def signed(value: float) -> str:
        sign = "" if abs(value) < 0.0005 else "+" if value > 0 else "−"
        return f"{sign}{abs(value):.3f}"

    def check(difference: Difference, place: str) -> None:
        assert signed(difference.value) in place
        assert f"{signed(difference.low)} to {signed(difference.high)}" in place

    nutshell = table("The four methods, and the share")
    for name in ("popularity", "als", "content", "two-tower"):
        results = Results.load(DATA / "results" / f"{name}.json")
        [year] = [row for row in results.windows if row.window == "B"]
        for row in year.slices:
            if row.slice != "short_history":
                assert f"{row.metrics.recall_at_200.value * 100:.1f}%" in nutshell

    overall = table("The two-tower minus each simple method in 2016")
    by_group = table("The two-tower minus each simple method in Recall@200")
    tags = table("The two-tower with and without tags and genres in 2016")
    gained = table("What tags and genres add in 2016")
    for other in with_tags.comparisons or []:
        [year] = [row for row in other.windows if row.window == "B"]
        place = overall if other.model != "two-tower-without-tags" else gained
        for row in year.slices:
            for metric in (
                row.recall_at_10,
                row.recall_at_200,
                row.ndcg_at_10,
                row.mrr,
            ):
                check(metric, place)
        if place is overall:
            for row in year.popularity_groups:
                check(row.recall_at_200, by_group)
    for results in (with_tags, without):
        [year] = [row for row in results.windows if row.window == "B"]
        for row in year.slices:
            assert f"{row.metrics.recall_at_200.value:.3f}" in tags

    start = html.index('id="the-fourth-score')
    section = html[start : html.index("<h2", start)]
    assert "tags, genres, titles and descriptions" in section
    assert "late 2017" in section
    search = pipeline.SearchCheck.load(DATA / "search.json")
    start = html.index("Searching the map</h2>")
    section = html[start : html.index("<h2", start)]
    assert f"{search.books:,}" in section
    assert f"{search.median_milliseconds:.1f} milliseconds" in section

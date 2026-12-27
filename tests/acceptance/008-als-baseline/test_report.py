"""AC12, AC14 and AC16: the committed file, the real tables, and the page."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pytest

from grbookrec.data import windows
from grbookrec.eval.results import Evaluation, Results

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
ALS, POPULARITY = (DATA / "results" / f"{name}.json" for name in ("als", "popularity"))
PAGE = ROOT / "site" / "dist" / "docs" / "retrieval" / "index.html"
INTERIM = ROOT / "data" / "interim"
CAPTIONS = {"validation": "at the end of 2015", "B": "in 2016"}


def test_ac12_committed_file() -> None:
    evaluation, results = Evaluation.load(DATA / "evaluation.json"), Results.load(ALS)
    assert [row.window for row in results.windows] == ["validation", "B"]
    assert results.compared_with is not None
    assert results.compared_with.model == "popularity"
    other = Results.load(POPULARITY)
    assert other.compared_with is None
    for counts, found, against, compared in zip(
        evaluation.windows,
        results.windows,
        other.windows,
        results.compared_with.windows,
        strict=True,
    ):
        assert {row.slice: row.readers for row in found.slices} == {
            "all": counts.scored,
            "short_history": counts.short_history,
            "demo": counts.demo,
        }
        # A paired difference has the same mean as the difference of the two means.
        for ours, theirs, row in zip(
            found.slices, against.slices, compared.slices, strict=True
        ):
            gap = ours.metrics.recall_at_200.value - theirs.metrics.recall_at_200.value
            assert row.recall_at_200.value == pytest.approx(gap, abs=2e-6)
    text = ALS.read_text(encoding="utf-8")
    assert "user_id" not in text and "work_id" not in text


@pytest.mark.live
def test_ac14_recall_from_the_saved_vectors() -> None:
    """Works out 200 readers again from the equations, without `implicit`."""
    folder = INTERIM / "als" / "validation"
    vectors = np.load(folder / "vectors.npy").astype(np.float64)
    works = np.load(folder / "works.npy")
    settings = json.loads((folder / "manifest.json").read_text())["settings"]
    weights = np.array([1, 0.25, 0.5, 1, 1.5, 2]) * settings["alpha"]
    squares = vectors.T @ vectors + settings["regularization"] * np.eye(
        vectors.shape[1]
    )
    tables = (INTERIM / "evaluation" / "validation").as_posix()
    scores = (INTERIM / "results" / "als" / "validation-full.parquet").as_posix()
    with duckdb.connect() as db:
        db.execute("set memory_limit = '8GB'")
        windows.history(db, "validation", interim=INTERIM).create_view("history")
        db.execute(f"""
            create table readers as
            from '{tables}/readers.parquet' where reader % 1000 = 7
        """)
        known = db.sql("""
            select reader, work_id, rating from history join readers using (user_id)
        """).fetchnumpy()
        asked = db.sql(f"""
            select reader, work_id from '{tables}/targets.parquet'
            semi join readers using (reader)
        """).fetchnumpy()
        saved = dict(
            db.sql(f"""
                select reader, recall_at_200 from '{scores}'
                semi join readers using (reader)
            """).fetchall()
        )
    assert len(saved) >= 200
    for reader, recall in saved.items():
        mine = known["reader"] == reader
        kept = np.isin(known["work_id"][mine], works)
        columns = np.searchsorted(works, known["work_id"][mine][kept])
        confidence = weights[known["rating"][mine][kept]]
        own = vectors[columns]
        left = squares + (own.T * (confidence - 1)) @ own
        scores = vectors @ np.linalg.solve(left, own.T @ confidence)
        scores[columns] = -np.inf
        best = works[np.argsort(-scores, kind="stable")[:200]]
        wanted = asked["work_id"][asked["reader"] == reader]
        # One book at the end of the list may differ, because of rounding.
        assert abs(np.isin(wanted, best).mean() - recall) <= 1 / len(wanted) + 1e-9


@pytest.mark.site
def test_ac16_page_shows_the_results() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")

    def table(caption: str) -> str:
        start = html.index(caption)
        return html[start : html.index("</table>", start)]

    results = Results.load(ALS)
    for window in results.windows:
        recall = table(f"Recall {CAPTIONS[window.window]}")
        assert ">ALS<" in recall and ">Popularity<" in recall
        for row in window.slices:
            interval = row.metrics.recall_at_200
            assert f"{interval.value:.3f}" in recall
            assert f"{interval.low:.3f}–{interval.high:.3f}" in recall
        if window.window == "B":
            groups = table("Recall@200 in 2016")
            for row in window.popularity_groups:
                assert f"{row.recall_at_200.value:.3f}" in groups
    assert results.compared_with is not None
    [year] = [row for row in results.compared_with.windows if row.window == "B"]

    def signed(value: float) -> str:
        sign = "" if abs(value) < 0.0005 else "+" if value > 0 else "−"
        return f"{sign}{abs(value):.3f}"

    differences = table("ALS minus popularity in 2016")
    shown = [
        (metric, differences)
        for row in year.slices
        for metric in (row.recall_at_10, row.recall_at_200, row.ndcg_at_10, row.mrr)
    ]
    groups = table("ALS minus popularity in Recall@200")
    shown += [(row.recall_at_200, groups) for row in year.popularity_groups]
    for metric, place in shown:
        assert f"{signed(metric.low)} to {signed(metric.high)}" in place
        assert signed(metric.value) in place

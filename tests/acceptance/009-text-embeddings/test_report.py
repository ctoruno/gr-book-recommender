"""AC14, AC16, AC18 and AC20: the committed files, the real model, and the page."""

import json
from pathlib import Path

import embed
import numpy as np
import pytest

from grbookrec.eval.results import Evaluation, Results

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
CONTENT = DATA / "results" / "content.json"
TEXTS = DATA / "embeddings.json"
PAGE = ROOT / "site" / "dist" / "docs" / "retrieval" / "index.html"
INTERIM = ROOT / "data" / "interim"
CAPTIONS = {"validation": "at the end of 2015", "B": "in 2016"}


def test_ac14_committed_file() -> None:
    evaluation, results = (
        Evaluation.load(DATA / "evaluation.json"),
        Results.load(CONTENT),
    )
    assert results.model == "content"
    assert [row.window for row in results.windows] == ["validation", "B"]
    assert results.compared_with is not None
    assert results.compared_with.model == "popularity"
    for counts, found in zip(evaluation.windows, results.windows, strict=True):
        assert {row.slice: row.readers for row in found.slices} == {
            "all": counts.scored,
            "short_history": counts.short_history,
            "demo": counts.demo,
        }
    text = CONTENT.read_text(encoding="utf-8")
    for word in ("user_id", "work_id", "description"):
        assert f'"{word}"' not in text


def test_ac20_committed_text_lengths() -> None:
    found = json.loads(TEXTS.read_text(encoding="utf-8"))
    settings = Results.load(CONTENT).settings
    assert found["encoding"] == {key: settings[key] for key in embed.ENCODING}
    texts = found["texts"]
    assert texts["works_cut"] / texts["works"] == pytest.approx(
        texts["share_of_works_cut"], abs=1e-6
    )


@pytest.mark.live
def test_ac16_the_real_model_gives_the_saved_vectors() -> None:
    folder = INTERIM / "embeddings"
    works, vectors = np.load(folder / "works.npy"), np.load(folder / "vectors.npy")
    assert len(works) == 147_422
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1, abs=1e-5)
    texts = dict(embed.read_texts(INTERIM))
    assert list(texts) == works.tolist()
    some = np.linspace(0, len(works) - 1, 20).astype(int)
    again = embed.load_model()([texts[int(work)] for work in works[some]])
    assert again == pytest.approx(vectors[some], abs=1e-5)


@pytest.mark.site
def test_ac18_page_shows_the_results() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")

    def table(caption: str) -> str:
        start = html.index(caption)
        return html[start : html.index("</table>", start)]

    results = Results.load(CONTENT)
    for window in results.windows:
        recall = table(f"Recall {CAPTIONS[window.window]}")
        for model in ("Popularity", "ALS", "Content"):
            assert f">{model}<" in recall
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

    texts = json.loads(TEXTS.read_text(encoding="utf-8"))["texts"]
    start = html.index('id="what-we-leave-unread"')
    unread = html[start : html.index("<h2", start)]
    for number in (texts["works"], texts["works_cut"], texts["median_words"]):
        assert f"{number:,}" in unread
    for share in (
        "share_of_works_cut",
        "median_share_lost",
        "share_of_all_tokens_lost",
    ):
        assert f"{texts[share] * 100:.0f}%" in unread

    differences = table("Content minus popularity in 2016")
    shown = [
        (metric, differences)
        for row in year.slices
        for metric in (row.recall_at_10, row.recall_at_200, row.ndcg_at_10, row.mrr)
    ]
    groups = table("Content minus popularity in Recall@200")
    shown += [(row.recall_at_200, groups) for row in year.popularity_groups]
    for metric, place in shown:
        assert f"{signed(metric.low)} to {signed(metric.high)}" in place
        assert signed(metric.value) in place

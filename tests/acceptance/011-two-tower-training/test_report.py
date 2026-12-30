"""AC14, AC15, AC20 and AC21: the committed files, the real models and the site page."""

import re
from pathlib import Path

import evaluation
import numpy as np
import pytest
import two_tower as pipeline

from grbookrec.data.raw import sha256
from grbookrec.training import SavedManifest, Trainings

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
PAGE = ROOT / "site" / "dist" / "docs" / "retrieval" / "index.html"
INTERIM = ROOT / "data" / "interim"


def test_ac14_the_winner_is_used() -> None:
    config = pipeline.load_config(pipeline.CONFIG)
    tuned = Trainings.load(DATA / pipeline.REPORTS["tune"])
    assert config.grid and config.full
    tried = {(t.target_months, t.epochs) for t in tuned.trainings}
    assert tried == {
        (months, epochs)
        for months in config.grid.target_months
        for epochs in config.grid.epochs
    }
    best = max(tuned.trainings, key=lambda t: t.points[-1].recall_at_200_all or 0)
    assert (config.full.target_months, config.full.epochs) == (
        best.target_months,
        best.epochs,
    )
    full = Trainings.load(DATA / pipeline.REPORTS["full"])
    for training in full.trainings:
        assert (training.target_months, training.epochs) == (
            best.target_months,
            best.epochs,
        )


@pytest.mark.parametrize("name", ["tune", "full"])
def test_ac15_committed_files(name: str) -> None:
    path = DATA / pipeline.REPORTS[name]
    report = Trainings.load(path)
    text = path.read_text(encoding="utf-8")
    for word in ("user_id", "work_id", "description", '"C"'):
        assert word not in text
    # The only long texts are three checksums and the commit, never a reader's ID.
    assert len(re.findall(r"[0-9a-f]{32,}", text)) == 4
    for training in report.trainings:
        assert len(training.points) == training.epochs
        for point in training.points:
            assert (point.recall_at_200_all is None) == (training.window == "B")
            assert (point.recall_at_200_demo is None) == (training.window == "B")
    kinds = sorted((t.window, t.tags_and_genres) for t in report.trainings)
    if name == "tune":
        assert kinds == [("validation", True)] * 4
    else:
        assert kinds == [
            ("B", False),
            ("B", True),
            ("validation", False),
            ("validation", True),
        ]


@pytest.mark.live
@pytest.mark.parametrize("window", ["validation", "B"])
@pytest.mark.parametrize("variant", ["with-tags", "without-tags"])
def test_ac20_the_saved_models(tmp_path: Path, window: str, variant: str) -> None:
    folder = INTERIM / "two-tower" / "models" / window / variant
    made = SavedManifest.load(folder / "manifest.json")
    job = pipeline.load_job("full", INTERIM)
    assert made.job_id == job.id
    assert made.split_manifest_sha256 == sha256(INTERIM / "split" / "manifest.json")
    vectors = INTERIM / "embeddings" / "vectors.npy"
    assert made.embeddings_sha256 == sha256(vectors)
    [exported] = [
        training
        for training in Trainings.load(DATA / pipeline.REPORTS["full"]).trainings
        if (training.window, training.tags_and_genres)
        == (window, variant == "with-tags")
    ]
    assert exported.targets == made.targets
    with evaluation.connect(tmp_path) as db:
        works, model = pipeline.load_model(db, window, INTERIM, folder)
        assert len(works) == made.books
        lengths = np.linalg.norm(model.book_vectors(), axis=1)
        assert lengths == pytest.approx(1, abs=1e-5)
        if window == "B":
            return
        inputs = INTERIM / "two-tower" / "inputs" / window / "inputs.npz"
        measured = pipeline.scorer(db, inputs)(model)
    logged = exported.points[-1]
    for name, value in (
        ("all.recall_at_200", logged.recall_at_200_all),
        ("demo.recall_at_200", logged.recall_at_200_demo),
    ):
        assert measured[name] == pytest.approx(value, abs=0.001)


@pytest.mark.site
def test_ac21_page_shows_both_files() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    tables = {
        "tune": "Four ways to train it",
        "full": "With and without tags",
    }
    for name, caption in tables.items():
        start = html.index(caption)
        table = html[start : html.index("</table>", start)]
        for training in Trainings.load(DATA / pipeline.REPORTS[name]).trainings:
            if training.window == "validation":
                last = training.points[-1]
                assert f"{last.recall_at_200_all:.3f}" in table
                assert f"{last.recall_at_200_demo:.3f}" in table
    section = html[html.index(tables["tune"]) : html.index("Searching the map</h2>")]
    assert "a tenth of the readers" in section
    assert "tags, genres, titles and descriptions" in section
    assert "late 2017" in section

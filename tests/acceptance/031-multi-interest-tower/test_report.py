"""AC15, AC18, AC21, AC24 and AC26: the committed files, the real models, the page."""

import hashlib
from pathlib import Path

import evaluation
import numpy as np
import pytest
import retrieval as pipeline
import two_tower
from als import average_scores

from grbookrec.eval.results import Difference, Evaluation, Results
from grbookrec.training import TrainingRecord, Trainings

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
PAGE = ROOT / "site" / "dist" / "docs" / "retrieval" / "index.html"
INTERIM = ROOT / "data" / "interim"
VERSIONS = ("multi-interest-without-tags", "multi-interest")
FILES = (
    "multi-interest.json",
    "multi-interest-tuning.json",
    "multi-interest-training.json",
    "results/multi-interest.json",
    "results/multi-interest-without-tags.json",
)

# What 007 to 012 committed, by the start of each checksum.
EARLIER = {
    "results/popularity.json": "99114bfa0ec9dee7",
    "results/als.json": "9a94b6179f131b9b",
    "results/content.json": "6711cdbb719f5dc5",
    "results/two-tower.json": "a9acc767ab6ec35e",
    "results/two-tower-without-tags.json": "066b790e61b1fef8",
    "two-tower-sample.json": "d05389df35d49454",
    "two-tower-tuning.json": "2a6eb7fe3730979f",
    "two-tower-training.json": "fee070240cba9aa4",
    "search.json": "52d1a4ad415b7dfe",
    "evaluation.json": "7b6cb39f3ed6ff61",
}


def last_recall(training: TrainingRecord) -> float:
    return training.points[-1].recall_at_200_all or 0


def differences() -> dict[str, Difference]:
    """From the simple tower, in Recall@200 on `validation`."""
    results = Results.load(DATA / "results" / "multi-interest.json")
    [simple] = [row for row in results.comparisons or [] if row.model == "two-tower"]
    [window] = [row for row in simple.windows if row.window == "validation"]
    return {row.slice: row.recall_at_200 for row in window.slices}


def test_ac15_the_winner_is_used() -> None:
    config = two_tower.load_config(two_tower.CONFIG)
    assert config.points and config.full
    tuned = Trainings.load(DATA / "multi-interest-tuning.json").trainings
    assert sorted(row.points_per_reader or 0 for row in tuned) == config.points.grid
    best = max(tuned, key=last_recall)
    assert config.points.chosen == best.points_per_reader
    full = Trainings.load(DATA / "multi-interest-training.json").trainings
    assert {row.points_per_reader for row in full} == {best.points_per_reader}
    for row in [*tuned, *full]:
        assert (row.target_months, row.epochs) == (
            config.full.target_months,
            config.full.epochs,
        )


def test_ac18_the_choice_follows_the_rule() -> None:
    found = pipeline.MultiInterest.load(DATA / "multi-interest.json")
    measured = differences()
    won = pipeline.replaces(measured["all"], measured["demo"])
    assert found.chosen == ("multi-interest" if won else "two-tower")


@pytest.mark.parametrize("name", FILES)
def test_ac21_no_ids(name: str) -> None:
    text = (DATA / name).read_text(encoding="utf-8")
    for word in ("user_id", "work_id", "description", '"C"'):
        assert word not in text


@pytest.mark.parametrize("version", VERSIONS)
def test_ac21_committed_results(version: str) -> None:
    counted = Evaluation.load(DATA / "evaluation.json")
    results = Results.load(DATA / "results" / f"{version}.json")
    assert results.model == version
    for counts, found in zip(counted.windows, results.windows, strict=True):
        assert {row.slice: row.readers for row in found.slices} == {
            "all": counts.scored,
            "short_history": counts.short_history,
            "demo": counts.demo,
        }


@pytest.mark.parametrize("name", ["tuning", "training"])
def test_ac21_committed_trainings(name: str) -> None:
    report = Trainings.load(DATA / f"multi-interest-{name}.json")
    simple = Trainings.load(DATA / f"two-tower-{name}.json")
    # The same conditions as for the simple tower.
    assert report.settings == simple.settings
    assert report.seed == simple.seed
    assert (report.scored, report.scored_demo) == (simple.scored, simple.scored_demo)
    assert report.split_manifest_sha256 == simple.split_manifest_sha256
    assert report.embeddings_sha256 == simple.embeddings_sha256


def test_ac21_the_earlier_files_are_unchanged() -> None:
    for name, start in EARLIER.items():
        content = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest().startswith(start), name


@pytest.mark.live
@pytest.mark.parametrize("version", VERSIONS)
def test_ac24_the_logged_recall_again(tmp_path: Path, version: str) -> None:
    [logged] = [
        row.points[-1]
        for row in Trainings.load(DATA / "multi-interest-training.json").trainings
        if (row.window, row.tags_and_genres)
        == ("validation", version == "multi-interest")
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
@pytest.mark.parametrize("window", ["validation", "B"])
@pytest.mark.parametrize("version", VERSIONS)
def test_ac24_the_saved_models_load(tmp_path: Path, window: str, version: str) -> None:
    made = pipeline.check_model(INTERIM, window, version)
    folder = pipeline.model_folder(INTERIM, window, version)
    with evaluation.connect(tmp_path) as db:
        works, model = two_tower.load_model(db, window, INTERIM, folder)
    assert len(works) == made.books
    assert model.params.points == made.plan.model.points
    lengths = np.linalg.norm(model.book_vectors(), axis=1)
    assert lengths == pytest.approx(1, abs=1e-5)


def signed(value: float) -> str:
    sign = "" if abs(value) < 0.0005 else "+" if value > 0 else "−"
    return f"{sign}{abs(value):.3f}"


@pytest.mark.site
def test_ac26_page_shows_the_results() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    start = html.index('id="the-fifth-score')
    section = html[start : html.index("<h2", start)]

    def table(caption: str) -> str:
        start = section.index(caption)
        return section[start : section.index("</table>", start)]

    def check(difference: Difference, place: str) -> None:
        assert signed(difference.value) in place
        assert f"{signed(difference.low)} to {signed(difference.high)}" in place

    tuned = Trainings.load(DATA / "multi-interest-tuning.json").trainings
    place = table("How many points")
    for training in tuned:
        assert f"{last_recall(training):.3f}" in place

    both = table("One point against several in 2016")
    for name in ("two-tower", "multi-interest"):
        results = Results.load(DATA / "results" / f"{name}.json")
        for row in results.windows[1].slices:
            interval = row.metrics.recall_at_200
            assert f"{interval.value:.3f}" in both
            assert f"{interval.low:.3f}–{interval.high:.3f}" in both

    results = Results.load(DATA / "results" / "multi-interest.json")
    [simple] = [row for row in results.comparisons or [] if row.model == "two-tower"]
    for window, caption in zip(
        simple.windows,
        (
            "Several points minus one at the end of 2015",
            "Several points minus one in 2016",
        ),
        strict=True,
    ):
        for row in window.slices:
            check(row.recall_at_200, table(caption))

    untagged = Results.load(DATA / "results" / "multi-interest-without-tags.json")
    without = table("Several points, with and without tags and genres")
    for row in untagged.windows[1].slices:
        assert f"{row.metrics.recall_at_200.value:.3f}" in without

    found = pipeline.MultiInterest.load(DATA / "multi-interest.json")
    tastes = table("By breadth of taste")
    for third in found.tastes[1].thirds:
        assert signed(third.gain.value) in tastes
        assert f"{third.readers:,}" in tastes
    trained = Trainings.load(DATA / "multi-interest-training.json").trainings
    dollars = sum(row.dollars for row in [*tuned, *trained])
    assert f"${dollars:.2f}" in section
    assert "tags, genres, titles and descriptions" in section
    assert "late 2017" in section
    assert f'data-chosen="{found.chosen}"' in section

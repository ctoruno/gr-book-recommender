"""AC18, AC20 and AC22: the committed file, the real tables and the site page."""

import re
from datetime import date
from pathlib import Path

import evaluation
import numpy as np
import pytest
import two_tower as pipeline

from grbookrec.data.examples import Examples, load_reads
from grbookrec.data.windows import WINDOWS

ROOT = Path(__file__).parents[3]
REPORT = ROOT / "site" / "src" / "data" / "two-tower-sample.json"
PAGE = ROOT / "site" / "dist" / "docs" / "retrieval" / "index.html"
INTERIM = ROOT / "data" / "interim"


def test_ac18_committed_file() -> None:
    report = pipeline.Sample.load(REPORT)
    assert report.window == "validation"
    config = pipeline.load_config(pipeline.CONFIG)
    assert report.seed == config.seed
    assert report.settings == config.flat()
    assert report.settings["target_months"] == 6
    assert len(report.points) == 5
    text = REPORT.read_text(encoding="utf-8")
    for word in ("user_id", "work_id", "description", '"B"', '"C"'):
        assert word not in text
    # The only long texts are the checksum and the commit, never a reader's ID.
    assert len(re.findall(r"[0-9a-f]{32,}", text)) == 2


@pytest.mark.live
def test_ac20_real_examples(tmp_path: Path) -> None:
    report = pipeline.Sample.load(REPORT)
    training = pipeline.load_config(pipeline.CONFIG).training
    cutoff = WINDOWS["validation"].start
    with evaluation.connect(tmp_path) as db:
        db.execute(
            "create table catalog as from " + evaluation.catalog("validation", INTERIM)
        )
        reads = load_reads(db, "validation", INTERIM, pipeline.SAMPLE_USERS)
        [(works,)] = db.sql("select count(*) from catalog").fetchall()
    examples = Examples(
        reads, works, cutoff, training.target_months, training.short_share
    )
    assert len(examples.targets) == report.targets
    assert len(np.unique(reads.reader[examples.targets])) == report.readers
    assert examples.per_epoch == report.examples

    since = (date(2015, 5, 1) - date(1970, 1, 1)).days
    end = (cutoff - date(1970, 1, 1)).days
    assert since <= reads.day[examples.targets].min()
    assert reads.day.max() < end
    rng = np.random.default_rng(0)
    epoch = examples.epoch(rng)
    assert np.bincount(reads.reader[epoch]).max() == 20
    keys = reads.reader.astype(np.int64) * works + reads.place
    order = np.argsort(keys)
    # The number of books each reader read on each day.
    days = reads.reader.astype(np.int64) * 100_000 + reads.day + 50_000
    _, inverse, counts = np.unique(days, return_inverse=True, return_counts=True)
    checked = epoch[:100_000]
    assert counts[inverse[checked]].max() < 20
    for start in range(0, len(checked), 4096):
        targets = checked[start : start + 4096]
        batch = examples.batch(targets, rng)
        real = batch.weights > 0
        assert real.sum(axis=1).min() >= 3 and real.shape[1] == 50
        readers = np.broadcast_to(reads.reader[targets][:, None], real.shape)[real]
        wanted = readers.astype(np.int64) * works + batch.history[real]
        found = order[np.searchsorted(keys, wanted, sorter=order)]
        assert np.array_equal(keys[found], wanted)
        limits = np.broadcast_to(reads.day[targets][:, None], real.shape)[real]
        assert (reads.day[found] < limits).all()


@pytest.mark.site
def test_ac22_page_shows_the_learning_curve() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    start = html.index("The rehearsal, step by step")
    table = html[start : html.index("</table>", start)]
    for point in pipeline.Sample.load(REPORT).points:
        for shown in (
            f"{point.examples:,}",
            f"{point.loss:.2f}",
            f"{point.recall_at_200_all:.3f}",
            f"{point.recall_at_200_demo:.3f}",
        ):
            assert shown in table
    assert "rehearsal, not a result" in html
    # Rule 17: what isn't dated is disclosed next to the scores.
    after = html[start : html.index("Searching the map</h2>", start)]
    assert "tags, genres, titles and descriptions" in after
    assert "late 2017" in after

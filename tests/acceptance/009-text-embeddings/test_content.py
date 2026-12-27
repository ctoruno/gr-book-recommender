"""AC7-AC13: recommending the books that sound like a reader's own."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from shutil import copytree

import content as pipeline
import duckdb
import embed
import evaluation
import numpy as np
import popularity
import pytest
import split
from scipy.sparse import csr_matrix
from synthetic import planted_reads

from grbookrec.data import windows
from grbookrec.eval.results import Results
from grbookrec.models import content

Read = tuple[str, int, int, str]
READS = planted_reads()


def encode(texts: list[str]) -> np.ndarray:
    """Books of a group point roughly the same way. All share a common direction."""
    rows = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
        row = np.random.default_rng(seed).normal(scale=0.2, size=12)
        row[int(text.split()[1].rstrip(".")) // 100] += 1
        row[11] += 3
        rows.append(row / np.linalg.norm(row))
    return np.array(rows, dtype=np.float32)


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.interim = root / "interim"
        self.report = root / "content.json"

    def prepare(self, reads: Iterable[Read], *names: str) -> None:
        """Everything that comes before `content`."""
        clean = self.interim / "clean"
        clean.mkdir(parents=True, exist_ok=True)
        columns = ("user_id", "work_id", "rating", "event_date")
        source = self.root / "reads.json"
        lines = [json.dumps(dict(zip(columns, row, strict=True))) for row in reads]
        source.write_text("\n".join(lines))
        with duckdb.connect() as db:
            db.execute(f"""
                create table reads as
                select user_id, work_id::int as work_id, rating::tinyint as rating,
                    event_date::date as event_date, false as bulk_import,
                    year(event_date::date) as year
                from '{source.as_posix()}';
                copy reads to '{(clean / "reads").as_posix()}'
                (format parquet, partition_by (year), overwrite true);
                copy (
                    select distinct work_id, 'Book ' || work_id as title,
                        'A story.' as description
                    from reads
                ) to '{(clean / "works.parquet").as_posix()}';
            """)
        manifest = {"tables": [{"table": "reads", "rows": len(lines)}]}
        (clean / "manifest.json").write_text(json.dumps(manifest))
        names = names or ("B",)
        assert split.main(clean, self.interim / "split", self.root / "split.json") == 0
        assert evaluation.main(names, self.interim, self.root / "evaluation.json") == 0
        assert popularity.main(names, self.interim, self.root / "popularity.json") == 0
        assert embed.main(self.interim, lambda: encode) == 0

    def run(self, *names: str) -> int:
        return pipeline.main(names or ("B",), self.interim, self.report)

    def lists(self, profile: str = "full") -> dict[str, list[int]]:
        with duckdb.connect() as db:
            evaluation.open_window(db, "B", self.interim)
            pipeline.recommend(db, "B", profile, self.interim)
            rows = db.execute("""
                select user_id, list(work_id order by rank)
                from lists join readers using (reader) group by 1
            """).fetchall()
        return dict(rows)

    def files(self) -> dict[str, bytes]:
        paths = [*(self.interim / "results").rglob("*"), *self.root.glob("*.json")]
        return {str(path): path.read_bytes() for path in paths if path.is_file()}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """The planted graph after one run on both windows. Don't change it."""
    space = Workspace(tmp_path_factory.mktemp("content"))
    space.prepare(READS, "validation", "B")
    assert space.run("validation", "B") == 0
    return space


@pytest.fixture
def copied(prepared: Workspace, tmp_path: Path) -> Workspace:
    """A copy of `prepared` that a test may change."""
    copytree(prepared.root, tmp_path / "copy")
    return Workspace(tmp_path / "copy")


def test_ac7_similar_books_are_found(prepared: Workspace) -> None:
    for profile in ("full", "demo"):
        lists = prepared.lists(profile)
        assert len(lists) == 800
        own = [
            np.mean([work // 100 == int(user.split("-")[1]) for work in books[:10]])
            for user, books in lists.items()
        ]
        assert np.mean(own) >= 0.8


def test_ac8_vectors_by_hand() -> None:
    # The average is (1, 1). Without it, the books point right, up, left and down.
    vectors = np.array([[3, 1], [1, 2], [-1, 1], [1, 0]], dtype=np.float32)
    found = content.center(vectors)
    assert found == pytest.approx(np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]))
    # The first reader has the books right and up, the second only the one below.
    read = csr_matrix(
        (np.ones(3, dtype=np.float32), ([0, 0, 1], [0, 1, 3])), shape=(2, 4)
    )
    assert content.place(found, read) == pytest.approx(np.array([[0.5, 0.5], [0, -1]]))


def test_ac8_lists_by_hand(copied: Workspace) -> None:
    """Works out one reader's list again, book by book."""
    folder = copied.interim / "embeddings"
    works, vectors = (np.load(folder / f"{name}.npy") for name in ("works", "vectors"))
    moved = vectors - vectors.mean(axis=0)
    moved = {
        int(work): row / np.linalg.norm(row)
        for work, row in zip(works, moved, strict=True)
    }
    user = "group-2-007"
    mine = {work for name, work, _, day in READS if name == user and day < "2016"}
    average = sum(moved[work] for work in mine) / len(mine)
    score = {w: float(row @ average) for w, row in moved.items() if w not in mine}
    assert copied.lists()[user] == sorted(score, key=lambda work: (-score[work], work))


def test_ac9_equal_scores_are_ordered_by_work(copied: Workspace) -> None:
    folder = copied.interim / "embeddings"
    works = np.load(folder / "works.npy")
    # Every group has one vector, so all its books tie.
    np.save(folder / "vectors.npy", np.eye(5, dtype=np.float32)[works // 100])
    for books in copied.lists().values():
        for group in (1, 2, 3, 4):
            own = [work for work in books if work // 100 == group]
            assert own == sorted(own)


def test_ac9_a_reader_without_catalog_books_scores_zero(tmp_path: Path) -> None:
    space = Workspace(tmp_path)
    obscure = [("nobody", work, 5, "2015-02-02") for work in (901, 902, 903)]
    space.prepare([*READS, *obscure, ("nobody", 100, 5, "2016-02-02")])
    assert space.run() == 0
    assert "nobody" not in space.lists()
    with duckdb.connect() as db:
        rows = db.execute(f"""
            select recall_at_200, mrr
            from '{space.interim}/results/content/B-full.parquet'
            join '{space.interim}/evaluation/B/readers.parquet' using (reader)
            where user_id = 'nobody'
        """).fetchall()
    assert rows == [(0, 0)]


def test_ac10_the_future_changes_nothing(prepared: Workspace, tmp_path: Path) -> None:
    space = Workspace(tmp_path)
    changed = [
        (u, w, 1, "2016-11-30") if d > "2016" else (u, w, r, d) for u, w, r, d in READS
    ]
    # Work 999 enters the catalog in 2016, so it gets a vector, but not before C.
    changed += [(f"new-{n}", w, 5, "2016-01-01") for n in range(60) for w in (100, 999)]
    space.prepare(changed)
    assert 999 in np.load(space.interim / "embeddings" / "works.npy")
    assert space.lists() == prepared.lists()


def test_ac11_window_c_is_refused(
    copied: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    logged, before = windows.LOG.exists(), copied.files()
    assert copied.run("C") == 1
    assert "Window C" in capsys.readouterr().out
    assert copied.files() == before
    assert windows.LOG.exists() == logged


@pytest.mark.parametrize("problem", ["missing", "incomplete", "other data", "model"])
def test_ac12_unusable_embeddings_are_refused(
    copied: Workspace, capsys: pytest.CaptureFixture[str], problem: str
) -> None:
    folder = copied.interim / "embeddings"
    path = folder / "manifest.json"
    if problem == "missing":
        path.unlink()
    elif problem == "incomplete":
        for name in ("works", "vectors"):
            np.save(folder / f"{name}.npy", np.load(folder / f"{name}.npy")[1:])
    else:
        manifest = json.loads(path.read_text())
        if problem == "model":
            manifest["encoding"]["revision"] = "another"
        else:
            manifest["clean_manifest_sha256"] = "another"
        path.write_text(json.dumps(manifest))
    before = copied.files()
    assert copied.run() == 1
    assert "embed.py" in capsys.readouterr().out
    assert copied.files() == before


def test_ac13_a_rerun_gives_the_same_numbers(
    prepared: Workspace, copied: Workspace
) -> None:
    assert copied.run("validation", "B") == 0
    first, second = Results.load(prepared.report), Results.load(copied.report)
    assert first.windows == second.windows
    assert first.compared_with == second.compared_with
    assert first.compared_with and first.compared_with.model == "popularity"

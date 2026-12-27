"""AC1-AC6 and AC20: one vector for every catalog book, and no text encoded twice."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import duckdb
import embed
import numpy as np
import pytest

BOOKS: dict[int, tuple[str, str | None]] = {
    number: (f"Title {number}", f"About {number}.") for number in range(1, 11)
}


class Encoder:
    """Stands in for the real model. The vector depends only on the text."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.seen: list[str] = []
        self.fail_after = fail_after

    def __call__(self, texts: list[str]) -> np.ndarray:
        if self.fail_after is not None and len(self.seen) >= self.fail_after:
            raise OSError("The laptop went to sleep")
        self.seen += texts
        rows = [np.frombuffer(hashlib.sha256(t.encode()).digest(), "u1") for t in texts]
        vectors = np.array(rows, dtype=np.float32) - 128
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class Workspace:
    def __init__(self, interim: Path) -> None:
        self.interim = interim
        self.folder = interim / "embeddings"

    def write(
        self,
        books: dict[int, tuple[str, str | None]],
        catalogs: dict[str, list[int]] | None = None,
    ) -> None:
        """The clean works, and the catalog of each window. All books by default."""
        clean, split = self.interim / "clean", self.interim / "split"
        clean.mkdir(parents=True, exist_ok=True)
        with duckdb.connect() as db:
            db.execute("create table works (work_id int, title text, description text)")
            db.executemany(
                "insert into works values (?, ?, ?)",
                [(number, *texts) for number, texts in books.items()],
            )
            db.execute(f"copy works to '{(clean / 'works.parquet').as_posix()}'")
            for window in ("validation", "B", "C"):
                (split / window).mkdir(parents=True, exist_ok=True)
                kept = (catalogs or {}).get(window, list(books))
                db.execute(
                    f"""
                    copy (
                        select work_id, work_id in (select unnest($kept)) as in_catalog
                        from works
                    ) to '{(split / window / "works.parquet").as_posix()}'
                    """,
                    {"kept": kept},
                )
        content = json.dumps([books, catalogs])
        (clean / "manifest.json").write_text(content)
        made_from = hashlib.sha256((clean / "manifest.json").read_bytes()).hexdigest()
        (split / "manifest.json").write_text(
            json.dumps({"clean_manifest_sha256": made_from})
        )

    def run(self, encoder: Encoder) -> int:
        return embed.main(self.interim, lambda: encoder)

    def vectors(self) -> dict[int, list[float]]:
        works = np.load(self.folder / "works.npy")
        vectors = np.load(self.folder / "vectors.npy")
        assert len(set(works.tolist())) == len(works) == len(vectors)
        return dict(zip(works.tolist(), vectors.tolist(), strict=True))


@pytest.fixture
def space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    monkeypatch.setattr(embed, "PART", 3)
    return Workspace(tmp_path / "interim")


def test_ac1_a_rerun_encodes_nothing(space: Workspace) -> None:
    space.write(BOOKS)
    first = Encoder()
    assert space.run(first) == 0
    assert len(first.seen) == len(BOOKS)
    before = space.vectors()

    def unwanted() -> Encoder:
        raise AssertionError("The model was loaded for nothing")

    assert embed.main(space.interim, unwanted) == 0
    assert space.vectors() == before


def test_ac2_only_new_and_changed_texts_are_encoded(space: Workspace) -> None:
    space.write(BOOKS)
    assert space.run(Encoder()) == 0
    before = space.vectors()
    space.write({**BOOKS, 4: ("Title 4", "Rewritten."), 11: ("Title 11", None)})
    second = Encoder()
    assert space.run(second) == 0
    assert sorted(second.seen) == ["Title 11", "Title 4. Rewritten."]
    after = space.vectors()
    assert after.keys() == before.keys() | {11}
    assert [work for work in before if after[work] != before[work]] == [4]


def test_ac3_a_stopped_run_continues(
    space: Workspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    space.write(BOOKS)
    stopped = Encoder(fail_after=6)
    assert space.run(stopped) == 1
    assert "went to sleep" in capsys.readouterr().out
    assert not space.folder.exists()
    second = Encoder()
    assert space.run(second) == 0
    assert len(second.seen) == len(BOOKS) - 6
    assert not set(second.seen) & set(stopped.seen)
    whole = Workspace(tmp_path / "whole")
    whole.write(BOOKS)
    assert whole.run(Encoder()) == 0
    assert space.vectors() == whole.vectors()


def test_ac3_a_stopped_update_keeps_the_earlier_vectors(space: Workspace) -> None:
    space.write(BOOKS)
    assert space.run(Encoder()) == 0
    before = space.vectors()
    space.write({number: (title, "New.") for number, (title, _) in BOOKS.items()})
    assert space.run(Encoder(fail_after=3)) == 1
    assert space.vectors() == before


@pytest.mark.parametrize("key", ["model", "revision", "text", "max_tokens"])
@pytest.mark.parametrize("finished", [True, False])
def test_ac4_another_model_or_rule_starts_over(
    space: Workspace, monkeypatch: pytest.MonkeyPatch, key: str, finished: bool
) -> None:
    space.write(BOOKS)
    assert space.run(Encoder(None if finished else 6)) == (0 if finished else 1)
    monkeypatch.setitem(embed.ENCODING, key, "another")
    second = Encoder()
    assert space.run(second) == 0
    assert len(second.seen) == len(BOOKS)


def test_ac5_a_book_without_a_description_uses_its_title(space: Workspace) -> None:
    space.write({1: ("Alone", None), 2: ("Blank", "  "), 3: ("Both", "A story.")})
    encoder = Encoder()
    assert space.run(encoder) == 0
    assert sorted(encoder.seen) == ["Alone", "Blank", "Both. A story."]
    assert space.vectors().keys() == {1, 2, 3}


def test_ac6_every_catalog_book_has_one_vector(space: Workspace) -> None:
    twins = {20: ("Twin", "Same."), 21: ("Twin", "Same.")}
    space.write(
        {**BOOKS, **twins}, {"validation": [1, 2], "B": [2, 3, 20], "C": [3, 4, 21]}
    )
    encoder = Encoder()
    assert space.run(encoder) == 0
    vectors = space.vectors()
    assert list(vectors) == [1, 2, 3, 4, 20, 21]
    assert vectors[20] == vectors[21]
    assert encoder.seen.count("Twin. Same.") == 1
    lengths = np.linalg.norm(np.array(list(vectors.values())), axis=1)
    assert lengths == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("bad", [np.nan, 5.0])
def test_ac6_a_bad_vector_is_refused(
    space: Workspace, capsys: pytest.CaptureFixture[str], bad: float
) -> None:
    space.write(BOOKS)

    def encode(texts: list[str]) -> np.ndarray:
        return np.full((len(texts), 4), bad, dtype=np.float32)

    assert embed.main(space.interim, lambda: encode) == 1
    assert "FAILED" in capsys.readouterr().out
    assert not space.folder.exists()


def test_outdated_split_tables_are_refused(
    space: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    space.write(BOOKS)
    (space.interim / "clean" / "manifest.json").write_text("{}")
    assert space.run(Encoder()) == 1
    assert "split.py" in capsys.readouterr().out


def test_telemetry_is_off() -> None:
    code = "import embed, os; print(os.environ['HF_HUB_DISABLE_TELEMETRY'])"
    found = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(embed.__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    )
    assert found.stdout.strip() == "1"


def test_ac20_measure_by_hand(
    space: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(embed.ENCODING, "max_tokens", 4)
    # As words: 1, 2, 4, 5 and 10, so the last two lose 1 and 6 of their words.
    texts = {1: "a", 2: "a b", 3: "a b c d", 4: "a b c d e", 5: "a b c d e f g h i j"}
    space.write({number: (text, None) for number, text in texts.items()})
    report = tmp_path / "embeddings.json"

    def count(texts: list[str]) -> list[int]:
        return [len(text.split()) for text in texts]

    assert embed.measure(space.interim, report, count) == 0
    found = json.loads(report.read_text())
    assert found["encoding"] == embed.ENCODING
    assert found["texts"] == {
        "works": 5,
        "median_tokens": 4,
        "median_words": 4,
        "works_cut": 2,
        "share_of_works_cut": 0.4,
        "median_share_lost": 0.4,
        "share_of_works_losing_half": 0.2,
        "share_of_all_tokens_lost": round(7 / 22, 6),
    }
    assert not space.folder.exists()

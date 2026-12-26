"""AC11: the synthetic book graph."""

from pathlib import Path

import synthetic


def written(folder: Path, seed: int) -> dict[str, bytes]:
    synthetic.write_graph(synthetic.make_graph(seed), folder)
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def test_ac11_same_seed_same_files(tmp_path: Path) -> None:
    first = written(tmp_path / "first", 1)
    assert len(first) == 6
    assert written(tmp_path / "again", 1) == first
    other = written(tmp_path / "other", 2)
    assert all(other[name] != first[name] for name in first)


def test_graph_has_what_later_features_need() -> None:
    graph = synthetic.make_graph()
    books = graph[synthetic.BOOKS]
    interactions = graph[synthetic.INTERACTIONS]
    works = [book["work_id"] for book in books if book["work_id"]]
    assert len(books) > len(set(works)) > 100, "Some works need several editions"
    assert len({row["user_id"] for row in interactions}) >= 200
    pairs = [(row["user_id"], row["book_id"]) for row in interactions]
    assert len(pairs) == len(set(pairs))
    for field in ("language_code", "description", "series"):
        assert {bool(book[field]) for book in books} == {True, False}, field

"""Everything the two-tower needs before its full training, on a planted graph."""

import hashlib
import json
from collections.abc import Collection, Iterable
from pathlib import Path

import duckdb
import embed
import evaluation
import numpy as np
import split

Read = tuple[str, int, int, str]
CONFIG = """
seed = 42
[model]
tags_and_genres = true
id_dropout = 0.2
dropout = 0.1
temperature = 0.05
[training]
target_months = 6
short_share = 0.4
batch_size = 512
learning_rate = 0.001
epochs = 1
[grid]
target_months = [3, 6]
epochs = [1, 2]
[full]
target_months = 6
epochs = 2
"""


def encode(texts: list[str]) -> np.ndarray:
    """Made-up vectors that say nothing about the group."""
    rows = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
        row = np.random.default_rng(seed).normal(size=12)
        rows.append(row / np.linalg.norm(row))
    return np.array(rows, dtype=np.float32)


def write_works(db: duckdb.DuckDBPyConnection, path: Path, source: str) -> None:
    """Describe the works in `source`. Every tenth has only a title and a text."""
    db.execute(f"""
        copy (
            select work_id, 'Book ' || work_id as title, 'A story.' as description,
                work_id % 10 = 0 as bare,
                case when bare then [] else
                    [{{'author_id': 50 + work_id % 7, 'name': 'Someone'}}] end
                    as authors,
                case when not bare then 100 + work_id end as num_pages,
                case when not bare then 1700 + work_id end as publication_year,
                case when bare then [] else
                    [{{'name': 'fiction', 'share': 0.75::double}},
                     {{'name': 'poetry', 'share': 0.25::double}}] end as genres,
                case when bare then [] else
                    [{{'name': 'tag-' || work_id % 5, 'share': 1::double}}] end as tags
            from (select distinct work_id from {source}) order by work_id
        ) to '{path.as_posix()}'
    """)


def build(
    root: Path, reads: Iterable[Read], imported: Collection[tuple[str, int]] = ()
) -> Path:
    """Run every step up to the embeddings. Return the `interim` folder.

    `imported` are the users and works of the reads that came from a bulk import.
    """
    interim = root / "interim"
    clean = interim / "clean"
    clean.mkdir(parents=True)
    source = root / "reads.json"
    columns = ("user_id", "work_id", "rating", "event_date", "bulk_import")
    lines = [
        json.dumps(dict(zip(columns, (*row, row[:2] in imported), strict=True)))
        for row in reads
    ]
    source.write_text("\n".join(lines))
    with duckdb.connect() as db:
        db.execute(f"""
            create table reads as
            select user_id, work_id::int as work_id, rating::tinyint as rating,
                event_date::date as event_date, bulk_import,
                year(event_date::date) as year
            from '{source.as_posix()}';
            copy reads to '{(clean / "reads").as_posix()}'
            (format parquet, partition_by (year), overwrite true);
        """)
        write_works(db, clean / "works.parquet", "reads")
    manifest = {"tables": [{"table": "reads", "rows": len(lines)}]}
    (clean / "manifest.json").write_text(json.dumps(manifest))
    assert split.main(clean, interim / "split", root / "split.json") == 0
    report = root / "evaluation.json"
    assert evaluation.main(("validation", "B"), interim, report) == 0
    assert embed.main(interim, lambda: encode) == 0
    return interim

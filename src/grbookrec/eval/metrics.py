"""Score ranked lists against the books that readers went on to read.

Tables are named by the caller, and have these columns:

- lists: reader, work_id, rank (from 1 to at most 200)
- readers: reader
- targets: reader, work_id, grade, popularity_group
- profile: reader, work_id (what the model was told about each reader)
- catalog: work_id
"""

import duckdb

DEPTH = 200
RECALL_AT = (10, 50, 100, 200)
NDCG_AT = 10
COVERAGE_AT = (10, 200)
# The fewest ratings a book has at the cutoff in each popularity group.
GROUPS = {50: "50–199", 200: "200–999", 1_000: "1,000–9,999", 10_000: "10,000 or more"}


def check_lists(
    db: duckdb.DuckDBPyConnection,
    *,
    lists: str,
    readers: str,
    catalog: str,
    profile: str,
) -> None:
    """Raise if any list couldn't have been shown to its reader."""

    def repeated(column: str) -> str:
        return f"from {lists} group by reader, {column} having count(*) > 1"

    problems = {
        f"a rank outside 1-{DEPTH}": (
            f"from {lists} where rank is null or rank not between 1 and {DEPTH}"
        ),
        "an unknown reader": f"from {lists} anti join {readers} using (reader)",
        "a book outside the catalog": (
            f"from {lists} anti join {catalog} using (work_id)"
        ),
        "a book already in the reader's profile": (
            f"from {lists} semi join {profile} using (reader, work_id)"
        ),
        "the same book twice": repeated("work_id"),
        "the same rank twice": repeated("rank"),
    }
    for problem, rows in problems.items():
        found = db.execute(f"select reader {rows} limit 1").fetchone()
        if found:
            raise ValueError(f"The list of reader {found[0]} has {problem}")


def score_readers(
    db: duckdb.DuckDBPyConnection, *, lists: str, readers: str, targets: str
) -> duckdb.DuckDBPyRelation:
    """One row of scores per reader, in order. A reader with no hit scores 0.

    `group_50` and its siblings are Recall@200 on one popularity group. They are null
    for a reader who read nothing in that group.
    """
    recalls = ", ".join(
        f"count(*) filter (rank <= {k}) / count(*) as recall_at_{k}" for k in RECALL_AT
    )
    groups = ", ".join(
        f"count(*) filter (rank <= {DEPTH} and popularity_group = {least})"
        f" / nullif(count(*) filter (popularity_group = {least}), 0) as group_{least}"
        for least in GROUPS
    )
    # `best` is where the book would be in a perfect list. The sums have an order,
    # because adding fractions in another order can change the last digit.
    return db.sql(f"""
        select reader, {recalls},
            coalesce(
                sum(gain / log2(rank + 1) order by rank) filter (rank <= {NDCG_AT}), 0
            ) / sum(gain / log2(best + 1) order by best) filter (best <= {NDCG_AT})
                as ndcg_at_{NDCG_AT},
            coalesce(1 / min(rank), 0) as mrr,
            {groups}
        from (
            select reader, popularity_group, rank, 2 ** grade - 1 as gain,
                row_number() over (
                    partition by reader order by grade desc, work_id
                ) as best
            from {targets} semi join {readers} using (reader)
            left join {lists} using (reader, work_id)
        )
        group by reader order by reader
    """)


def coverage(
    db: duckdb.DuckDBPyConnection, k: int, *, lists: str, catalog: str
) -> float:
    """The share of the catalog that is in at least one reader's top k."""
    [(share,)] = db.execute(f"""
        select (select count(distinct work_id) from {lists} where rank <= {k})
            / (select count(*) from {catalog})
    """).fetchall()
    return share

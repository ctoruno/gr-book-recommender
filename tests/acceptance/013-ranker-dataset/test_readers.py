"""AC1-AC4: who is drawn, and with which history."""

from typing import Any

import pytest


def test_ac1_the_parts_have_their_size_and_share_nobody(made: Any) -> None:
    sizes = made.rows("""
        select part, count(distinct reader) from {drawn} group by 1 order by 1
    """)
    assert sizes == [("training", 401), ("tuning", 400)]
    assert made.rows("select count(distinct reader) from {drawn}") == [(801,)]


def test_ac1_too_few_readers(copied: Any, capsys: pytest.CaptureFixture[str]) -> None:
    text = copied.config.read_text().replace("= 400", "= 401")
    copied.config.write_text(text)
    before = copied.kept()
    assert copied.run() == 1
    assert "801" in capsys.readouterr().out
    assert copied.kept() == before


@pytest.mark.parametrize("share", [0, 0.25, 0.4])
def test_ac2_the_share_of_short_histories(copied: Any, share: float) -> None:
    copied.configure(share=share)
    assert copied.run() == 0
    rows = copied.rows("""
        select count(*), count(distinct reader), count(*) filter (profile = 'demo')
        from {drawn} where part = 'training'
    """)
    [(rows, readers, short)] = rows
    assert rows == readers == 401
    assert abs(short - share * 401) <= 1


def test_ac2_too_few_favorites(copied: Any, capsys: pytest.CaptureFixture[str]) -> None:
    """Everyone can't have a short history if someone has no favorites."""
    text = copied.config.read_text().replace("= 401", "= 800").replace("= 400", "= 1")
    copied.config.write_text(text.replace("0.4", "1"))
    before = copied.kept()
    assert copied.run() == 1
    assert copied.kept() == before
    assert capsys.readouterr().out.startswith("FAILED")


def test_ac3_short_histories_are_the_drawn_favorites(made: Any) -> None:
    """The favorites of a reader are never in their list, and other books they had
    read are. So the retriever saw those favorites, and only those."""
    missing = made.rows("""
        select count(*) from {drawn} as drawn
        where profile = 'demo' and reader not in (select reader from {demo})
    """)
    assert missing == [(0,)]
    sizes = made.rows("""
        select min(books), max(books) from (
            select count(*) as books from {demo}
            join {drawn} using (reader) where profile = 'demo' group by reader
        )
    """)
    assert sizes == [(5, 7)]
    shown = made.rows("""
        select count(*) from {tuning_with_tags} semi join {demo} using (reader, work_id)
        where profile = 'demo'
    """)
    assert shown == [(0,)]
    hidden = made.rows("""
        select count(*) from {tuning_with_tags} where profile = 'demo' and already_read
    """)
    assert hidden > [(0,)]


@pytest.mark.parametrize("version", ["with_tags", "without_tags"])
def test_ac4_training_readers_have_a_hit(made: Any, version: str) -> None:
    [(fewest, kept)] = made.rows(f"""
        select min(hits), count(*) from (
            select count(*) filter (grade > 0) as hits
            from {{training_{version}}} group by reader
        )
    """)
    assert fewest > 0
    # Otherwise nobody was left out, and this proves nothing.
    assert 0 < kept < 401


def test_ac4_tuning_keeps_everyone(made: Any) -> None:
    [(without_hit,)] = made.rows("""
        select count(*) from (
            select reader, profile from {tuning_with_tags}
            group by all having max(grade) = 0
        )
    """)
    assert without_hit > 0
    # The one without a catalog book has no favorites either, and no list.
    rows = made.rows("""
        select part, profile, (select count(*) from {tuning_with_tags} as lists
            where lists.reader = people.reader)
        from {people} as people join {drawn} using (reader) where user_id = 'nobody'
    """)
    assert rows == [("tuning", "full", 0)]
    profiles = made.rows("""
        select profile, count(*) from {drawn} where part = 'tuning' group by 1
        order by 1
    """)
    assert profiles == [("demo", 399), ("full", 400)]

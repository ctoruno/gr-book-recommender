"""The files the site reads. They hold averages and counts, never a reader or a book."""

from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Window C is missing on purpose. Feature 017 reports it.
WindowName = Literal["validation", "B"]
Share = Annotated[float, Field(ge=0, le=1)]
Change = Annotated[float, Field(ge=-1, le=1)]
Count = Annotated[int, Field(ge=0)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = self.model_dump_json(indent=2, exclude_none=True) + "\n"
        # Written beside the old file first, so that a failure can't leave half of it.
        new = path.with_name(f"{path.name}.new")
        try:
            new.write_text(text, encoding="utf-8", newline="\n")
            new.replace(path)
        finally:
            new.unlink(missing_ok=True)


class GroupCounts(Record):
    group: str
    works: Count
    books_to_predict: Count


class WindowCounts(Record):
    window: WindowName
    readers: Count
    too_few_reads: Count
    nothing_to_predict: Count
    scored: Count
    short_history: Count
    demo: Count
    books_to_predict: Count
    share_in_catalog: Share
    popularity_groups: list[GroupCounts]

    @model_validator(mode="after")
    def adds_up(self) -> Self:
        if self.readers != self.too_few_reads + self.nothing_to_predict + self.scored:
            raise ValueError("The readers left out and scored don't add up")
        return self


class Evaluation(Record):
    """Who and what is scored in each window."""

    seed: int
    windows: list[WindowCounts]


class Interval(Record):
    value: Share
    low: Share
    high: Share

    @model_validator(mode="after")
    def in_order(self) -> Self:
        if self.low > self.high:
            raise ValueError("The interval ends before it starts")
        return self


class Metrics(Record):
    recall_at_10: Interval
    recall_at_50: Interval
    recall_at_100: Interval
    recall_at_200: Interval
    ndcg_at_10: Interval
    mrr: Interval


class SliceResults(Record):
    slice: Literal["all", "short_history", "demo"]
    readers: Count
    metrics: Metrics
    coverage_at_10: Share
    coverage_at_200: Share


class GroupResults(Record):
    group: str
    readers: Count
    recall_at_200: Interval


class WindowResults(Record):
    window: WindowName
    slices: list[SliceResults]
    popularity_groups: list[GroupResults]


class Difference(Record):
    """One model minus another, over the same readers."""

    value: Change
    low: Change
    high: Change

    @model_validator(mode="after")
    def in_order(self) -> Self:
        if self.low > self.high:
            raise ValueError("The interval ends before it starts")
        return self


class SliceDifferences(Record):
    slice: Literal["all", "short_history", "demo"]
    recall_at_10: Difference
    recall_at_200: Difference
    ndcg_at_10: Difference
    mrr: Difference


class GroupDifferences(Record):
    group: str
    recall_at_200: Difference


class WindowDifferences(Record):
    window: WindowName
    slices: list[SliceDifferences]
    popularity_groups: list[GroupDifferences]


class Comparison(Record):
    """This model minus an earlier one."""

    model: str
    windows: list[WindowDifferences]


class Results(Record):
    """How one model did."""

    model: str
    git_commit: str
    uncommitted_changes: bool
    seed: int
    settings: dict[str, Any]
    windows: list[WindowResults]
    compared_with: Comparison | None = None
    # Used instead when there is more than one.
    comparisons: list[Comparison] | None = None

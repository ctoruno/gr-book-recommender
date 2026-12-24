"""The raw dataset files the project uses, and what each must contain."""

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RawFile:
    """A decompressed JSON file. The dataset host has it as `<name>.gz`."""

    name: str
    size: int
    sha256: str


# Computed on 2026-12-23 from files that match the official archives.
FILES = [
    RawFile(
        "goodreads_books.json",
        9_202_235_168,
        "508fd389ad0bc53411e6bf8d189f6f8b4a7064c9d9ccfa7f42b30a09e1626d58",
    ),
    RawFile(
        "goodreads_book_authors.json",
        105_936_030,
        "1a5b224279f773026d7cdba6d758105fa4484c5607fe63ffa0540c52e1f7b600",
    ),
    RawFile(
        "goodreads_book_works.json",
        731_417_762,
        "1e0e7ec22c533921e9eb79b3da8bff215b2810a690ff51b5f0c5684aefd53b85",
    ),
    RawFile(
        "goodreads_book_series.json",
        111_053_828,
        "889ad3d30e05b9ce1b5ab86f4ae10ef4799a25835c0e64dc3964c2b27613e3b7",
    ),
    RawFile(
        "goodreads_book_genres_initial.json",
        199_903_667,
        "4f32c5bbec5daa66115db1526266559f889fd913934cfdc7da50a64944a5f623",
    ),
    RawFile(
        "goodreads_interactions_dedup.json",
        77_644_530_764,
        "a04e459bfe0c885e676a1f111459206f5964d4faf4542b090e0919c7718aa187",
    ),
]


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

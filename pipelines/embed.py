"""Turn the title and description of every catalog book into a vector, once.

Saves the vectors in data/interim/embeddings/. A rerun encodes only new or changed
texts, and a run that was stopped continues where it was.
Run with `uv run python pipelines/embed.py`, after pipelines/split.py. With `--measure`,
it reports how much of the texts the model leaves unread instead.
"""

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from hashlib import sha256 as hash_text
from pathlib import Path
from typing import Any

# Hugging Face reports how its libraries are used, unless this is set before they are
# imported.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import duckdb
import numpy as np
from ingest import git, replace, write_json

from grbookrec.config import Settings
from grbookrec.data.raw import sha256
from grbookrec.data.windows import WINDOWS

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "site" / "src" / "data" / "embeddings.json"

# What decides the vector of a text. If any of it changes, everything is encoded again.
ENCODING: dict[str, Any] = {
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "text": "title. description",
    "max_tokens": 256,
}
PART = 5_000  # How many texts are encoded before they are saved.

Encode = Callable[[list[str]], np.ndarray]


def open_model() -> Any:
    """The real model, on the CPU. The first time, it is downloaded."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        ENCODING["model"], revision=ENCODING["revision"], device="cpu"
    )
    model.max_seq_length = ENCODING["max_tokens"]
    return model


def load_model() -> Encode:
    model = open_model()

    def encode(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, normalize_embeddings=True))

    return encode


def count_tokens(texts: list[str]) -> list[int]:
    """How many tokens each whole text has, with the two that mark its ends."""
    return [len(ids) for ids in open_model().tokenizer(texts)["input_ids"]]


def read_texts(interim: Path) -> list[tuple[int, str]]:
    """The text of each work that is in the catalog of any window, by work ID."""
    clean, split = interim / "clean", interim / "split"
    made_from = None
    if (split / "manifest.json").exists():
        manifest = json.loads((split / "manifest.json").read_text(encoding="utf-8"))
        made_from = manifest["clean_manifest_sha256"]
    if made_from != sha256(clean / "manifest.json"):
        raise ValueError(
            "The split tables are missing or were made from other clean tables. "
            "Run pipelines/split.py."
        )
    catalogs = [(split / name / "works.parquet").as_posix() for name in WINDOWS]
    with duckdb.connect() as db:
        rows = db.execute(f"""
            select work_id,
                title || coalesce('. ' || nullif(trim(description), ''), '')
            from '{(clean / "works.parquet").as_posix()}'
            semi join (from read_parquet({catalogs}) where in_catalog) using (work_id)
            order by work_id
        """).fetchall()
    if any(text is None for _, text in rows):
        raise ValueError("A catalog book has no title")
    return rows


def load_finished(folder: Path, parts: Path) -> dict[str, np.ndarray]:
    """The vectors that were saved before, by the checksum of their text."""
    found: dict[str, np.ndarray] = {}
    if (folder / "manifest.json").exists():
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if manifest["encoding"] == ENCODING:
            checksums = np.load(folder / "checksums.npy").tolist()
            found |= zip(checksums, np.load(folder / "vectors.npy"), strict=True)
    described = parts / "encoding.json"
    if described.exists():
        if json.loads(described.read_text(encoding="utf-8")) == ENCODING:
            for path in parts.glob("*.npz"):
                with np.load(path) as part:
                    checksums = part["checksums"].tolist()
                    found |= zip(checksums, part["vectors"], strict=True)
        else:
            shutil.rmtree(parts)
    return found


def encode_missing(
    missing: dict[str, str], parts: Path, load: Callable[[], Encode]
) -> dict[str, np.ndarray]:
    """Encode texts, given by their checksums, and save every part when it is done."""
    parts.mkdir(exist_ok=True)
    write_json(parts / "encoding.json", ENCODING)
    encode, start = load(), time.perf_counter()
    checksums, found = list(missing), {}
    for first in range(0, len(checksums), PART):
        names = checksums[first : first + PART]
        vectors = encode([missing[name] for name in names])
        # Not a number is never close to 1, so this finds missing values too.
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError("The model gave a vector whose length isn't 1")
        # Named after its first text. Renamed when complete, so a part is never half.
        new = parts / "part.tmp"
        with new.open("wb") as file:
            np.savez(file, checksums=np.array(names), vectors=vectors)
        new.replace(parts / f"{names[0]}.npz")
        found |= zip(names, vectors, strict=True)
        minutes = (time.perf_counter() - start) / 60
        print(f"{len(found):,} of {len(missing):,} in {minutes:.1f} min", flush=True)
    return found


def main(interim: Path | None = None, load: Callable[[], Encode] = load_model) -> int:
    """Encode what is missing, then swap in the complete table. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    folder = interim / "embeddings"
    parts, new = (folder.with_name(f"embeddings.{end}") for end in ("parts", "new"))
    shutil.rmtree(new, ignore_errors=True)
    try:
        texts = read_texts(interim)
        checksums = [hash_text(text.encode()).hexdigest() for _, text in texts]
        found = load_finished(folder, parts)
        missing = {
            checksum: text
            for checksum, (_, text) in zip(checksums, texts, strict=True)
            if checksum not in found
        }
        print(f"{len(texts):,} books, {len(missing):,} texts to encode", flush=True)
        if missing:
            found |= encode_missing(missing, parts, load)
        new.mkdir()
        np.save(new / "works.npy", np.array([work for work, _ in texts]))
        np.save(new / "checksums.npy", np.array(checksums))
        np.save(new / "vectors.npy", np.stack([found[name] for name in checksums]))
        manifest = {
            "clean_manifest_sha256": sha256(interim / "clean" / "manifest.json"),
            "git_commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain")),
            "encoding": ENCODING,
            "works": len(texts),
        }
        write_json(new / "manifest.json", manifest)
        replace(folder, new)
        shutil.rmtree(parts, ignore_errors=True)
    except (ValueError, OSError, duckdb.Error) as error:
        shutil.rmtree(new, ignore_errors=True)
        print(f"FAILED: {error}\nThe earlier vectors, if any, were not changed.")
        return 1
    print(f"Wrote {folder}")
    return 0


def measure(
    interim: Path | None = None,
    report: Path = REPORT,
    count: Callable[[list[str]], list[int]] = count_tokens,
) -> int:
    """Report how long the texts are, and how much is cut. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    try:
        texts = [text for _, text in read_texts(interim)]
        tokens = np.array(count(texts))
    except (ValueError, OSError, duckdb.Error) as error:
        print(f"FAILED: {error}\nThe earlier report, if any, was not changed.")
        return 1
    lost = np.maximum(tokens - ENCODING["max_tokens"], 0)
    cut, shares = lost > 0, lost / tokens
    found = {
        "works": len(texts),
        "median_tokens": int(np.median(tokens)),
        "median_words": int(np.median([len(text.split()) for text in texts])),
        "works_cut": int(cut.sum()),
        "share_of_works_cut": round(float(cut.mean()), 6),
        "median_share_lost": round(float(np.median(shares[cut])), 6),
        "share_of_works_losing_half": round(float((shares >= 0.5).mean()), 6),
        "share_of_all_tokens_lost": round(float(lost.sum() / tokens.sum()), 6),
    }
    write_json(report, {"encoding": ENCODING, "texts": found})
    print(f"Wrote {report}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", help="measure the texts")
    sys.exit(measure() if parser.parse_args().measure else main())

"""Check the raw dataset files, and download the ones that are missing.

Never changes a file that exists. Run with `uv run python pipelines/download.py`.
"""

import gzip
import shutil
import sys
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from grbookrec.config import Settings
from grbookrec.data.raw import FILES, RawFile, sha256

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/"
TIMEOUT_SECONDS = 60


def matches(path: Path, file: RawFile) -> bool:
    return path.stat().st_size == file.size and sha256(path) == file.sha256


def ensure(file: RawFile, raw_dir: Path, base_url: str) -> str:
    """Check one file, downloading it first if it is missing. Return the result."""
    path = raw_dir / file.name
    if path.exists():
        if matches(path, file):
            return "ok"
        return "FAILED: not the expected content. The file was left as it is"

    part = path.with_name(f"{file.name}.part")
    try:
        with (
            urlopen(f"{base_url}{file.name}.gz", timeout=TIMEOUT_SECONDS) as response,
            gzip.open(response) as content,
            part.open("wb") as output,
        ):
            shutil.copyfileobj(content, output, 1 << 20)
        if not matches(part, file):
            return "FAILED: the download is not the expected content"
        part.rename(path)
    except (OSError, EOFError, HTTPException, zlib.error) as error:
        return f"FAILED: download stopped ({type(error).__name__}). Run this again"
    finally:
        part.unlink(missing_ok=True)
    return "ok"


def main(
    files: Sequence[RawFile] = FILES,
    raw_dir: Path | None = None,
    base_url: str = BASE_URL,
) -> int:
    """Check or fetch every file, print one line for each, and return the exit code."""
    raw_dir = raw_dir or Settings().data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    with ThreadPoolExecutor(max_workers=4) as pool:
        run = partial(ensure, raw_dir=raw_dir, base_url=base_url)
        for file, result in zip(files, pool.map(run, files), strict=True):
            failed = failed or result != "ok"
            print(f"{file.name}: {result}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

"""Check that each outside system is reachable. Starts no Modal job.

Run with `uv run python pipelines/doctor.py`.
"""

import sys
from collections.abc import Callable, Mapping
from http.client import HTTPMessage
from typing import IO
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import modal
from modal.exception import AuthError

DATASET_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/"
    "goodreads_books.json.gz"
)
OPEN_LIBRARY_URL = "https://openlibrary.org/data/ol_dump_editions_latest.txt.gz"
TIMEOUT_SECONDS = 30


class CheckFailed(Exception):
    """A failed check, with a message that is safe to print."""


class HeadRedirectHandler(HTTPRedirectHandler):
    """Keep HEAD across redirects. Python 3.12 would switch to GET."""

    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.method = req.get_method()
        return redirected


def check_modal() -> None:
    try:
        modal.Client.from_env().hello()
    except AuthError as error:
        raise CheckFailed("no valid Modal token. Run `uv run modal setup`") from error


def check_url(url: str) -> None:
    host = urlsplit(url).netloc
    request = Request(url, method="HEAD")
    try:
        build_opener(HeadRedirectHandler).open(request, timeout=TIMEOUT_SECONDS).close()
    except HTTPError as error:
        raise CheckFailed(f"{host} answered with status {error.code}") from error
    except (URLError, TimeoutError) as error:
        raise CheckFailed(f"{host} is unreachable") from error


CHECKS: dict[str, Callable[[], None]] = {
    "Modal": check_modal,
    "Dataset host": lambda: check_url(DATASET_URL),
    "Open Library": lambda: check_url(OPEN_LIBRARY_URL),
}


def main(checks: Mapping[str, Callable[[], None]] = CHECKS) -> int:
    """Run every check, print one line for each, and return the exit code."""
    failed = False
    for name, check in checks.items():
        try:
            check()
        except CheckFailed as error:
            result = f"FAILED: {error}"
        except Exception as error:
            # Print only the type: the text could hold a token.
            result = f"FAILED: {type(error).__name__}"
        else:
            result = "ok"
        failed = failed or result != "ok"
        print(f"{name}: {result}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

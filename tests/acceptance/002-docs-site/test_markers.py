"""AC9: site tests need a build, so they are opt-in."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[3]


def collect(*args: str) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_ac9_site_tests_are_opt_in() -> None:
    site, default = "test_ac2_no_broken_links", "test_ac3_link_check"
    default_run, site_run = collect(), collect("-m", "site")
    assert default in default_run and site not in default_run
    assert site in site_run and default not in site_run

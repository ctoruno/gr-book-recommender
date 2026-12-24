"""AC1-AC4: settings. Each test runs in an empty folder, away from the real .env."""

import shutil
from pathlib import Path

import pytest

from grbookrec.config import Settings

ROOT = Path(__file__).parents[3]


@pytest.fixture(autouse=True)
def empty_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GRBOOKREC_DATA_DIR", raising=False)


def test_ac1_defaults() -> None:
    assert Settings().data_dir == Path("./data")


def test_ac2_blank_env_file_counts_as_unset() -> None:
    shutil.copy(ROOT / ".env.example", ".env")
    assert "GRBOOKREC_DATA_DIR=\n" in Path(".env").read_text(encoding="utf-8")
    assert Settings().data_dir == Path("./data")


def test_ac3_environment_wins_over_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text("GRBOOKREC_DATA_DIR=from-file\n", encoding="utf-8")
    assert Settings().data_dir == Path("from-file")
    monkeypatch.setenv("GRBOOKREC_DATA_DIR", "from-environment")
    assert Settings().data_dir == Path("from-environment")


def test_ac4_other_names_in_env_file_are_ignored() -> None:
    Path(".env").write_text("MODAL_TOKEN_ID=made-up\n", encoding="utf-8")
    assert Settings().data_dir == Path("./data")

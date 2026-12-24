"""AC12, AC15 and AC16: names and ignore rules in the repository."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]
DOCS = ["AGENTS.md", "docs/roadmap.md", "docs/technical-plan.md"]


@pytest.mark.parametrize("name", DOCS)
def test_ac12_no_uat(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert not re.search(r"\buat\b", text, re.IGNORECASE)


@pytest.mark.parametrize("name", [*DOCS, ".env.example"])
def test_ac15_no_weights_and_biases(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert not re.search(r"w&b|wandb|weights & biases", text, re.IGNORECASE)


@pytest.mark.parametrize("path", ["mlflow.db", "mlruns/x", "mlartifacts/x"])
def test_ac16_mlflow_files_are_ignored(path: str) -> None:
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, check=False)
    assert result.returncode == 0

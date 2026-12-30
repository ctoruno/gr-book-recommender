"""Keep a record of every training run in MLflow, in a database on this laptop."""

import os
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

# MLflow reports how it is used, unless this is set before it is imported.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

import mlflow

DATABASE = Path(__file__).parents[2] / "mlflow.db"


def check(database: Path = DATABASE) -> None:
    """Raise if the database can't be opened, so nobody trains for nothing."""
    try:
        with closing(sqlite3.connect(database)) as db:
            db.execute("pragma user_version")
    except sqlite3.Error as error:
        raise ValueError(f"MLflow can't use {database}: {error}") from error


def has_run(experiment: str, tag: str, value: str, database: Path = DATABASE) -> bool:
    """Whether a run with this tag was recorded to its end."""
    try:
        mlflow.set_tracking_uri(f"sqlite:///{database.resolve().as_posix()}")
        found = mlflow.search_runs(
            experiment_names=[experiment],
            filter_string=f"tags.{tag} = '{value}' and attributes.status = 'FINISHED'",
            output_format="list",
        )
    except Exception as error:
        raise ValueError(f"MLflow couldn't look for a run: {error}") from error
    return len(found) > 0


def log_run(
    experiment: str,
    name: str,
    *,
    settings: dict[str, float],
    tags: dict[str, str],
    metrics: dict[str, float],
    curve: Sequence[tuple[int, dict[str, float]]] = (),
    database: Path = DATABASE,
) -> None:
    """Record one training run. Give averages only, never a reader or a book.

    `curve` holds metrics that were measured along the way, each after a step.
    """
    try:
        mlflow.set_tracking_uri(f"sqlite:///{database.resolve().as_posix()}")
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=name, tags=tags):
            mlflow.log_params(settings)
            mlflow.log_metrics(metrics)
            for step, measured in curve:
                mlflow.log_metrics(measured, step=step)
    # MLflow lets the errors of its database through, which have many types.
    except Exception as error:
        raise ValueError(f"MLflow couldn't record a run: {error}") from error

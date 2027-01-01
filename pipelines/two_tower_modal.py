"""Train the two-tower on a Modal GPU. This costs money.

Run with `uv run modal run --detach pipelines/two_tower_modal.py --job short`, after
`pipelines/two_tower.py --prepare`. The jobs are `short`, `tune`, `full`, `points-tune`
and `points-full`. Starting a job again continues it. Get the results with
`pipelines/two_tower.py --fetch`.
"""

import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

import modal
import two_tower

from grbookrec.training import Job

ROOT = Path(__file__).parents[1]
MOUNT, CODE = "/volume", "/app"
# Modal sends all of a file at once, which a home connection can't take for long.
PART = 64 * 2**20
PAUSE = 5

CORES, GIB = 4, 16
# Modal's list prices in dollars per second, on 2026-12-28. It takes the first GPU that
# is free, in this order.
GPU_PRICES = {"L4": 0.000206, "A10": 0.000275}
CORE_PRICE, GIB_PRICE = 0.0000131, 0.00000222


def dollars_per_hour() -> dict[str, float]:
    others = CORES * CORE_PRICE + GIB * GIB_PRICE
    return {gpu: (price + others) * 3600 for gpu, price in GPU_PRICES.items()}


def locked_packages() -> list[str]:
    """What uv.lock holds for Linux, but with the GPU build of PyTorch."""
    lines = subprocess.run(
        "uv export --frozen --no-dev --no-emit-project --no-hashes --no-annotate "
        "--no-header --prune sentence-transformers --prune modal".split(),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    others = ("== 'win32'", "== 'darwin'")
    kept = [line for line in lines if not any(other in line for other in others)]
    # PyPI's build for Linux has the same number, without the ending.
    return [line.split(" ;")[0].removesuffix("+cpu") for line in kept]


image = modal.Image.debian_slim(python_version="3.12")
# The container loads this file too, but has no lock file and nothing to build.
if modal.is_local():
    image = (
        image.uv_pip_install(*locked_packages())
        .env(
            {
                "PYTHONPATH": f"{CODE}/src:{CODE}/pipelines",
                # The machine has more cores than the container may use.
                "OMP_NUM_THREADS": str(CORES),
            }
        )
        .add_local_dir(ROOT / "src", f"{CODE}/src", ignore=["**/__pycache__"])
        .add_local_dir(
            ROOT / "pipelines", f"{CODE}/pipelines", ignore=["**/__pycache__"]
        )
    )

app = modal.App("grbookrec-two-tower")
volume = modal.Volume.from_name(two_tower.VOLUME, create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu=list(GPU_PRICES),
    cpu=(CORES, CORES),
    memory=GIB * 1024,
    volumes={MOUNT: volume},
    timeout=60 * 60,
    # Modal can take a container away. The next one goes on from the checkpoint.
    retries=modal.Retries(max_retries=2),
    max_containers=4,
    single_use_containers=True,
)
def train(job: str, number: int) -> None:
    two_tower.train_plan(
        Job.model_validate_json(job), number, Path(MOUNT), volume.commit
    )


def upload(job: Job, inputs: Path) -> None:
    """Send the parts of the prepared files that aren't on the Volume yet."""
    for window, checksum in job.inputs.items():
        folder, path = f"inputs/{checksum}", inputs / window / "inputs.npz"
        try:
            there = {Path(e.path).name: e.size for e in volume.listdir(folder)}
        except (FileNotFoundError, modal.exception.NotFoundError):
            there = {}
        total = -(-path.stat().st_size // PART)
        for name, content in two_tower.parts_of(path, PART):
            if there.get(name) != len(content):
                send(content, f"{folder}/{name}")
                print(f"{window}: sent part {int(name) + 1} of {total}", flush=True)


def send(content: bytes, remote: str) -> None:
    for left in (2, 1, 0):
        try:
            with volume.batch_upload(force=True) as batch:
                batch.put_file(BytesIO(content), remote)
            return
        except (OSError, modal.exception.Error) as error:
            if not left:
                raise SystemExit(
                    f"FAILED: the connection to Modal broke ({error}). "
                    "No training was started. Try again to send the rest."
                ) from error
            time.sleep(PAUSE)


def start(name: str) -> None:
    if not {"--detach", "-d"} & set(sys.argv):
        raise SystemExit("Add --detach after `modal run`, or the job stops at once.")
    try:
        job = two_tower.plan_job(name, dollars_per_hour=dollars_per_hour())
    except ValueError as error:
        raise SystemExit(f"FAILED: {error}") from error
    upload(job, two_tower.job_file(name, None).parents[1] / "inputs")
    two_tower.save_job(job)
    # One call for all the trainings, because a detached run keeps only the last one.
    numbers = range(len(job.plans))
    train.experimental_spawn_map([job.model_dump_json()] * len(numbers), numbers)
    print(f"Started {', '.join(plan.name for plan in job.plans)}, as job {job.id}.")
    print(f"Then: uv run python pipelines/two_tower.py --fetch {name}")


@app.local_entrypoint()
def main(job: str) -> None:
    start(job)

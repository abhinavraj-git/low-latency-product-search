"""Append every result to results/runs.csv together with the commit that produced it.

A "+" after the commit means the code had uncommitted changes, so commit before a real run.
"""

import csv
import subprocess
from datetime import datetime
from pathlib import Path

RUNS = Path("results/runs.csv")
FIELDS = [
    "date",
    "commit",
    "run",
    "fold",
    "slice",
    "metric",
    "value",
    "low",
    "high",
    "n",
]


def current_commit() -> str:
    def git(*args):
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    changed = git("status", "--porcelain", "--untracked-files=no", "--", ":!results")
    return git("rev-parse", "--short", "HEAD") + ("+" if changed else "")


def log(rows: list[dict], path: Path = RUNS) -> None:
    stamp = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "commit": current_commit(),
    }
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerows({**stamp, **row} for row in rows)

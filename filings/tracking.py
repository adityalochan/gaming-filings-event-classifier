"""Record every training run in reports/runs.csv, one row per run.

Each row: run id, time, Git commit, data fingerprint, the model settings and
its metrics (both as JSON, so models with different settings share one file).
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from filings.config import load_config, resolve
from filings.registry import git_commit

COLUMNS = [
    "run_id",
    "time",
    "git_commit",
    "model",
    "data_sha256",
    "settings",
    "metrics",
]


def default_path() -> Path:
    return resolve(load_config()["paths"]["reports_dir"]) / "runs.csv"


def read_runs(path: Path | str | None = None) -> list[dict]:
    """Every logged run, oldest first, with settings and metrics as dicts."""
    path = Path(path) if path else default_path()
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["settings"] = json.loads(row["settings"])
        row["metrics"] = json.loads(row["metrics"])
    return rows


def log_run(
    settings: dict,
    fingerprint: str,
    metrics: dict,
    model: str | None = None,
    path: Path | str | None = None,
) -> str:
    """Append one run to the log and return its id (run-0001, run-0002, ...)."""
    path = Path(path) if path else default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = f"run-{len(read_runs(path)) + 1:04d}"
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(
            {
                "run_id": run_id,
                "time": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit": git_commit() or "",
                "model": model or "",
                "data_sha256": fingerprint,
                "settings": json.dumps(settings, sort_keys=True),
                "metrics": json.dumps(
                    {k: round(float(v), 4) for k, v in metrics.items()},
                    sort_keys=True,
                ),
            }
        )
    return run_id

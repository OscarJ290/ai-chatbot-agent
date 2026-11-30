"""Reads result files and decides whether they can be compared."""

import json
from pathlib import Path

from metrics import aggregate, flat

SCHEMA_VERSION = 1
# Runs that differ in any of these measure different things.
MUST_MATCH = (
    ("model", "model"),
    ("effort", "effort"),
    ("split", "split"),
    ("dataset_sha256", "cases (dataset hash)"),
)


class NotComparable(ValueError):
    """The files cannot be compared. The message says why."""


def load_result(path: Path) -> dict:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NotComparable(f"{path}: cannot read the file: {error}") from None
    if not isinstance(result, dict) or result.get("schema_version") != SCHEMA_VERSION:
        raise NotComparable(f"{path}: not a result file of schema version {SCHEMA_VERSION}")
    return result


def require_same(named: list[tuple[str, dict]], fields: tuple = MUST_MATCH) -> None:
    """Refuse when any field differs, naming every difference."""
    problems = []
    for key, label in fields:
        values = [item.get(key) for _, item in named]
        if any(value != values[0] for value in values):
            seen = ", ".join(f"{name}: {item.get(key)}" for name, item in named)
            problems.append(f"different {label} ({seen})")
    if problems:
        raise NotComparable("Refusing to compare: " + "; ".join(problems) + ".")


def require_complete_and_distinct(named: list[tuple[str, dict]]) -> None:
    for name, result in named:
        if result["status"] != "complete":
            raise NotComparable(
                f"Refusing to compare: {name} is {result['status']} "
                f"(stop reason: {result['stop_reason']}), so it did not score the whole split."
            )
    ids = [result["run_id"] for _, result in named]
    if len(set(ids)) != len(ids):
        raise NotComparable("Refusing to compare: the same run was given more than once.")


def metric_values(result: dict) -> dict:
    """Computed from the case records, so every file is scored with the same code."""
    return flat(aggregate(result["cases"], result["price"]))


def warnings_for(named: list[tuple[str, dict]]) -> list[str]:
    """Differences that do not block a comparison but may explain part of it."""
    found = []
    checks = (
        ("code commit", lambda result: result["commit"]),
        ("SDK version", lambda result: result["sdk"]["version"]),
        ("model reported by the API", lambda result: result["response_models"]),
        ("price", lambda result: result["price"] and result["price"]["rates"]),
    )
    for label, read in checks:
        values = [read(result) for _, result in named]
        if any(value != values[0] for value in values):
            found.append(f"the runs have a different {label}")
    if any(result["uncommitted_changes"] for _, result in named):
        found.append("at least one run had uncommitted changes")
    return found

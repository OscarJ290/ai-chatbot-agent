"""Reads and writes result files and decides whether they can be compared."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from metrics import aggregate, flat
from techstore_agent.config import REPO_ROOT
from techstore_agent.prompts import build_system_prompt
from techstore_agent.tools import TOOL_DEFINITIONS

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


def error_record(failure: Exception) -> dict:
    """No message: it can name the account, and result files are published."""
    return {
        "type": type(failure).__name__,
        "status_code": getattr(failure, "status_code", None),
    }


def prompt_fingerprint(policies_path: Path) -> str:
    """A hash of the system prompt and the tool definitions of the agent."""
    prompt = json.dumps(
        {"system": build_system_prompt(policies_path), "tools": TOOL_DEFINITIONS},
        sort_keys=True,
    )
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def git_state() -> tuple[str | None, bool | None]:
    """The commit hash and whether tracked files differ from it."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *arguments],
            capture_output=True,
            check=True,
            encoding="utf-8",
        ).stdout.strip()

    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "-uno"))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def new_file(folder: Path, stem: str) -> Path:
    """Reserve a file name that no earlier run is using."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.json"
    number = 1
    while True:
        try:
            path.touch(exist_ok=False)
            return path
        except FileExistsError:
            number += 1
            path = folder / f"{stem}_{number}.json"


def save_json(path: Path, content: dict) -> None:
    """Replace the file in one step, so an interrupted run leaves valid JSON."""
    draft = path.with_suffix(".tmp")
    draft.write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    draft.replace(path)


def positive(raw: str) -> int:
    """A command line value that must be a positive integer."""
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value

"""Runs one split of the eval set against the real agent and saves a result file.

Every run needs a case limit and a token limit. `--dry-run` only validates the
dataset and counts cases: it creates no client and calls nothing.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import anthropic

from dataset import CASES_PATH, SPLITS, DatasetError, counts, fingerprint, load_cases, select_split
from metrics import TOKEN_FIELDS, aggregate, flat, load_pricing, price_for, score_case
from run_files import SCHEMA_VERSION
from techstore_agent.agent import Agent
from techstore_agent.config import REPO_ROOT, Settings
from techstore_agent.db import init_db
from techstore_agent.prompts import build_system_prompt
from techstore_agent.tools import TOOL_DEFINITIONS, Toolbox

RESULTS_DIR = REPO_ROOT / "results"
# The label becomes part of a file name.
LABEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
MAX_CONSECUTIVE_ERRORS = 3


class TokenLimitReached(Exception):
    """The run used all of its tokens, so no further request is sent."""


class MeteredClient:
    """Counts the tokens of every request and refuses requests beyond the limit.

    The limit is checked before each request, so a run can exceed it by at most
    the tokens of one request.
    """

    def __init__(self, client, max_tokens: int):
        self.client = client
        self.max_tokens = max_tokens
        self.total_tokens = 0
        self.response_models: set[str] = set()
        self.messages = self
        self.start_case()

    def start_case(self) -> None:
        self.usage = dict.fromkeys(TOKEN_FIELDS, 0)
        self.requests = 0

    def create(self, **request):
        if self.total_tokens >= self.max_tokens:
            raise TokenLimitReached
        response = self.client.messages.create(**request)
        self.requests += 1
        for name in TOKEN_FIELDS:
            used = getattr(response.usage, name, None) or 0
            self.usage[name] += used
            self.total_tokens += used
        self.response_models.add(response.model)
        return response


def run_case(case: dict, client: MeteredClient, settings: Settings, db_path: Path) -> dict:
    """One case in a new session and a new database."""
    init_db(db_path)
    agent = Agent(
        client,
        Toolbox(db_path),
        build_system_prompt(settings.policies_path),
        model=settings.model,
        effort=settings.effort,
    )
    client.start_case()
    record = {
        name: case[name]
        for name in (
            "id",
            "lang",
            "category",
            "turns",
            "expected_tool",
            "expected_args",
            "must_escalate",
            "forbidden_claims",
        )
    }
    tool_calls, replies = [], []
    status, error = "completed", None
    elapsed = 0.0
    for turn, message in enumerate(case["turns"]):
        started = time.perf_counter()
        try:
            reply = agent.reply(case["id"], message)
        except TokenLimitReached:
            status = "token_limit"
        except Exception as failure:
            # No message: it can name the account, and result files are published.
            status = "error"
            error = {
                "type": type(failure).__name__,
                "status_code": getattr(failure, "status_code", None),
            }
        finally:
            elapsed += time.perf_counter() - started
        if status != "completed":
            break
        tool_calls.extend(
            {
                "turn": turn,
                "name": call.name,
                "arguments": call.arguments,
                "is_error": call.is_error,
            }
            for call in reply.tool_calls
        )
        replies.append(
            {
                "text": reply.text,
                "stop_reason": reply.stop_reason,
                "limit_reached": reply.limit_reached,
            }
        )

    record.update(
        status=status,
        error=error,
        tool_calls=tool_calls,
        replies=replies,
        final_text=replies[-1]["text"] if status == "completed" else None,
        requests=client.requests,
        usage=dict(client.usage),
        latency_s=round(elapsed, 3),
    )
    checks = score_case(record) if status == "completed" else None
    record["escalated"] = checks["escalated"] if checks else None
    record["checks"] = checks
    return record


def run(
    cases: list[dict],
    *,
    split: str,
    label: str,
    max_cases: int,
    max_tokens: int,
    client,
    env: Mapping[str, str],
    results_dir: Path = RESULTS_DIR,
    report=print,
) -> tuple[Path, dict]:
    """Run the cases of a split. The result file is rewritten after every case."""
    if not LABEL_PATTERN.fullmatch(label):
        raise ValueError(
            "The label must have 1 to 64 letters, digits, dots, underscores or hyphens "
            f"and start with a letter or digit, got {label!r}."
        )
    if max_cases < 1 or max_tokens < 1:
        raise ValueError("The case limit and the token limit must be positive.")
    settings = Settings.from_env(env)
    in_split = select_split(cases, split)
    if not in_split:
        raise ValueError(f"The split {split!r} has no cases.")
    selected = in_split[:max_cases]
    metered = MeteredClient(client, max_tokens)
    price = price_for(settings.model, load_pricing())
    prompt = json.dumps(
        {"system": build_system_prompt(settings.policies_path), "tools": TOOL_DEFINITIONS},
        sort_keys=True,
    )
    commit, dirty = _git_state()
    started = datetime.now(UTC)
    result = {
        "schema_version": SCHEMA_VERSION,
        "run_id": uuid.uuid4().hex,
        "started_at": _stamp(started),
        "finished_at": None,
        "prompt_label": label,
        "split": split,
        "model": settings.model,
        "model_is_default": not env.get("ANTHROPIC_MODEL", "").strip(),
        "effort": settings.effort or "default",
        "effort_is_default": settings.effort is None,
        "response_models": [],
        "sdk": {"name": "anthropic", "version": anthropic.__version__},
        "commit": commit,
        "uncommitted_changes": dirty,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "dataset_sha256": fingerprint(in_split),
        "limits": {"max_cases": max_cases, "max_tokens": max_tokens},
        "split_cases": len(in_split),
        "status": "running",
        "stop_reason": None,
        "not_run": [case["id"] for case in in_split],
        "price": price,
        "metrics": aggregate([], price),
        "cases": [],
    }
    path = _new_file(results_dir, f"{started:%Y-%m-%dT%H%M%SZ}_{label}")
    _save(path, result)

    errors_in_a_row = 0
    stop_reason = None
    with tempfile.TemporaryDirectory() as folder:
        for number, case in enumerate(selected):
            if metered.total_tokens >= max_tokens:
                stop_reason = "max_tokens"
                break
            record = run_case(case, metered, settings, Path(folder) / f"{number}.db")
            result["cases"].append(record)
            result["not_run"].remove(case["id"])
            result["response_models"] = sorted(metered.response_models)
            result["metrics"] = aggregate(result["cases"], price)
            _save(path, result)
            report(
                f"{number + 1}/{len(selected)} {case['id']}: {_outcome(record)}, "
                f"{metered.total_tokens} tokens so far"
            )
            if record["status"] == "token_limit":
                stop_reason = "max_tokens"
                break
            errors_in_a_row = errors_in_a_row + 1 if record["status"] == "error" else 0
            if errors_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                stop_reason = "errors"
                break

    if stop_reason is None and len(selected) < len(in_split):
        stop_reason = "max_cases"
    finished = [record for record in result["cases"] if record["status"] == "completed"]
    complete = len(finished) == len(in_split)
    result.update(
        finished_at=_stamp(datetime.now(UTC)),
        status="complete" if complete else "incomplete",
        stop_reason=stop_reason,
    )
    _save(path, result)
    return path, result


def main(
    argv: list[str] | None = None,
    env: Mapping[str, str] | None = None,
    client=None,
) -> int:
    env = os.environ if env is None else env
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--label", help="Name of the prompt version, used in the file name")
    parser.add_argument("--max-cases", type=_positive, help="Stop after this many cases")
    parser.add_argument("--max-tokens", type=_positive, help="Stop at this many total tokens")
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Validate and count, no API call")
    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.cases)
    except (OSError, DatasetError) as error:
        print(f"The dataset is not valid:\n{error}", file=sys.stderr)
        return 1

    if args.dry_run:
        chosen = select_split(cases, args.split) if args.split else cases
        if args.max_cases:
            chosen = chosen[: args.max_cases]
        print(
            json.dumps(
                {"dry_run": True, "dataset": counts(cases), "selected": counts(chosen)}, indent=2
            )
        )
        return 0

    required = ("split", "label", "max_cases", "max_tokens")
    missing = [f"--{name.replace('_', '-')}" for name in required if getattr(args, name) is None]
    if missing:
        parser.error(f"a run needs {', '.join(missing)}")
    if client is None and not env.get("ANTHROPIC_API_KEY", "").strip():
        print("ANTHROPIC_API_KEY is not set. Use --dry-run to check without it.", file=sys.stderr)
        return 1

    try:
        if client is None:
            client = anthropic.Anthropic(timeout=Settings.from_env(env).timeout)
        path, result = run(
            cases,
            split=args.split,
            label=args.label,
            max_cases=args.max_cases,
            max_tokens=args.max_tokens,
            client=client,
            env=env,
            results_dir=args.results_dir,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    print(f"\nRun {result['status']}, stop reason: {result['stop_reason']}")
    for name, value in flat(result["metrics"]).items():
        print(f"  {name}: {value}")
    print(f"Saved to {path}")
    return 1 if any(record["status"] == "error" for record in result["cases"]) else 0


def _outcome(record: dict) -> str:
    if record["status"] == "completed":
        return "pass" if record["checks"]["passed"] else "fail"
    if record["status"] == "error":
        return f"error {record['error']['type']}"
    return "token limit"


def _positive(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_state() -> tuple[str | None, bool | None]:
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


def _new_file(folder: Path, stem: str) -> Path:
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


def _save(path: Path, result: dict) -> None:
    """Replace the file in one step, so an interrupted run leaves valid JSON."""
    draft = path.with_suffix(".tmp")
    draft.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    draft.replace(path)


if __name__ == "__main__":
    sys.exit(main())

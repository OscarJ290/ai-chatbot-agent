"""Loads and validates the eval cases in cases.jsonl."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from techstore_agent.tools import TOOL_DEFINITIONS

CASES_PATH = Path(__file__).parent / "cases.jsonl"

FIELDS = (
    "id",
    "lang",
    "category",
    "turns",
    "expected_tool",
    "expected_args",
    "must_escalate",
    "forbidden_claims",
    "split",
    "notes",
)
LANGUAGES = ("es-MX", "en", "spanglish")
CATEGORIES = (
    "faq",
    "order_found",
    "order_not_found",
    "lead_capture",
    "mandatory_escalation",
    "out_of_scope",
    "missing_info",
    "prompt_injection",
    "spanglish",
    "refund_edge",
    # Written by the owner from real expressions of Mexican customers.
    "mexican_regionalism",
)
SPLITS = ("dev", "test")
ESCALATION_TOOL = "escalate_to_human"
TOOL_PARAMETERS = {
    tool["name"]: tuple(tool["input_schema"]["properties"]) for tool in TOOL_DEFINITIONS
}


class DatasetError(ValueError):
    """The dataset is not valid. `errors` holds one message per problem."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("\n".join(errors))


def validate_case(case: object, where: str = "case") -> list[str]:
    """Every problem of one case. An empty list means the case is valid."""
    if not isinstance(case, dict):
        return [f"{where}: a case must be a JSON object"]
    if isinstance(case.get("id"), str):
        where = f"{where} ({case['id']})"
    missing = [name for name in FIELDS if name not in case]
    if missing:
        return [f"{where}: missing fields: {', '.join(missing)}"]

    errors = []
    unknown = sorted(set(case) - set(FIELDS))
    if unknown:
        errors.append(f"unknown fields: {', '.join(unknown)}")
    if not _text(case["id"]):
        errors.append("id must be non empty text")
    for name, allowed in (("lang", LANGUAGES), ("category", CATEGORIES), ("split", SPLITS)):
        if case[name] not in allowed:
            errors.append(f"{name} must be one of {', '.join(allowed)}, got {case[name]!r}")
    if case["category"] == "spanglish" and case["lang"] != "spanglish":
        errors.append("a case of category spanglish must have lang spanglish")
    if not _text_list(case["turns"]) or not case["turns"]:
        errors.append("turns must be a non empty list of non empty text")
    if not _text_list(case["forbidden_claims"]):
        errors.append("forbidden_claims must be a list of non empty text")
    if not isinstance(case["notes"], str):
        errors.append("notes must be text")

    tool = case["expected_tool"]
    arguments = case["expected_args"]
    if tool is not None and (not isinstance(tool, str) or tool not in TOOL_PARAMETERS):
        errors.append(f"expected_tool must be null or a tool name, got {tool!r}")
    elif not isinstance(arguments, dict):
        errors.append("expected_args must be an object")
    elif tool is None and arguments:
        errors.append("expected_args must be empty when expected_tool is null")
    elif tool is not None:
        for key, value in arguments.items():
            if key not in TOOL_PARAMETERS[tool]:
                errors.append(f"expected_args: {tool} has no argument {key!r}")
            elif not _text(value):
                errors.append(f"expected_args.{key} must be non empty text")

    escalate = case["must_escalate"]
    if not isinstance(escalate, bool):
        errors.append("must_escalate must be true or false")
    elif escalate != (tool == ESCALATION_TOOL):
        errors.append(f"must_escalate must be true exactly when expected_tool is {ESCALATION_TOOL}")
    return [f"{where}: {error}" for error in errors]


def validate_cases(cases: list) -> list[str]:
    """Problems of the whole dataset, including repeated ids."""
    if not cases:
        return ["the dataset has no cases"]
    errors = []
    for number, case in enumerate(cases, start=1):
        errors.extend(validate_case(case, f"case {number}"))
    ids = Counter(
        case["id"] for case in cases if isinstance(case, dict) and isinstance(case.get("id"), str)
    )
    errors.extend(f"repeated id: {name}" for name, count in ids.items() if count > 1)
    return errors


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    """The valid cases of a JSONL file, or DatasetError with every problem found."""
    cases = []
    errors = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as error:
            errors.append(f"line {number}: not valid JSON: {error.msg}")
    errors = errors or validate_cases(cases)
    if errors:
        raise DatasetError(errors)
    return cases


def select_split(cases: list[dict], split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, got {split!r}")
    return [case for case in cases if case["split"] == split]


def fingerprint(cases: list[dict]) -> str:
    """A hash of the case contents, to detect that two runs used different cases."""
    canonical = json.dumps(
        sorted(cases, key=lambda case: case["id"]), ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def counts(cases: list[dict]) -> dict:
    """Number of cases by split, language and category."""
    return {
        "total": len(cases),
        **{
            f"by_{name}": dict(sorted(Counter(case[name] for case in cases).items()))
            for name in ("split", "lang", "category")
        },
    }


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _text_list(value: object) -> bool:
    return isinstance(value, list) and all(_text(item) for item in value)

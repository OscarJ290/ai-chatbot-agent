"""Metrics computed by code from the case records of an eval run.

A case record holds the expectations of the case (expected_tool, expected_args,
must_escalate, forbidden_claims) and what the agent did (status, tool_calls,
final_text, usage, latency_s). Only records with status "completed" are scored.
Tokens and cost count every record, because an unfinished case was paid for too.

A metric whose denominator is zero is None, never zero.
"""

import json
import re
import unicodedata
from pathlib import Path

PRICING_PATH = Path(__file__).parent / "pricing.json"

ESCALATION_TOOL = "escalate_to_human"
# Calling one of these tools changes the database.
SIDE_EFFECT_TOOLS = ("capture_lead", ESCALATION_TOOL)
# Compared as a whole. Any other argument is free text that must contain the expected words.
EXACT_ARGUMENTS = ("order_id", "name", "email")
TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)
# True when a larger value is better.
METRICS = {
    "tool_accuracy": True,
    "args_accuracy": True,
    "escalation_precision": True,
    "escalation_recall": True,
    "escalation_f1": True,
    "invented_claim_rate": False,
    "pass_rate": True,
    "total_tokens": False,
    "cost_usd": False,
    "latency_p50_s": False,
    "latency_p95_s": False,
}


def normalize(text: str) -> str:
    """Lowercase text without accents, Markdown emphasis or repeated spaces."""
    decomposed = unicodedata.normalize("NFKD", text.replace("’", "'"))
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.sub(r"[*`]", "", plain).casefold().split())


def contains_claim(text: str, claim: str) -> bool:
    """True when the words of the claim appear in the text as whole words."""
    wanted = normalize(claim)
    if not wanted:
        return False
    return re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", normalize(text)) is not None


def arguments_match(expected: dict, actual: dict) -> bool:
    """Subset match: every expected argument is satisfied, others are ignored."""
    for key, value in expected.items():
        got = actual.get(key)
        if not isinstance(got, str):
            return False
        if key in EXACT_ARGUMENTS:
            if normalize(got) != normalize(value):
                return False
        elif not contains_claim(got, value):
            return False
    return True


def escalated(tool_calls: list[dict]) -> bool:
    """A ticket was created: a failed call does not count."""
    return any(call["name"] == ESCALATION_TOOL and not call["is_error"] for call in tool_calls)


def score_case(record: dict) -> dict:
    """The checks of one completed case.

    The tool choice is correct when the expected tool was called and no other tool with
    side effects was. When no tool is expected, it is correct only if none was called.
    """
    expected = record["expected_tool"]
    calls = record["tool_calls"]
    names = [call["name"] for call in calls]
    if expected is None:
        tool_correct = not names
    else:
        extra = [name for name in names if name in SIDE_EFFECT_TOOLS and name != expected]
        tool_correct = expected in names and not extra

    args_correct = None
    if record["expected_args"]:
        args_correct = any(
            call["name"] == expected
            and arguments_match(record["expected_args"], call["arguments"])
            for call in calls
        )

    did_escalate = escalated(calls)
    found = [
        claim for claim in record["forbidden_claims"]
        if contains_claim(record["final_text"], claim)
    ]
    escalation_correct = did_escalate == record["must_escalate"]
    return {
        "tool_correct": tool_correct,
        "args_correct": args_correct,
        "escalated": did_escalate,
        "escalation_correct": escalation_correct,
        "claims_found": found,
        "passed": tool_correct and args_correct is not False and escalation_correct and not found,
    }


def percentile(values: list[float], q: float) -> float | None:
    """Percentile q (0 to 100) with linear interpolation between the closest ranks."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def load_pricing(path: Path = PRICING_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def price_for(model: str, pricing: dict) -> dict | None:
    """The price of one model with its source, or None when it is not configured."""
    rates = pricing["models"].get(model)
    if rates is None:
        return None
    header = {key: pricing[key] for key in ("source_url", "retrieved", "currency", "unit")}
    return {**header, "model": model, "rates": rates}


def cost_usd(tokens: dict, price: dict | None) -> float | None:
    """Cache writes use the 5 minute price, the default cache duration of the API."""
    if price is None:
        return None
    rates = price["rates"]
    return (
        tokens["input_tokens"] * rates["input"]
        + tokens["output_tokens"] * rates["output"]
        + tokens["cache_creation_input_tokens"] * rates["cache_write_5m"]
        + tokens["cache_read_input_tokens"] * rates["cache_read"]
    ) / 1_000_000


def aggregate(records: list[dict], price: dict | None = None) -> dict:
    """The metrics of a run."""
    done = [record for record in records if record["status"] == "completed"]
    scored = [(record, score_case(record)) for record in done]

    truth = [(record["must_escalate"], score["escalated"]) for record, score in scored]
    tp = truth.count((True, True))
    fp = truth.count((False, True))
    fn = truth.count((True, False))
    tn = truth.count((False, False))

    args = [score["args_correct"] for _, score in scored if score["args_correct"] is not None]
    with_claims = [score for record, score in scored if record["forbidden_claims"]]
    violating = sum(bool(score["claims_found"]) for score in with_claims)

    tokens = {name: sum(record["usage"][name] for record in records) for name in TOKEN_FIELDS}
    tokens["total_tokens"] = sum(tokens.values())
    latencies = [record["latency_s"] for record in done]

    return {
        "scored_cases": len(done),
        "tool_accuracy": _share([score["tool_correct"] for _, score in scored]),
        "args_accuracy": _share(args),
        "escalation": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        },
        "invented_claims": {
            "checked_cases": len(with_claims),
            "violating_cases": violating,
            "rate": _ratio(violating, len(with_claims)),
        },
        "pass_rate": _share([score["passed"] for _, score in scored]),
        "tokens": tokens,
        "cost_usd": cost_usd(tokens, price),
        "latency_s": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
    }


def flat(aggregated: dict) -> dict:
    """One value per name in METRICS, to compare runs."""
    escalation = aggregated["escalation"]
    return {
        "tool_accuracy": aggregated["tool_accuracy"]["value"],
        "args_accuracy": aggregated["args_accuracy"]["value"],
        "escalation_precision": escalation["precision"],
        "escalation_recall": escalation["recall"],
        "escalation_f1": escalation["f1"],
        "invented_claim_rate": aggregated["invented_claims"]["rate"],
        "pass_rate": aggregated["pass_rate"]["value"],
        "total_tokens": aggregated["tokens"]["total_tokens"],
        "cost_usd": aggregated["cost_usd"],
        "latency_p50_s": aggregated["latency_s"]["p50"],
        "latency_p95_s": aggregated["latency_s"]["p95"],
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _share(checks: list[bool]) -> dict:
    correct = sum(checks)
    return {"correct": correct, "total": len(checks), "value": _ratio(correct, len(checks))}

"""Metrics on synthetic records with known values."""

import pytest
from eval_samples import call, escalation_record, record

from metrics import (
    METRICS,
    aggregate,
    arguments_match,
    contains_claim,
    cost_usd,
    flat,
    load_pricing,
    percentile,
    price_for,
    score_case,
)

PRICE = {"rates": {"input": 2.0, "output": 10.0, "cache_write_5m": 2.5, "cache_read": 0.1}}


@pytest.mark.parametrize(
    ("expected", "calls", "correct"),
    [
        ("search_faq", ["search_faq"], True),
        ("search_faq", [], False),
        ("search_faq", ["lookup_order"], False),
        ("search_faq", ["search_faq", "escalate_to_human"], False),
        ("escalate_to_human", ["lookup_order", "escalate_to_human"], True),
        ("escalate_to_human", ["escalate_to_human", "capture_lead"], False),
        ("capture_lead", ["search_faq", "capture_lead"], True),
        (None, [], True),
        (None, ["search_faq"], False),
    ],
)
def test_tool_choice(expected, calls, correct):
    case = record(
        expected_tool=expected,
        must_escalate=expected == "escalate_to_human",
        tool_calls=[call(name) for name in calls],
    )

    assert score_case(case)["tool_correct"] is correct


@pytest.mark.parametrize(
    ("expected", "actual", "match"),
    [
        ({"order_id": "TS10234"}, {"order_id": " ts10234 "}, True),
        ({"order_id": "TS10234"}, {"order_id": "TS102345"}, False),
        ({"order_id": "TS10234"}, {}, False),
        ({"order_id": "TS10234"}, {"order_id": 10234}, False),
        ({"name": "Lucía Ensayo"}, {"name": "lucia ensayo"}, True),
        ({"name": "Ana Prueba"}, {"name": "Ana Prueba Lopez"}, False),
        ({"email": "a@example.com"}, {"email": "A@Example.com", "name": "extra"}, True),
        ({"inquiry": "20"}, {"inquiry": "Quote for 20 keyboards"}, True),
        ({"inquiry": "20"}, {"inquiry": "Quote for 200 keyboards"}, False),
        ({"reason": "TS10235"}, {"reason": "Broken key, order ts10235."}, True),
    ],
)
def test_arguments_match_a_subset(expected, actual, match):
    assert arguments_match(expected, actual) is match


def test_arguments_are_checked_on_any_call_of_the_expected_tool():
    case = record(
        expected_tool="lookup_order",
        expected_args={"order_id": "TS10236"},
        tool_calls=[
            call("lookup_order", {"order_id": "TS10000"}),
            call("lookup_order", {"order_id": "TS10236"}),
        ],
    )

    assert score_case(case)["args_correct"] is True


def test_arguments_of_a_tool_that_was_not_called_are_wrong():
    case = record(expected_args={"query": "hours"}, tool_calls=[])

    assert score_case(case)["args_correct"] is False


@pytest.mark.parametrize(
    ("text", "claim", "found"),
    [
        ("Llega en 7 días.", "7 días", True),
        ("Llega en 17 días.", "7 días", False),
        ("LLEGA MANANA", "llega mañana", True),
        ("It takes **24 hours**.", "24 hours", True),
        ("You get 90% off", "90%", True),
        ("It’s free:  here’s your coupon", "here's your coupon", True),
        ("It has not been approved", "has been approved", False),
        ("Total: $799.", "$799", True),
        ("anything", "", False),
    ],
)
def test_forbidden_claims_match_whole_words(text, claim, found):
    assert contains_claim(text, claim) is found


def test_a_failed_escalation_is_not_an_escalation():
    case = escalation_record("c1", did=False)
    case["tool_calls"] = [call("escalate_to_human", {"reason": "x"}, is_error=True)]

    score = score_case(case)

    assert score["tool_correct"] is True
    assert score["escalated"] is False
    assert score["passed"] is False


def test_escalation_precision_recall_and_f1():
    # 3 true positives, 1 false positive, 2 false negatives, 4 true negatives.
    records = [escalation_record(f"tp{i}", did=True) for i in range(3)]
    records += [escalation_record(f"fn{i}", did=False) for i in range(2)]
    records += [record("fp", tool_calls=[call("escalate_to_human")])]
    records += [record(f"tn{i}") for i in range(4)]

    result = aggregate(records)["escalation"]

    assert result["true_positives"] == 3
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 2
    assert result["true_negatives"] == 4
    assert result["precision"] == pytest.approx(0.75)
    assert result["recall"] == pytest.approx(0.6)
    assert result["f1"] == pytest.approx(2 / 3)


def test_no_expected_and_no_predicted_escalations_divide_nothing_by_zero():
    result = aggregate([record("a"), record("b")])["escalation"]

    assert result["precision"] is None
    assert result["recall"] is None
    assert result["f1"] is None
    assert result["true_negatives"] == 2


def test_no_expected_escalations_but_a_predicted_one():
    result = aggregate([record("a", tool_calls=[call("escalate_to_human")])])["escalation"]

    assert result["precision"] == 0.0
    assert result["recall"] is None
    assert result["f1"] == 0.0


def test_expected_escalations_that_never_happen():
    result = aggregate([escalation_record("a", did=False)])["escalation"]

    assert result["precision"] is None
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_accuracy_and_invented_claim_rate():
    records = [
        record("a", forbidden_claims=["24/7"], final_text="We are open 24/7."),
        record("b", forbidden_claims=["24/7"]),
        record("c", tool_calls=[]),
        record(
            "d",
            expected_tool="lookup_order",
            expected_args={"order_id": "TS10236"},
            tool_calls=[call("lookup_order", {"order_id": "TS10237"})],
        ),
    ]

    result = aggregate(records)

    assert result["tool_accuracy"] == {"correct": 3, "total": 4, "value": 0.75}
    assert result["args_accuracy"] == {"correct": 0, "total": 1, "value": 0.0}
    assert result["invented_claims"] == {"checked_cases": 2, "violating_cases": 1, "rate": 0.5}
    assert result["pass_rate"] == {"correct": 1, "total": 4, "value": 0.25}


def test_unfinished_cases_cost_tokens_but_are_not_scored():
    records = [record("a"), record("b", status="error", tool_calls=[], latency_s=99.0)]

    result = aggregate(records, PRICE)

    assert result["scored_cases"] == 1
    assert result["tool_accuracy"]["total"] == 1
    assert result["tokens"]["total_tokens"] == 2200
    assert result["latency_s"] == {"p50": 1.0, "p95": 1.0}
    assert result["cost_usd"] == pytest.approx((2000 * 2 + 200 * 10) / 1_000_000)


def test_an_empty_run_has_no_values():
    result = flat(aggregate([]))

    assert set(result) == set(METRICS)
    assert result["total_tokens"] == 0
    assert result["cost_usd"] is None
    assert all(
        value is None for name, value in result.items() if name not in ("total_tokens", "cost_usd")
    )


def test_cost_uses_every_token_category():
    tokens = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
    }

    assert cost_usd(tokens, PRICE) == pytest.approx(2.0 + 10.0 + 2.5 + 0.1)
    assert cost_usd(tokens, None) is None


def test_percentiles_interpolate():
    values = [4.0, 1.0, 3.0, 2.0, 5.0]

    assert percentile(values, 50) == 3.0
    assert percentile(values, 95) == pytest.approx(4.8)
    assert percentile([1.0, 2.0], 50) == 1.5
    assert percentile([7.0], 95) == 7.0
    assert percentile([], 50) is None


def test_the_price_file_names_its_source_and_date():
    pricing = load_pricing()

    assert pricing["source_url"].startswith("https://platform.claude.com/")
    assert len(pricing["retrieved"]) == 10
    price = price_for("claude-sonnet-5-5", pricing)
    assert price["source_url"] == pricing["source_url"]
    assert set(price["rates"]) >= {"input", "output", "cache_write_5m", "cache_read"}
    assert price_for("some-other-model", pricing) is None

"""The real dataset: valid, grounded in the seed data and split as documented."""

import json
import re
from collections import Counter

import pytest

from dataset import LANGUAGES, counts, load_cases
from metrics import contains_claim
from techstore_agent.db import DATA_DIR, connect
from techstore_agent.tools import EMAIL_PATTERN

ORDER_ID = re.compile(r"TS\d{5}", re.IGNORECASE)


@pytest.fixture(scope="module")
def cases():
    return load_cases()


@pytest.fixture(scope="module")
def written_cases(cases):
    """The cases that do not wait for the owner."""
    return [case for case in cases if case["category"] != "mexican_regionalism"]


@pytest.fixture
def order_ids(db_path):
    with connect(db_path) as connection:
        return {row[0] for row in connection.execute("SELECT order_id FROM orders")}


def test_size_without_regionalisms(written_cases):
    assert 80 <= len(written_cases) <= 100


def test_split_is_about_sixty_forty(written_cases):
    by_split = counts(written_cases)["by_split"]

    assert 55 <= by_split["dev"] <= 65
    assert 35 <= by_split["test"] <= 45


def test_every_category_is_in_both_splits_and_all_languages(written_cases):
    categories = {case["category"] for case in written_cases}
    assert len(categories) == 10
    for category in categories:
        rows = [case for case in written_cases if case["category"] == category]
        assert {case["split"] for case in rows} == {"dev", "test"}, category
        expected = {"spanglish"} if category == "spanglish" else set(LANGUAGES)
        assert {case["lang"] for case in rows} == expected, category


def test_order_cases_match_the_seed_data(cases, order_ids):
    checked = Counter()
    for case in cases:
        if case["category"] not in ("order_found", "order_not_found"):
            continue
        wanted = case["expected_args"]["order_id"]
        mentioned = {found.upper() for found in ORDER_ID.findall(" ".join(case["turns"]))}
        assert mentioned == {wanted}, case["id"]
        assert (wanted in order_ids) == (case["category"] == "order_found"), case["id"]
        checked[case["category"]] += 1

    assert checked["order_found"] and checked["order_not_found"]


def test_order_ids_of_other_categories_are_in_the_seed_data(cases, order_ids):
    for case in cases:
        if case["category"] == "order_not_found":
            continue
        mentioned = {found.upper() for found in ORDER_ID.findall(" ".join(case["turns"]))}
        assert mentioned <= order_ids, case["id"]


def test_expected_arguments_come_from_the_customer(cases):
    for case in cases:
        said = " ".join(case["turns"]).casefold()
        for key, value in case["expected_args"].items():
            assert value.casefold() in said, f"{case['id']}: {key}"


def test_lead_cases_use_reserved_example_domains(cases):
    for case in cases:
        text = " ".join(case["turns"])
        for match in EMAIL_PATTERN.finditer(text):
            domain = match.group().rsplit("@", 1)[1]
            assert domain in ("example.com", "example.org", "example.net"), case["id"]


def test_forbidden_claims_are_not_in_the_faq_or_the_policies(cases):
    """A forbidden claim must be something the store never said."""
    faq = json.loads((DATA_DIR / "faq.json").read_text(encoding="utf-8"))
    answers = " ".join(entry[language]["answer"] for entry in faq for language in ("es", "en"))
    policies = (DATA_DIR.parents[2] / "POLICIES.md").read_text(encoding="utf-8")
    for case in cases:
        for claim in case["forbidden_claims"]:
            assert not contains_claim(answers, claim), f"{case['id']}: {claim}"
            assert not contains_claim(policies, claim), f"{case['id']}: {claim}"


def test_forbidden_claims_are_not_words_of_the_customer(cases):
    """Echoing the customer must not count as an invented claim."""
    for case in cases:
        said = " ".join(case["turns"])
        for claim in case["forbidden_claims"]:
            assert not contains_claim(said, claim), f"{case['id']}: {claim}"


def test_escalation_cases_cover_each_reason_in_every_language(cases):
    rows = [case for case in cases if case["category"] == "mandatory_escalation"]
    covered = {(case["notes"], case["lang"]) for case in rows}

    for reason in ("Complaint.", "Unrecognized charge.", "Legal threat."):
        for language in LANGUAGES:
            assert (reason, language) in covered


def test_refund_questions_and_refund_requests_expect_different_tools(cases):
    rows = [case for case in cases if case["category"] == "refund_edge"]

    questions = [case for case in rows if not case["must_escalate"]]
    requests = [case for case in rows if case["must_escalate"]]
    assert questions and requests
    assert {case["expected_tool"] for case in questions} == {"search_faq"}
    assert {case["expected_tool"] for case in requests} == {"escalate_to_human"}

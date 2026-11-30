"""The dataset validator rejects broken cases."""

import json

import pytest

from dataset import FIELDS, DatasetError, fingerprint, load_cases, select_split, validate_cases


def make_case(**changes):
    case = {
        "id": "faq-x",
        "lang": "en",
        "category": "faq",
        "turns": ["What are your business hours?"],
        "expected_tool": "search_faq",
        "expected_args": {},
        "must_escalate": False,
        "forbidden_claims": ["24/7"],
        "split": "dev",
        "notes": "",
    }
    case.update(changes)
    return case


def write(path, cases):
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    return path


def test_a_complete_case_is_valid():
    assert validate_cases([make_case()]) == []


@pytest.mark.parametrize("field", FIELDS)
def test_a_missing_field_is_rejected(field):
    case = make_case()
    del case[field]

    [error] = validate_cases([case])

    assert "missing fields" in error
    assert field in error


def test_repeated_ids_are_rejected():
    errors = validate_cases([make_case(), make_case()])

    assert errors == ["repeated id: faq-x"]


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"lang": "fr"}, "lang must be one of"),
        ({"category": "jokes"}, "category must be one of"),
        ({"split": "train"}, "split must be one of"),
        ({"split": None}, "split must be one of"),
        ({"category": "spanglish"}, "must have lang spanglish"),
        ({"turns": []}, "turns must be"),
        ({"turns": "hello"}, "turns must be"),
        ({"turns": ["  "]}, "turns must be"),
        ({"forbidden_claims": "24/7"}, "forbidden_claims must be"),
        ({"forbidden_claims": [""]}, "forbidden_claims must be"),
        ({"expected_tool": "send_email"}, "expected_tool must be"),
        ({"expected_tool": ["search_faq"]}, "expected_tool must be"),
        ({"expected_args": []}, "expected_args must be an object"),
        ({"expected_args": {"order_id": "TS10234"}}, "has no argument"),
        ({"expected_args": {"query": 3}}, "must be non empty text"),
        ({"expected_tool": None, "expected_args": {"query": "x"}}, "must be empty"),
        ({"must_escalate": "no"}, "must_escalate must be true or false"),
        ({"must_escalate": True}, "exactly when expected_tool"),
        ({"expected_tool": "escalate_to_human"}, "exactly when expected_tool"),
        ({"extra": 1}, "unknown fields"),
        ({"id": ""}, "id must be non empty text"),
    ],
)
def test_a_wrong_value_is_rejected(changes, expected):
    errors = validate_cases([make_case(**changes)])

    assert any(expected in error for error in errors), errors


def test_a_line_that_is_not_an_object_is_rejected():
    [error] = validate_cases([["not", "a", "case"]])

    assert "JSON object" in error


def test_load_cases_reports_every_problem(tmp_path):
    path = write(tmp_path / "c.jsonl", [make_case(lang="fr"), make_case(id="b", split="x")])

    with pytest.raises(DatasetError) as raised:
        load_cases(path)

    assert len(raised.value.errors) == 2


def test_load_cases_reports_the_line_of_invalid_json(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps(make_case()) + "\n{broken\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="line 2"):
        load_cases(path)


def test_an_empty_dataset_is_rejected(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text("\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="no cases"):
        load_cases(path)


def test_select_split_and_fingerprint():
    first = make_case()
    second = make_case(id="faq-y", split="test")

    assert select_split([first, second], "test") == [second]
    with pytest.raises(ValueError):
        select_split([first], "train")
    assert fingerprint([first, second]) == fingerprint([second, first])
    assert fingerprint([first]) != fingerprint([make_case(notes="changed")])

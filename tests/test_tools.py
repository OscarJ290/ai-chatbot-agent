"""Each tool, including its error cases."""

import json
import os
import subprocess
import sys

import pytest

from techstore_agent.db import connect
from techstore_agent.tools import TOOL_DEFINITIONS, Toolbox

SESSION = "session-test"


@pytest.fixture
def toolbox(db_path):
    return Toolbox(db_path)


def run(toolbox, name, arguments):
    result = toolbox.execute(name, arguments, SESSION)
    assert not result.is_error, result.content
    return json.loads(result.content)


def fail(toolbox, name, arguments):
    result = toolbox.execute(name, arguments, SESSION)
    assert result.is_error, result.content
    return result.content


def rows(db_path, table):
    with connect(db_path) as connection:
        return [dict(row) for row in connection.execute(f"SELECT * FROM {table}")]


def test_definitions_are_strict_schemas():
    assert [tool["name"] for tool in TOOL_DEFINITIONS] == [
        "search_faq",
        "lookup_order",
        "capture_lead",
        "escalate_to_human",
    ]
    for tool in TOOL_DEFINITIONS:
        schema = tool["input_schema"]
        assert tool["strict"] is True
        assert tool["description"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("¿Cuáles son sus horarios de atención?", "hours"),
        ("What are your business hours?", "hours"),
        ("Hey, ¿hacen shipping a todo México? ¿Cuánto tarda?", "shipping"),
        ("Do you offer refunds?", "returns"),
        ("¿Aceptan devoluciones?", "returns"),
        ("¿ACEPTAN DEVOLUCION?", "returns"),
        ("What payment methods do you accept?", "payments"),
        ("¿Tienen garantía?", "warranty"),
    ],
)
def test_search_faq_finds_the_topic_first(toolbox, query, expected):
    result = run(toolbox, "search_faq", {"query": query})

    assert result["found"] is True
    assert result["results"][0]["id"] == expected


@pytest.mark.parametrize("query", ["what is the capital of France", "¿por quién votar?", "???"])
def test_search_faq_without_a_match_is_a_normal_result(toolbox, query):
    assert run(toolbox, "search_faq", {"query": query}) == {"found": False, "results": []}


@pytest.mark.parametrize("arguments", [{}, {"query": "   "}, {"query": 5}])
def test_search_faq_rejects_a_missing_query(toolbox, arguments):
    assert "'query' is required" in fail(toolbox, "search_faq", arguments)


@pytest.mark.parametrize("order_id", ["TS10234", " ts10234 "])
def test_lookup_order_returns_the_order_without_the_customer_name(toolbox, order_id):
    result = run(toolbox, "lookup_order", {"order_id": order_id})

    assert result["found"] is True
    assert result["order"]["order_id"] == "TS10234"
    assert result["order"]["status"] == "delivered"
    assert "customer_name" not in result["order"]


@pytest.mark.parametrize("order_id", ["TS99999", "12345", "TS10234' OR '1'='1"])
def test_lookup_order_not_found_is_a_normal_result(toolbox, order_id):
    result = run(toolbox, "lookup_order", {"order_id": order_id})

    assert result["found"] is False
    assert result["message"] == "Order not found."


def test_lookup_order_rejects_a_missing_id(toolbox):
    assert "'order_id' is required" in fail(toolbox, "lookup_order", {"order_id": ""})


def test_capture_lead_writes_to_the_database(toolbox, db_path):
    result = run(
        toolbox,
        "capture_lead",
        {
            "name": "Ana Prueba",
            "email": "ana.prueba@example.com",
            "inquiry": "Cotización de 20 teclados",
        },
    )

    assert result == {"saved": True, "lead_id": 1}
    [lead] = rows(db_path, "leads")
    assert lead["session_id"] == SESSION
    assert lead["name"] == "Ana Prueba"
    assert lead["email"] == "ana.prueba@example.com"
    assert lead["inquiry"] == "Cotización de 20 teclados"
    assert lead["created_at"]


@pytest.mark.parametrize(
    "email",
    [
        "ana.prueba",
        "ana.prueba@",
        "@example.com",
        "ana@localhost",
        "ana prueba@example.com",
        "ana..prueba@example.com",
        "ana@example..com",
        "ana@-example.com",
        "ana@example.com, otra@example.com",
        "a" * 250 + "@example.com",
    ],
)
def test_capture_lead_rejects_an_invalid_email(toolbox, db_path, email):
    fail(toolbox, "capture_lead", {"name": "Ana Prueba", "email": email, "inquiry": "Cotización"})

    assert rows(db_path, "leads") == []


@pytest.mark.parametrize("missing", ["name", "email", "inquiry"])
def test_capture_lead_requires_every_field(toolbox, db_path, missing):
    arguments = {"name": "Ana Prueba", "email": "ana.prueba@example.com", "inquiry": "Cotización"}
    del arguments[missing]

    assert f"'{missing}' is required" in fail(toolbox, "capture_lead", arguments)
    assert rows(db_path, "leads") == []


def test_capture_lead_rejects_text_that_is_too_long(toolbox):
    arguments = {"name": "a" * 201, "email": "ana.prueba@example.com", "inquiry": "x"}

    assert "too long" in fail(toolbox, "capture_lead", arguments)


def test_escalate_to_human_creates_a_ticket(toolbox, db_path):
    first = run(toolbox, "escalate_to_human", {"reason": "Cargo no reconocido"})
    second = run(toolbox, "escalate_to_human", {"reason": "Queja"})

    assert first == {"created": True, "ticket_id": "TK00001"}
    assert second["ticket_id"] == "TK00002"
    tickets = rows(db_path, "tickets")
    assert [ticket["reason"] for ticket in tickets] == ["Cargo no reconocido", "Queja"]
    assert {ticket["status"] for ticket in tickets} == {"open"}
    assert {ticket["session_id"] for ticket in tickets} == {SESSION}


def test_escalate_to_human_requires_a_reason(toolbox, db_path):
    assert "'reason' is required" in fail(toolbox, "escalate_to_human", {"reason": " "})
    assert rows(db_path, "tickets") == []


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("lookup_order", {"order_id": "TS10234"}),
        (
            "capture_lead",
            {"name": "Ana Prueba", "email": "ana.prueba@example.com", "inquiry": "x"},
        ),
        ("escalate_to_human", {"reason": "Queja"}),
    ],
)
def test_database_failure_is_a_tool_error(tmp_path, name, arguments):
    broken = Toolbox(tmp_path / "does-not-exist.db")

    assert "database is not available" in fail(broken, name, arguments)


def test_unknown_tool_is_a_tool_error(toolbox):
    message = fail(toolbox, "Lookup_Order", {"order_id": "TS10234"})

    assert "Unknown tool" in message
    assert "lookup_order" in message


def test_unexpected_failure_is_a_tool_error(toolbox, monkeypatch):
    def explode(query):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(toolbox, "search_faq", explode)

    message = fail(toolbox, "search_faq", {"query": "hours"})
    assert "failed unexpectedly" in message
    assert "internal detail" not in message


def test_faq_is_read_as_utf8(db_path):
    """Issue 9: the FAQ must not depend on the Windows code page."""
    code = (
        "import sys, warnings; from pathlib import Path; "
        "from techstore_agent.tools import Toolbox; "
        "warnings.simplefilter('error', EncodingWarning); "
        "faq = Toolbox(Path(sys.argv[1])).faq; "
        "assert faq[0]['es']['question'] == "
        "'\\u00bfCu\\u00e1les son sus horarios de atenci\\u00f3n?'"
    )

    result = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding", "-c", code, str(db_path)],
        capture_output=True,
        env={**os.environ, "PYTHONUTF8": "0"},
    )

    assert result.returncode == 0, result.stderr.decode(errors="replace")

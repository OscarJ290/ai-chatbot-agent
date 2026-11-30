"""The agent loop against a scripted client."""

import json
import threading

import pytest
from fakes import FakeClient, response, text, thinking, tool_use

from techstore_agent.agent import (
    MAX_TOOL_ITERATIONS,
    NO_ANSWER_REPLY,
    REFUSAL_REPLY,
    TOOL_LIMIT_REPLY,
    Agent,
)
from techstore_agent.config import REPO_ROOT
from techstore_agent.db import connect
from techstore_agent.prompts import build_system_prompt
from techstore_agent.tools import TOOL_DEFINITIONS, Toolbox


@pytest.fixture
def make_agent(db_path):
    def build(*script):
        client = FakeClient(*script)
        prompt = build_system_prompt(REPO_ROOT / "POLICIES.md")
        return Agent(client, Toolbox(db_path), prompt), client

    return build


def assert_well_formed(history):
    """Every tool call is answered by the next message, as the API requires."""
    for index, message in enumerate(history):
        assert message["content"], "empty message in history"
        if message["role"] != "assistant":
            continue
        asked = [b.id for b in message["content"] if getattr(b, "type", None) == "tool_use"]
        if asked:
            answer = history[index + 1]
            assert answer["role"] == "user"
            assert [item["tool_use_id"] for item in answer["content"]] == asked


def test_request_shape(make_agent):
    agent, client = make_agent(response(text("Hola")))

    agent.reply("a", "Hola")

    [request] = client.requests
    assert set(request) == {"model", "max_tokens", "system", "tools", "messages"}
    assert request["model"] == "claude-sonnet-5-5"
    assert request["max_tokens"] == 16000
    assert request["tools"] == TOOL_DEFINITIONS
    assert request["messages"] == [{"role": "user", "content": "Hola"}]


def test_an_explicit_effort_is_sent_with_every_request(db_path):
    client = FakeClient(
        response(tool_use("search_faq", {"query": "hours"})), response(text("Listo"))
    )
    agent = Agent(client, Toolbox(db_path), "system", effort="low")

    agent.reply("a", "Horario")

    assert [r["output_config"] for r in client.requests] == [{"effort": "low"}] * 2


def test_system_prompt_comes_from_the_policies_file(make_agent):
    agent, client = make_agent(response(text("Hola")))

    agent.reply("a", "Hola")

    policies = (REPO_ROOT / "POLICIES.md").read_text(encoding="utf-8").strip()
    assert policies in client.requests[0]["system"]


def test_empty_policies_file_is_rejected(tmp_path):
    empty = tmp_path / "POLICIES.md"
    empty.write_text("  \n", encoding="utf-8")

    with pytest.raises(ValueError):
        build_system_prompt(empty)


def test_runs_the_requested_tool_and_returns_its_result(make_agent):
    call = tool_use("lookup_order", {"order_id": "TS10236"})
    agent, client = make_agent(response(call), response(text("Tu pedido va en camino.")))

    reply = agent.reply("a", "¿Dónde está mi pedido TS10236?")

    assert reply.text == "Tu pedido va en camino."
    assert reply.stop_reason == "end_turn"
    assert [(c.name, c.arguments, c.is_error) for c in reply.tool_calls] == [
        ("lookup_order", {"order_id": "TS10236"}, False)
    ]
    [result] = client.requests[1]["messages"][-1]["content"]
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == call.id
    assert "is_error" not in result
    assert json.loads(result["content"])["order"]["status"] == "shipped"


def test_escalation_is_decided_by_the_model(make_agent, db_path):
    """Issue 2: a question that mentions refunds reaches the model and creates no ticket."""
    agent, client = make_agent(response(text("Yes, within 30 days.")))

    reply = agent.reply("a", "Do you offer refunds?")

    assert reply.text == "Yes, within 30 days."
    assert len(client.requests) == 1
    with connect(db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0


def test_parallel_tool_calls_answer_in_one_message(make_agent):
    first = tool_use("lookup_order", {"order_id": "TS10234"})
    second = tool_use("escalate_to_human", {"reason": "Producto roto en TS10234"})
    agent, client = make_agent(response(first, second), response(text("Listo")))

    reply = agent.reply("a", "Mis audífonos llegaron rotos")

    last = client.requests[1]["messages"][-1]
    assert [item["tool_use_id"] for item in last["content"]] == [first.id, second.id]
    assert [c.name for c in reply.tool_calls] == ["lookup_order", "escalate_to_human"]
    assert_well_formed(agent.history("a"))


def test_tool_error_goes_back_to_the_model(make_agent):
    bad = tool_use(
        "capture_lead", {"name": "Ana Prueba", "email": "ana.prueba", "inquiry": "Cotización"}
    )
    agent, client = make_agent(response(bad), response(text("¿Me confirmas tu correo?")))

    reply = agent.reply("a", "Quiero una cotización")

    [result] = client.requests[1]["messages"][-1]["content"]
    assert result["is_error"] is True
    assert "not valid" in result["content"]
    assert reply.text == "¿Me confirmas tu correo?"
    assert reply.tool_calls[0].is_error is True


def test_database_failure_does_not_crash_the_loop(tmp_path):
    client = FakeClient(
        response(tool_use("lookup_order", {"order_id": "TS10234"})),
        response(text("Ahora no puedo consultar pedidos.")),
    )
    agent = Agent(client, Toolbox(tmp_path / "missing.db"), "system")

    reply = agent.reply("a", "TS10234")

    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True
    assert reply.text == "Ahora no puedo consultar pedidos."


def test_stops_after_the_iteration_limit(make_agent):
    rounds = [response(tool_use("search_faq", {"query": "hours"})) for _ in range(6)]
    agent, client = make_agent(*rounds, response(text("Segundo turno")))

    reply = agent.reply("a", "Horario")

    assert MAX_TOOL_ITERATIONS == 5
    assert reply.limit_reached is True
    assert reply.text == TOOL_LIMIT_REPLY
    assert len(reply.tool_calls) == 5
    assert len(client.requests) == 6
    history = agent.history("a")
    assert_well_formed(history)
    assert history[-2]["content"][0]["is_error"] is True
    assert "not executed" in history[-2]["content"][0]["content"]

    # The session keeps working after the limit.
    assert agent.reply("a", "¿Sigues ahí?").text == "Segundo turno"
    assert_well_formed(agent.history("a"))


def test_answer_after_exactly_five_tool_rounds_is_delivered(make_agent):
    rounds = [response(tool_use("search_faq", {"query": "hours"})) for _ in range(5)]
    agent, _ = make_agent(*rounds, response(text("Listo")))

    reply = agent.reply("a", "Horario")

    assert reply.text == "Listo"
    assert reply.limit_reached is False


def test_calls_beyond_the_limit_have_no_side_effects(make_agent, db_path):
    searches = [response(tool_use("search_faq", {"query": "hours"})) for _ in range(5)]
    late = response(tool_use("escalate_to_human", {"reason": "tarde"}))
    agent, _ = make_agent(*searches, late)

    agent.reply("a", "Horario")

    with connect(db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0


def test_two_sessions_do_not_share_history(make_agent):
    """Issue 3: client B must receive nothing about client A."""
    agent, client = make_agent(
        response(text("Hola Ana")),
        response(text("No tengo ese dato")),
        response(text("Tu pedido es TS10238")),
    )

    agent.reply("client-a", "Me llamo Ana Prueba y mi pedido es TS10238.")
    agent.reply("client-b", "¿Cómo me llamo y cuál es mi pedido?")
    agent.reply("client-a", "¿Cuál es mi pedido?")

    assert client.requests[1]["messages"] == [
        {"role": "user", "content": "¿Cómo me llamo y cuál es mi pedido?"}
    ]
    assert "Ana" not in str(agent.history("client-b"))
    third = client.requests[2]["messages"]
    assert [m["role"] for m in third] == ["user", "assistant", "user"]
    assert "Cómo me llamo" not in str(third)


def test_concurrent_requests_of_one_session_do_not_interleave(make_agent):
    inside = threading.Event()
    release = threading.Event()

    def slow(request):
        inside.set()
        assert release.wait(5)
        return response(text("primera"))

    agent, _ = make_agent(slow, response(text("segunda")))
    first = threading.Thread(target=agent.reply, args=("a", "uno"))
    second = threading.Thread(target=agent.reply, args=("a", "dos"))

    first.start()
    assert inside.wait(5)
    second.start()
    second.join(0.2)
    assert second.is_alive()
    release.set()
    first.join(5)
    second.join(5)

    history = agent.history("a")
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    assert history[2]["content"] == "dos"


def test_thinking_blocks_are_stored_as_they_arrived(make_agent):
    first = response(
        thinking("", "sig-1"), tool_use("search_faq", {"query": "warranty"}), text("Reviso")
    )
    second = response(thinking("razonamiento privado", "sig-2"), text("Un año de garantía."))
    agent, client = make_agent(first, second, response(text("De nada")))

    reply = agent.reply("a", "¿Tienen garantía?")

    assert reply.text == "Un año de garantía."
    assert "razonamiento" not in reply.text
    history = agent.history("a")
    assert history[1]["content"] == first.content
    assert history[3]["content"] == second.content
    assert [b.type for b in history[1]["content"]] == ["thinking", "tool_use", "text"]
    assert client.requests[1]["messages"][1]["content"] == first.content


def test_history_only_grows(make_agent):
    agent, client = make_agent(
        response(thinking(), tool_use("search_faq", {"query": "hours"})),
        response(text("uno")),
        response(text("dos")),
    )

    agent.reply("a", "primero")
    agent.reply("a", "segundo")

    sent = [request["messages"] for request in client.requests]
    for earlier, later in zip(sent, sent[1:]):
        assert later[: len(earlier)] == earlier
    assert len({request["system"] for request in client.requests}) == 1


def test_several_text_blocks_are_joined(make_agent):
    agent, _ = make_agent(response(text("Uno."), thinking(), text("Dos.")))

    assert agent.reply("a", "x").text == "Uno.\n\nDos."


def test_truncated_tool_call_is_not_executed(make_agent, db_path):
    cut = response(
        tool_use("escalate_to_human", {"reason": "Que"}), stop_reason="max_tokens"
    )
    agent, _ = make_agent(cut)

    reply = agent.reply("a", "Tengo una queja")

    assert reply.text == NO_ANSWER_REPLY
    assert reply.stop_reason == "max_tokens"
    assert reply.limit_reached is False
    assert reply.tool_calls == ()
    assert_well_formed(agent.history("a"))
    with connect(db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0


def test_truncated_text_is_returned(make_agent):
    agent, _ = make_agent(response(text("Respuesta a medi"), stop_reason="max_tokens"))

    assert agent.reply("a", "x").text == "Respuesta a medi"


def test_refusal_returns_a_fixed_reply_and_drops_the_partial_content(make_agent):
    agent, _ = make_agent(response(text("partial"), stop_reason="refusal"))

    reply = agent.reply("a", "x")

    assert reply.text == REFUSAL_REPLY
    history = agent.history("a")
    assert "partial" not in str(history)
    assert history[-1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": REFUSAL_REPLY}],
    }


def test_empty_response_gets_a_fixed_reply(make_agent):
    agent, _ = make_agent(response(stop_reason="end_turn"))

    assert agent.reply("a", "x").text == NO_ANSWER_REPLY
    assert_well_formed(agent.history("a"))


def test_only_thinking_gets_a_fixed_reply_and_keeps_the_block(make_agent):
    only = response(thinking(), stop_reason="max_tokens")
    agent, _ = make_agent(only)

    assert agent.reply("a", "x").text == NO_ANSWER_REPLY
    assert agent.history("a")[-1]["content"] == only.content


def test_api_failure_leaves_the_session_usable(make_agent):
    agent, client = make_agent(TimeoutError("slow"), response(text("Ya estoy")))

    with pytest.raises(TimeoutError):
        agent.reply("a", "uno")
    reply = agent.reply("a", "dos")

    assert reply.text == "Ya estoy"
    assert [m["content"] for m in client.requests[1]["messages"]] == ["uno", "dos"]

"""What the real SDK would send, captured by an in memory transport.

The base URL does not exist and the transport answers every request itself.
"""

import json

import httpx2
from anthropic import Anthropic, DefaultHttpxClient

from techstore_agent.agent import Agent
from techstore_agent.tools import TOOL_DEFINITIONS, Toolbox

THINKING = {"type": "thinking", "thinking": "", "signature": "opaque-signature=="}
CALL = {
    "type": "tool_use",
    "id": "toolu_01",
    "name": "lookup_order",
    "input": {"order_id": "TS10234"},
}
ANSWER = {"type": "text", "text": "Tu pedido fue entregado."}


def message(content, stop_reason):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def test_thinking_blocks_return_to_the_api_unchanged(db_path):
    replies = [message([THINKING, CALL], "tool_use"), message([ANSWER], "end_turn")]
    bodies = []

    def handler(request):
        assert request.url.host == "anthropic.invalid"
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=replies.pop(0))

    client = Anthropic(
        api_key="not-a-real-key",
        base_url="http://anthropic.invalid",
        max_retries=0,
        http_client=DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    agent = Agent(client, Toolbox(db_path), "system")

    reply = agent.reply("a", "¿Qué pasó con TS10234?")

    assert reply.text == "Tu pedido fue entregado."
    first, second = bodies
    assert first["model"] == "claude-sonnet-5-5"
    assert first["max_tokens"] == 16000
    assert first["tools"] == TOOL_DEFINITIONS
    for body in bodies:
        assert "tool_choice" not in body
        assert "thinking" not in body
    assert second["messages"][1] == {"role": "assistant", "content": [THINKING, CALL]}
    assert second["messages"][2]["content"][0]["tool_use_id"] == "toolu_01"

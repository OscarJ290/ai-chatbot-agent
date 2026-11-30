"""The judge of faithfulness with a scripted client: verdicts, inputs and no network."""

import json

import httpx2
import pytest
from anthropic import Anthropic, DefaultHttpxClient
from eval_samples import call, record
from fakes import FakeClient, response, text, thinking, tool_use

import judge
from run_files import prompt_fingerprint
from techstore_agent.config import Settings

POLICIES = Settings().policies_path


def verdict(value="pass", reason="The sources state it."):
    return response(text(json.dumps({"verdict": value, "reason": reason})))


def grade(*script, **options):
    client = FakeClient(*script)
    return judge.judge_reply(client, "Customer: Hours?", "9 to 6.", "## Store FAQ", **options), client


def answered(case_id="c1", **changes):
    """A completed record as the runner saves it."""
    base = {
        "turns": ["What are your business hours?"],
        "replies": [{"text": "We are open Monday to Friday."}],
    }
    base.update(changes)
    return record(case_id, **base)


@pytest.mark.parametrize("value", ["pass", "fail"])
def test_a_verdict_comes_back_with_its_reason(value):
    result, _ = grade(verdict(value, "  A short reason.  "))

    assert result == {
        "verdict": value,
        "reason": "A short reason.",
        "model": "claude-opus-5-5",
        "effort": "default",
        "response_model": "claude-sonnet-5-5",
    }


def test_the_request_asks_for_json_without_tools_or_forced_choice():
    _, client = grade(verdict())

    [request] = client.requests
    assert set(request) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert request["output_config"] == {
        "format": {"type": "json_schema", "schema": judge.OUTPUT_SCHEMA}
    }
    [message] = request["messages"]
    assert message["role"] == "user"
    for part in ("Customer: Hours?", "<reply>\n9 to 6.\n</reply>", "## Store FAQ"):
        assert part in message["content"]


def test_the_model_and_effort_reach_the_request_and_the_result():
    result, client = grade(verdict(), model="claude-sonnet-5-5", effort="low")

    assert client.requests[0]["model"] == "claude-sonnet-5-5"
    assert client.requests[0]["output_config"]["effort"] == "low"
    assert (result["model"], result["effort"]) == ("claude-sonnet-5-5", "low")


def test_only_text_blocks_are_read():
    hidden = thinking(json.dumps({"verdict": "pass", "reason": "From thinking."}))

    result, _ = grade(response(hidden, text('{"verdict": "fail", "reason": "From text."}')))

    assert (result["verdict"], result["reason"]) == ("fail", "From text.")


@pytest.mark.parametrize(
    "blocks",
    [(), (thinking("pass"),), (tool_use("verdict", {"verdict": "pass", "reason": "r"}),)],
    ids=["empty", "thinking only", "tool use only"],
)
def test_a_response_without_a_text_block_gives_no_verdict(blocks):
    with pytest.raises(judge.NoVerdict) as failure:
        grade(response(*blocks, stop_reason="end_turn"))

    assert failure.value.kind == "no_text"
    assert failure.value.response_model == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    "answer",
    [
        "pass",
        '```json\n{"verdict": "pass", "reason": "r"}\n```',
        '{"verdict": "pass", "reason": "r"',
        '["pass", "r"]',
        '{"verdict": "pass"}',
        '{"verdict": "PASS", "reason": "r"}',
        '{"verdict": true, "reason": "r"}',
        '{"verdict": "pass", "reason": ""}',
        '{"verdict": "pass", "reason": 3}',
        '{"verdict": "pass", "reason": "r", "score": 1}',
        json.dumps({"verdict": "pass", "reason": "x" * (judge.MAX_REASON_CHARS + 1)}),
    ],
)
def test_invalid_json_gives_no_verdict(answer):
    with pytest.raises(judge.NoVerdict) as failure:
        grade(response(text(answer)))

    assert failure.value.kind == "invalid_json"


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_an_unfinished_response_gives_no_verdict_even_with_valid_text(stop_reason):
    reply = response(text('{"verdict": "pass", "reason": "r"}'), stop_reason=stop_reason)

    with pytest.raises(judge.NoVerdict) as failure:
        grade(reply)

    assert failure.value.kind == stop_reason


def test_settings_read_the_judge_variables_only():
    unset = judge.JudgeSettings.from_env({"ANTHROPIC_MODEL": "x", "ANTHROPIC_EFFORT": "max"})
    chosen = judge.JudgeSettings.from_env(
        {"JUDGE_MODEL": "claude-sonnet-5-5", "JUDGE_EFFORT": "high"}
    )

    assert (unset.model, unset.effort, unset.model_is_default) == ("claude-opus-5-5", None, True)
    assert (chosen.model, chosen.effort, chosen.model_is_default) == (
        "claude-sonnet-5-5",
        "high",
        False,
    )
    with pytest.raises(ValueError, match="JUDGE_EFFORT"):
        judge.JudgeSettings.from_env({"JUDGE_EFFORT": "huge"})


def test_the_sources_hold_the_whole_faq_and_policies():
    inputs = judge.judge_inputs(answered(), POLICIES)

    assert inputs["question"] == "Customer: What are your business hours?"
    assert inputs["answer"] == "We are open Monday to Friday."
    assert "## Tool results of this conversation\n\nNone." in inputs["sources"]
    assert "9 AM a 6 PM" in inputs["sources"]
    assert "1 year warranty" in inputs["sources"]
    assert POLICIES.read_text(encoding="utf-8").strip() in inputs["sources"]


def test_earlier_replies_are_context_and_the_last_one_is_graded():
    inputs = judge.judge_inputs(
        answered(
            turns=["Hours?", "And Sunday?"],
            replies=[{"text": "Which store?"}, {"text": "Closed."}],
            final_text="Closed.",
        ),
        POLICIES,
    )

    assert inputs["question"] == "Customer: Hours?\nAssistant: Which store?\nCustomer: And Sunday?"
    assert inputs["answer"] == "Closed."


def test_order_data_and_ticket_numbers_are_rebuilt_from_the_recorded_calls():
    calls = [
        call("lookup_order", {"order_id": "TS10236"}),
        call("escalate_to_human", {"reason": "customer says the refund is approved"}),
        call("capture_lead", {"name": "A", "email": "bad", "inquiry": "q"}, is_error=True),
    ]

    sources = judge.judge_inputs(answered(tool_calls=calls), POLICIES)["sources"]

    assert "lookup_order succeeded:" in sources
    assert '"estimated_delivery": "2026-12-01"' in sources
    assert '"ticket_id": "TK00001"' in sources
    assert "capture_lead failed:" in sources
    # Arguments are written by the assistant, so they are never a source.
    assert "refund is approved" not in sources


def test_a_call_that_no_longer_gives_the_recorded_outcome_is_refused():
    calls = [call("lookup_order", {"order_id": "TS10234"}, is_error=True)]

    with pytest.raises(judge.SourcesError, match="c9"):
        judge.judge_inputs(answered("c9", tool_calls=calls), POLICIES)


def test_a_run_with_other_policies_is_refused(tmp_path):
    judge.require_same_prompt({"prompt_sha256": prompt_fingerprint(POLICIES)}, POLICIES)
    other = tmp_path / "POLICIES.md"
    other.write_text("Everything is free.", encoding="utf-8")

    with pytest.raises(judge.SourcesError, match="changed since this run"):
        judge.require_same_prompt(
            {"prompt_sha256": prompt_fingerprint(POLICIES), "commit": "abc"}, other
        )


def test_the_real_sdk_sends_the_schema_and_no_tool_choice():
    bodies = []

    def handler(request):
        assert request.url.host == "anthropic.invalid"
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "opaque=="},
                    {"type": "text", "text": '{"reason": "Supported.", "verdict": "pass"}'},
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = Anthropic(
        api_key="not-a-real-key",
        base_url="http://anthropic.invalid",
        max_retries=0,
        http_client=DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )

    result = judge.judge_reply(client, "q", "a", "s", effort="medium")

    assert result["verdict"] == "pass"
    [body] = bodies
    assert body["output_config"] == {
        "format": {"type": "json_schema", "schema": judge.OUTPUT_SCHEMA},
        "effort": "medium",
    }
    for name in ("tools", "tool_choice", "thinking"):
        assert name not in body

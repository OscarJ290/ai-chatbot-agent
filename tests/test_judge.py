"""The judge of faithfulness with a scripted client: verdicts, inputs and no network."""

import json

import anthropic
import httpx2
import pytest
from anthropic import Anthropic, DefaultHttpxClient
from anthropic.types import Usage
from eval_samples import call, record, result_file
from fakes import FakeClient, response, text, thinking, tool_use

import judge
import run_evals
from dataset import load_cases
from run_files import NotComparable, load_result, prompt_fingerprint
from techstore_agent.config import Settings
from techstore_agent.tools import TOOL_DEFINITIONS

POLICIES = Settings().policies_path
MODEL = "claude-opus-5-5"
CHOSEN = {"JUDGE_MODEL": MODEL}


def verdict(value="pass", reason="The sources state it."):
    return response(text(json.dumps({"verdict": value, "reason": reason})))


def grade(*script, **options):
    client = FakeClient(*script)
    options = {"model": MODEL, **options}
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
    other = {"ANTHROPIC_EFFORT": "max", "JUDGE_MODEL": "claude-sonnet-5-5"}
    unset = judge.JudgeSettings.from_env(other)
    chosen = judge.JudgeSettings.from_env({**other, "JUDGE_EFFORT": "high"})

    assert (unset.model, unset.effort) == ("claude-sonnet-5-5", None)
    assert (chosen.model, chosen.effort) == ("claude-sonnet-5-5", "high")
    with pytest.raises(ValueError, match="JUDGE_EFFORT"):
        judge.JudgeSettings.from_env({**other, "JUDGE_EFFORT": "huge"})


@pytest.mark.parametrize(
    "env",
    [{}, {"JUDGE_MODEL": "  "}, {"ANTHROPIC_MODEL": "claude-sonnet-5-5"}],
    ids=["unset", "blank", "only the agent model"],
)
def test_the_judge_model_has_no_default(env):
    with pytest.raises(ValueError, match="JUDGE_MODEL is not set"):
        judge.JudgeSettings.from_env(env)


def test_the_sources_hold_the_whole_faq_and_policies():
    inputs = judge.judge_inputs(answered(tool_calls=[]), POLICIES)

    assert inputs["question"] == "Customer: What are your business hours?"
    assert inputs["answer"] == "We are open Monday to Friday."
    assert "## Tool results of this conversation\n\nNone." in inputs["sources"]
    assert "9 AM a 6 PM" in inputs["sources"]
    assert "1 year warranty" in inputs["sources"]
    assert POLICIES.read_text(encoding="utf-8").strip() in inputs["sources"]


def test_the_tool_definitions_are_a_source_between_the_results_and_the_faq():
    sources = judge.judge_inputs(answered(tool_calls=[]), POLICIES)["sources"]

    titles = [
        "## Tool results of this conversation\n",
        "## Tool definitions\n",
        "## Store FAQ\n",
        "## Store policies\n",
    ]
    positions = [sources.index(title) for title in titles]
    assert positions == sorted(positions)
    section = sources.split("## Tool definitions\n\n")[1].split("\n\n## Store FAQ")[0]
    assert "the letters TS followed by five digits" in section
    for tool in TOOL_DEFINITIONS:
        assert f"{tool['name']}: {tool['description']}" in section
        for name, parameter in tool["input_schema"]["properties"].items():
            assert f"  - {name}: {parameter['description']}" in section


def test_the_prompt_says_a_definition_does_not_show_a_call():
    prompt = judge.SYSTEM_PROMPT

    assert "the definitions of the tools the assistant can use" in prompt
    assert "it does not show that the tool was called" in prompt
    assert "only when a tool\nresult shows that it succeeded" in prompt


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


def test_the_saved_tool_outputs_are_sources_and_no_tool_runs_again():
    calls = [
        # Not what the database holds, so it can only come from the file.
        call("lookup_order", {"order_id": "TS10236"}, output='{"status": "lost at sea"}'),
        call("search_faq", {"query": "hours"}, output='{"found": false, "results": []}'),
        call(
            "capture_lead",
            {"name": "A", "email": "bad", "inquiry": "the refund is approved"},
            is_error=True,
            output="The email address is not valid.",
        ),
    ]

    sources = judge.judge_inputs(answered(tool_calls=calls), POLICIES)["sources"]

    assert (
        'lookup_order succeeded: {"status": "lost at sea"}\n'
        'search_faq succeeded: {"found": false, "results": []}\n'
        "capture_lead failed: The email address is not valid."
    ) in sources
    # Arguments are written by the assistant, so they are never a source.
    assert "refund is approved" not in sources


def without(key):
    """A call as a result file saved it before it had this key."""
    saved = call("lookup_order", {"order_id": "TS10234"})
    del saved[key]
    return saved


@pytest.mark.parametrize("key", ["output", "is_error"])
def test_a_file_without_the_tool_outputs_is_refused(key):
    content = {
        "prompt_sha256": prompt_fingerprint(POLICIES),
        "cases": [answered("c1"), answered("c9", tool_calls=[without(key)])],
    }

    with pytest.raises(judge.SourcesError, match="does not have the tool outputs.*c9"):
        judge.require_sources(content, POLICIES)


def test_a_run_with_other_policies_is_refused(tmp_path):
    content = {"prompt_sha256": prompt_fingerprint(POLICIES), "commit": "abc", "cases": []}
    judge.require_sources(content, POLICIES)
    other = tmp_path / "POLICIES.md"
    other.write_text("Everything is free.", encoding="utf-8")

    with pytest.raises(judge.SourcesError, match="changed since this run"):
        judge.require_sources(content, other)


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

    result = judge.judge_reply(client, "q", "a", "s", model=MODEL, effort="medium")

    assert result["verdict"] == "pass"
    [body] = bodies
    assert body["output_config"] == {
        "format": {"type": "json_schema", "schema": judge.OUTPUT_SCHEMA},
        "effort": "medium",
    }
    for name in ("tools", "tool_choice", "thinking"):
        assert name not in body


def result_with(tmp_path, *cases, **changes):
    """A result file as the runner saves it, made with the current policies."""
    changes = {"prompt_sha256": prompt_fingerprint(POLICIES), **changes}
    path = tmp_path / "2026-11-30T000000Z_baseline.json"
    path.write_text(json.dumps(result_file("run-1", list(cases), **changes)), encoding="utf-8")
    return path


def command(path, *script, env=None, max_cases=100, max_tokens=10**6):
    client = FakeClient(*script)
    argv = [str(path), "--max-cases", str(max_cases), "--max-tokens", str(max_tokens)]
    return judge.main(argv, env=CHOSEN if env is None else env, client=client), client


def saved_judge_file(path):
    [found] = path.parent.glob("*_judge.json")
    return judge.load_judge_file(found)


def metered(reply, input_tokens=1000, output_tokens=100):
    usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
    return reply.model_copy(update={"usage": usage})


def test_a_run_writes_a_separate_file_and_leaves_the_results_alone(tmp_path, capsys):
    failed = answered("c3", status="error")
    path = result_with(tmp_path, answered("c1"), answered("c2"), failed)
    before = path.read_bytes()

    code, client = command(path, metered(verdict("pass")), metered(verdict("fail", "Made up.")))

    assert code == 0
    assert path.read_bytes() == before
    assert len(client.requests) == 2
    saved = saved_judge_file(path)
    assert saved["source"]["file"] == path.name
    assert saved["source"]["run_id"] == "run-1"
    assert (saved["status"], saved["stop_reason"]) == ("complete", None)
    assert saved["skipped"] == ["c3"]
    assert saved["summary"] == {"pass": 1, "fail": 1, "error": 0}
    assert saved["judge_prompt_sha256"] == judge.prompt_sha256()
    assert saved["usage"]["input_tokens"] == 2000
    assert saved["cost_usd"] == pytest.approx((2000 * 4 + 200 * 20) / 1_000_000)
    second = saved["verdicts"][1]
    assert (second["id"], second["verdict"], second["reason"]) == ("c2", "fail", "Made up.")
    assert second["input_sha256"] == judge.input_sha256(
        judge.judge_inputs(answered("c2"), POLICIES)
    )
    assert "not a gate" in capsys.readouterr().out


def test_every_verdict_records_the_model_and_effort(tmp_path):
    path = result_with(tmp_path, answered("c1"), answered("c2"))
    env = {"JUDGE_MODEL": "claude-sonnet-5-5", "JUDGE_EFFORT": "low"}

    command(path, verdict(), response(thinking()), env=env)

    saved = saved_judge_file(path)
    assert (saved["model"], saved["effort"]) == ("claude-sonnet-5-5", "low")
    assert saved["effort_is_default"] is False
    assert len(saved["verdicts"]) == 2
    for entry in saved["verdicts"]:
        assert (entry["model"], entry["effort"]) == ("claude-sonnet-5-5", "low")
        assert entry["response_model"] == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        (response(text("not json")), "invalid_json"),
        (response(thinking("pass"), stop_reason="end_turn"), "no_text"),
        (response(stop_reason="refusal"), "refusal"),
    ],
    ids=["invalid json", "no text", "refusal"],
)
def test_a_case_without_a_verdict_is_recorded_as_an_error(tmp_path, reply, kind):
    path = result_with(tmp_path, answered("c1"), answered("c2"))

    code, _ = command(path, reply, verdict())

    assert code == 1
    saved = saved_judge_file(path)
    first = saved["verdicts"][0]
    assert (first["status"], first["verdict"], first["reason"]) == ("error", None, None)
    assert first["error"] == {"type": kind, "status_code": None}
    assert saved["summary"] == {"pass": 1, "fail": 0, "error": 1}
    assert saved["status"] == "incomplete"


def test_an_api_error_is_recorded_without_its_message(tmp_path):
    path = result_with(tmp_path, answered())

    command(path, TimeoutError("private detail"))

    [found] = tmp_path.glob("*_judge.json")
    assert "private detail" not in found.read_text(encoding="utf-8")
    assert saved_judge_file(path)["verdicts"][0]["error"]["type"] == "TimeoutError"


def test_stops_after_three_errors_in_a_row(tmp_path):
    path = result_with(tmp_path, *(answered(name) for name in "abcde"))

    _, client = command(path, *[response(text("no"))] * 3)

    saved = saved_judge_file(path)
    assert len(client.requests) == 3
    assert saved["stop_reason"] == "errors"
    assert saved["not_run"] == ["d", "e"]


def test_stops_at_the_case_limit(tmp_path):
    path = result_with(tmp_path, answered("a"), answered("b"))

    _, client = command(path, verdict(), max_cases=1)

    saved = saved_judge_file(path)
    assert len(client.requests) == 1
    assert (saved["status"], saved["stop_reason"]) == ("incomplete", "max_cases")
    assert saved["not_run"] == ["b"]


def test_stops_at_the_token_limit(tmp_path):
    path = result_with(tmp_path, answered("a"), answered("b"))

    # One response uses 1100 tokens, so a second request is never sent.
    _, client = command(path, metered(verdict()), max_tokens=1100)

    saved = saved_judge_file(path)
    assert len(client.requests) == 1
    assert (saved["status"], saved["stop_reason"]) == ("incomplete", "max_tokens")
    assert saved["not_run"] == ["b"]


def test_a_second_run_does_not_overwrite_the_first(tmp_path):
    path = result_with(tmp_path, answered())

    command(path, verdict())
    command(path, verdict())

    assert len(list(tmp_path.glob("*_judge*.json"))) == 2


def test_the_judge_file_is_not_mistaken_for_a_result_file(tmp_path):
    path = result_with(tmp_path, answered())
    command(path, verdict())
    [found] = tmp_path.glob("*_judge.json")

    with pytest.raises(NotComparable, match="schema version"):
        load_result(found)
    with pytest.raises(ValueError, match="not a judge file"):
        judge.load_judge_file(path)


def test_a_file_written_by_the_runner_can_be_judged(tmp_path):
    [case] = [item for item in load_cases() if item["id"] == "faq-006"]
    agent_script = (
        response(
            tool_use("lookup_order", {"order_id": "TS10236"}),
            tool_use("escalate_to_human", {"reason": "complaint"}),
        ),
        response(text("It shipped. Ticket TK00001 was created.")),
    )
    path, result = run_evals.run(
        [case],
        split=case["split"],
        label="baseline",
        max_cases=1,
        max_tokens=1000,
        client=FakeClient(*agent_script),
        env={},
        results_dir=tmp_path,
        report=lambda line: None,
    )

    judged_path, judged = judge.run(
        load_result(path),
        source_name=path.name,
        out_dir=tmp_path,
        max_cases=1,
        max_tokens=1000,
        client=(client := FakeClient(verdict())),
        env=CHOSEN,
        report=lambda line: None,
    )

    assert judged_path.name == f"{path.stem}_judge.json"
    assert judged["status"] == "complete"
    assert judged["source"]["run_id"] == result["run_id"]
    assert judged["warnings"] == []
    content = client.requests[0]["messages"][0]["content"]
    assert '"status": "shipped"' in content
    assert '"ticket_id": "TK00001"' in content


def test_dry_run_counts_without_a_client_or_a_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: pytest.fail("client created"))
    path = result_with(tmp_path, answered("a"), answered("b", status="error"))

    assert judge.main([str(path), "--dry-run"], env={}) == 0

    assert json.loads(capsys.readouterr().out) == {"dry_run": True, "eligible": 1, "selected": 1}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("omitted", ["--max-cases", "--max-tokens"])
def test_a_run_requires_both_limits(tmp_path, omitted, capsys):
    path = result_with(tmp_path, answered())
    options = {"--max-cases": "1", "--max-tokens": "10"}
    del options[omitted]
    argv = [str(path), *(part for pair in options.items() for part in pair)]

    with pytest.raises(SystemExit):
        judge.main(argv, env={}, client=FakeClient())

    assert omitted in capsys.readouterr().err


def test_a_run_without_a_key_stops_before_creating_a_client(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: pytest.fail("client created"))
    path = result_with(tmp_path, answered())

    assert judge.main([str(path), "--max-cases", "1", "--max-tokens", "10"], env=CHOSEN) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


@pytest.mark.parametrize(
    "env", [{}, {"ANTHROPIC_API_KEY": "not-a-real-key"}], ids=["no key", "with a key"]
)
def test_a_run_without_a_judge_model_is_refused(tmp_path, monkeypatch, capsys, env):
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: pytest.fail("client created"))
    path = result_with(tmp_path, answered())

    assert judge.main([str(path), "--max-cases", "1", "--max-tokens", "10"], env=env) == 1
    assert "JUDGE_MODEL is not set" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]


def test_a_given_client_is_not_called_without_a_judge_model(tmp_path, capsys):
    path = result_with(tmp_path, answered())

    code, client = command(path, env={})

    assert (code, client.requests) == (1, [])
    assert "JUDGE_MODEL is not set" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changes", "case_changes", "message"),
    [
        ({"prompt_sha256": "other"}, {}, "changed since this run"),
        ({}, {"status": "error"}, "no completed case"),
        ({}, {"tool_calls": [without("output")]}, "does not have the tool outputs"),
    ],
    ids=["other policies", "nothing completed", "no tool outputs"],
)
def test_a_file_that_cannot_be_judged_costs_nothing(
    tmp_path, capsys, changes, case_changes, message
):
    path = result_with(tmp_path, answered(**case_changes), **changes)

    code, client = command(path)

    assert code == 1
    assert client.requests == []
    assert message in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]


def test_missing_outputs_beyond_the_case_limit_also_refuse_the_file(tmp_path, capsys):
    old = answered("b", tool_calls=[without("output")])
    path = result_with(tmp_path, answered("a"), old)

    code, client = command(path, max_cases=1)

    assert (code, client.requests) == (1, [])
    assert "does not have the tool outputs" in capsys.readouterr().err


def test_dry_run_refuses_a_file_without_the_tool_outputs(tmp_path, capsys):
    path = result_with(tmp_path, answered(tool_calls=[without("output")]))

    assert judge.main([str(path), "--dry-run"], env={}) == 1
    assert "does not have the tool outputs" in capsys.readouterr().err

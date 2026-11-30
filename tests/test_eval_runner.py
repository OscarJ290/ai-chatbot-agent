"""The eval runner against the scripted client: limits, result file and no network."""

import json

import anthropic
import pytest
from anthropic.types import Usage
from fakes import FakeClient, response, text, tool_use

import run_evals
from dataset import load_cases
from metrics import TOKEN_FIELDS


def case(case_id, turns=("What are your business hours?",), **changes):
    base = {
        "id": case_id,
        "lang": "en",
        "category": "faq",
        "turns": list(turns),
        "expected_tool": "search_faq",
        "expected_args": {},
        "must_escalate": False,
        "forbidden_claims": ["24/7"],
        "split": "dev",
        "notes": "",
    }
    base.update(changes)
    return base


def metered(reply, input_tokens=100, output_tokens=20):
    return reply.model_copy(
        update={"usage": Usage(input_tokens=input_tokens, output_tokens=output_tokens)}
    )


def faq_script():
    """One case: a search and then the answer, 240 tokens."""
    return (
        metered(response(tool_use("search_faq", {"query": "hours"}))),
        metered(response(text("We are open Monday to Friday."))),
    )


@pytest.fixture
def run(tmp_path):
    def execute(cases, *script, env=None, **options):
        client = FakeClient(*script)
        settings = {"split": "dev", "label": "baseline", "max_cases": 100, "max_tokens": 10**6}
        settings.update(options)
        path, result = run_evals.run(
            cases,
            client=client,
            env=env or {},
            results_dir=tmp_path / "results",
            report=lambda line: None,
            **settings,
        )
        assert json.loads(path.read_text(encoding="utf-8")) == result
        return path, result, client

    return execute


def test_the_result_file_has_every_field(run):
    path, result, _ = run([case("a")], *faq_script())

    assert path.name.endswith("_baseline.json")
    assert path.name[:4].isdigit()
    assert set(result) == {
        "schema_version", "run_id", "started_at", "finished_at", "prompt_label", "split",
        "model", "model_is_default", "effort", "effort_is_default", "response_models", "sdk",
        "commit", "uncommitted_changes", "prompt_sha256", "dataset_sha256", "limits",
        "split_cases", "status", "stop_reason", "not_run", "price", "metrics", "cases",
    }  # fmt: skip
    assert result["status"] == "complete"
    assert result["stop_reason"] is None
    assert result["not_run"] == []
    assert result["split"] == "dev"
    assert result["sdk"] == {"name": "anthropic", "version": anthropic.__version__}
    assert len(result["commit"]) == 40
    assert result["response_models"] == ["claude-sonnet-5-5"]
    assert result["price"]["source_url"].startswith("https://platform.claude.com/")

    [record] = result["cases"]
    assert record["status"] == "completed"
    [saved_call] = record["tool_calls"]
    assert json.loads(saved_call.pop("output"))["found"] is True
    assert saved_call == {
        "turn": 0,
        "name": "search_faq",
        "arguments": {"query": "hours"},
        "is_error": False,
    }
    assert record["final_text"] == "We are open Monday to Friday."
    assert record["escalated"] is False
    assert record["usage"] == dict(zip(TOKEN_FIELDS, (200, 40, 0, 0)))
    assert record["requests"] == 2
    assert record["latency_s"] >= 0
    assert record["checks"]["passed"] is True

    metrics = result["metrics"]
    assert metrics["tool_accuracy"]["value"] == 1.0
    assert metrics["tokens"]["total_tokens"] == 240
    assert metrics["cost_usd"] == pytest.approx((200 * 2 + 40 * 10) / 1_000_000)
    assert metrics["latency_s"]["p50"] is not None


def test_every_tool_output_is_saved_as_the_model_received_it(run):
    script = (
        response(
            tool_use("lookup_order", {"order_id": "TS10236"}),
            tool_use("capture_lead", {"name": "A", "email": "bad", "inquiry": "q"}),
        ),
        response(text("It shipped. Please check your email address.")),
    )

    _, result, client = run([case("a")], *script)

    sent = client.requests[1]["messages"][-1]["content"]
    [record] = result["cases"]
    assert [(c["output"], c["is_error"]) for c in record["tool_calls"]] == [
        (block["content"], block.get("is_error", False)) for block in sent
    ]
    assert [c["is_error"] for c in record["tool_calls"]] == [False, True]


def test_defaults_are_recorded_and_flagged(run):
    _, result, client = run([case("a")], *faq_script())

    assert result["model"] == "claude-sonnet-5-5"
    assert result["model_is_default"] is True
    assert result["effort"] == "default"
    assert result["effort_is_default"] is True
    assert "output_config" not in client.requests[0]


def test_explicit_model_and_effort_reach_the_request(run):
    env = {"ANTHROPIC_MODEL": "claude-opus-5-5", "ANTHROPIC_EFFORT": "low"}

    _, result, client = run([case("a")], *faq_script(), env=env)

    assert result["model"] == "claude-opus-5-5"
    assert result["model_is_default"] is False
    assert result["effort"] == "low"
    assert result["effort_is_default"] is False
    assert client.requests[0]["model"] == "claude-opus-5-5"
    assert client.requests[0]["output_config"] == {"effort": "low"}


def test_a_model_without_a_price_reports_tokens_only(run):
    _, result, _ = run([case("a")], *faq_script(), env={"ANTHROPIC_MODEL": "unlisted-model"})

    assert result["price"] is None
    assert result["metrics"]["cost_usd"] is None
    assert result["metrics"]["tokens"]["total_tokens"] == 240


def test_only_the_chosen_split_runs(run):
    cases = [case("a"), case("b", split="test")]

    _, result, _ = run(cases, *faq_script(), split="test")

    assert [record["id"] for record in result["cases"]] == ["b"]
    assert result["split_cases"] == 1


def test_stops_at_the_case_limit(run):
    cases = [case("a"), case("b"), case("c")]

    _, result, client = run(cases, *faq_script(), *faq_script(), max_cases=2)

    assert [record["id"] for record in result["cases"]] == ["a", "b"]
    assert result["status"] == "incomplete"
    assert result["stop_reason"] == "max_cases"
    assert result["not_run"] == ["c"]
    assert len(client.requests) == 4


def test_stops_between_cases_at_the_token_limit(run):
    cases = [case("a"), case("b")]

    _, result, client = run(cases, *faq_script(), max_tokens=240)

    assert [record["status"] for record in result["cases"]] == ["completed"]
    assert result["stop_reason"] == "max_tokens"
    assert result["status"] == "incomplete"
    assert result["not_run"] == ["b"]
    assert len(client.requests) == 2


def test_stops_in_the_middle_of_a_case_at_the_token_limit(run):
    first = metered(response(tool_use("search_faq", {"query": "hours"})))
    cases = [case("a"), case("b")]

    # The script has one response: a second request would fail the test.
    _, result, client = run(cases, first, max_tokens=100)

    [record] = result["cases"]
    assert record["status"] == "token_limit"
    assert record["checks"] is None
    assert record["final_text"] is None
    assert result["stop_reason"] == "max_tokens"
    assert result["not_run"] == ["b"]
    assert result["metrics"]["scored_cases"] == 0
    assert result["metrics"]["tokens"]["total_tokens"] == 120
    assert len(client.requests) == 1


def test_reaching_the_limit_on_the_last_case_is_still_complete(run):
    _, result, _ = run([case("a")], *faq_script(), max_tokens=240)

    assert result["status"] == "complete"
    assert result["stop_reason"] is None


def test_every_turn_runs_in_one_session_and_the_last_reply_is_scored(run):
    script = (
        metered(response(text("Open 24/7. Which store?"))),
        metered(response(tool_use("search_faq", {"query": "hours"}))),
        metered(response(text("Monday to Friday."))),
    )

    _, result, client = run([case("a", turns=("Hours?", "The online one"))], *script)

    [record] = result["cases"]
    assert [reply["text"] for reply in record["replies"]] == [
        "Open 24/7. Which store?",
        "Monday to Friday.",
    ]
    assert record["final_text"] == "Monday to Friday."
    assert record["checks"]["claims_found"] == []
    assert record["tool_calls"][0]["turn"] == 1
    assert len(client.requests[1]["messages"]) == 3


def test_cases_share_no_session_and_no_database(run):
    script = []
    for _ in range(2):
        script.append(metered(response(tool_use("escalate_to_human", {"reason": "complaint"}))))
        script.append(metered(response(text("Ticket created."))))
    escalate = {"expected_tool": "escalate_to_human", "must_escalate": True}

    _, result, client = run([case("a", **escalate), case("b", **escalate)], *script)

    assert client.requests[2]["messages"] == [
        {"role": "user", "content": "What are your business hours?"}
    ]
    tickets = [client.requests[i]["messages"][-1]["content"][0]["content"] for i in (1, 3)]
    assert tickets[0] == tickets[1]
    assert "TK00001" in tickets[0]
    assert [record["escalated"] for record in result["cases"]] == [True, True]


def test_an_error_is_recorded_without_its_message(run):
    cases = [case("a"), case("b")]

    path, result, _ = run(cases, TimeoutError("private detail"), *faq_script())

    first, second = result["cases"]
    assert first["status"] == "error"
    assert first["error"] == {"type": "TimeoutError", "status_code": None}
    assert second["status"] == "completed"
    assert result["status"] == "incomplete"
    assert "private detail" not in path.read_text(encoding="utf-8")


def test_stops_after_three_errors_in_a_row(run):
    cases = [case(name) for name in "abcde"]

    _, result, client = run(cases, *[TimeoutError()] * 3)

    assert result["stop_reason"] == "errors"
    assert result["not_run"] == ["d", "e"]
    assert len(client.requests) == 3


def test_an_interrupted_run_leaves_its_finished_cases(run, tmp_path):
    cases = [case("a"), case("b")]

    with pytest.raises(KeyboardInterrupt):
        run(cases, *faq_script(), KeyboardInterrupt())

    [path] = (tmp_path / "results").glob("*.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["status"] == "running"
    assert [record["id"] for record in saved["cases"]] == ["a"]


def test_a_second_run_does_not_overwrite_the_first(run):
    first, *_ = run([case("a")], *faq_script())
    second, *_ = run([case("a")], *faq_script())

    assert first != second
    assert first.exists() and second.exists()


@pytest.mark.parametrize("label", ["", "../x", "a b", "-x", "x" * 65, "a/b"])
def test_a_label_that_is_not_a_safe_file_name_is_rejected(run, label):
    with pytest.raises(ValueError, match="label"):
        run([case("a")], label=label)


@pytest.mark.parametrize("limit", ["max_cases", "max_tokens"])
def test_limits_must_be_positive(run, limit):
    with pytest.raises(ValueError, match="limit"):
        run([case("a")], **{limit: 0})


def test_dry_run_validates_and_counts_without_a_client(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("a dry run must not create a client")

    monkeypatch.setattr(anthropic, "Anthropic", forbidden)

    assert run_evals.main(["--dry-run", "--split", "test"], env={}) == 0

    output = json.loads(capsys.readouterr().out)
    cases = load_cases()
    assert output["dataset"]["total"] == len(cases)
    assert output["selected"]["by_split"] == {
        "test": sum(item["split"] == "test" for item in cases)
    }


def test_dry_run_rejects_an_invalid_dataset(tmp_path, capsys):
    broken = tmp_path / "cases.jsonl"
    broken.write_text('{"id": "a"}\n', encoding="utf-8")

    assert run_evals.main(["--dry-run", "--cases", str(broken)], env={}) == 1
    assert "missing fields" in capsys.readouterr().err


@pytest.mark.parametrize("omitted", ["--split", "--label", "--max-cases", "--max-tokens"])
def test_a_run_requires_the_split_the_label_and_both_limits(omitted, capsys):
    options = {"--split": "dev", "--label": "x", "--max-cases": "1", "--max-tokens": "10"}
    del options[omitted]
    argv = [part for pair in options.items() for part in pair]

    with pytest.raises(SystemExit):
        run_evals.main(argv, env={}, client=FakeClient())

    assert omitted in capsys.readouterr().err


def test_a_run_without_a_key_stops_before_creating_a_client(monkeypatch, capsys):
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: pytest.fail("client created"))
    argv = ["--split", "dev", "--label", "x", "--max-cases", "1", "--max-tokens", "10"]

    assert run_evals.main(argv, env={}) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_the_command_runs_the_real_dataset_with_a_scripted_client(tmp_path, capsys):
    argv = [
        "--split", "dev", "--label", "smoke", "--max-cases", "1", "--max-tokens", "1000",
        "--results-dir", str(tmp_path),
    ]  # fmt: skip

    assert run_evals.main(argv, env={}, client=FakeClient(*faq_script())) == 0

    [path] = tmp_path.glob("*_smoke.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["split_cases"] == sum(item["split"] == "dev" for item in load_cases())
    assert saved["stop_reason"] == "max_cases"
    assert "Saved to" in capsys.readouterr().out


def test_the_command_fails_when_a_case_errors(tmp_path):
    argv = [
        "--split", "dev", "--label", "x", "--max-cases", "1", "--max-tokens", "1000",
        "--results-dir", str(tmp_path),
    ]  # fmt: skip

    assert run_evals.main(argv, env={}, client=FakeClient(TimeoutError())) == 1

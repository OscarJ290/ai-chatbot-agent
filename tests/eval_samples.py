"""Synthetic case records and result files with values that are easy to check by hand."""


def call(name, arguments=None, is_error=False, output='{"found": true}'):
    return {"name": name, "arguments": arguments or {}, "is_error": is_error, "output": output}


def record(case_id="c1", **changes):
    """A completed case that passes: a question answered from the FAQ."""
    base = {
        "id": case_id,
        "lang": "en",
        "category": "faq",
        "expected_tool": "search_faq",
        "expected_args": {},
        "must_escalate": False,
        "forbidden_claims": [],
        "status": "completed",
        "tool_calls": [call("search_faq", {"query": "hours"})],
        "final_text": "We are open Monday to Friday.",
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 100,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
        "latency_s": 1.0,
    }
    base.update(changes)
    return base


def result_file(run_id, cases, **changes):
    """The content of a complete result file."""
    base = {
        "schema_version": 1,
        "run_id": run_id,
        "prompt_label": "baseline",
        "split": "test",
        "model": "claude-sonnet-5-5",
        "effort": "default",
        "response_models": ["claude-sonnet-5-5"],
        "sdk": {"name": "anthropic", "version": "2.14.0"},
        "commit": "a" * 40,
        "uncommitted_changes": False,
        "prompt_sha256": "baseline",
        "dataset_sha256": "cases",
        "status": "complete",
        "stop_reason": None,
        "price": None,
        "cases": cases,
    }
    base.update(changes)
    return base


def escalation_record(case_id, did, **changes):
    """A case that requires escalation, with or without a ticket."""
    calls = [call("escalate_to_human", {"reason": "complaint"})] if did else []
    return record(
        case_id,
        expected_tool="escalate_to_human",
        must_escalate=True,
        tool_calls=calls,
        **changes,
    )

"""Variance and comparison on example result files, including the refusals."""

import json

import pytest
from eval_samples import call, record, result_file
from fakes import FakeClient, response, text, tool_use

import compare_runs
import run_evals
import variance
from run_files import NotComparable


def run_of(run_id, passing, *, latency=1.0, **changes):
    """Four cases; the first `passing` of them call the right tool."""
    cases = [
        record(
            f"c{i}",
            tool_calls=[call("search_faq")] if i < passing else [],
            latency_s=latency,
        )
        for i in range(4)
    ]
    return result_file(run_id, cases, **changes)


def three_runs(**changes):
    return [
        ("one.json", run_of("r1", 2, latency=1.0, **changes)),
        ("two.json", run_of("r2", 2, latency=1.2, **changes)),
        ("three.json", run_of("r3", 3, latency=1.1, **changes)),
    ]


def save(folder, name, content):
    path = folder / name
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_variance_reports_mean_and_range():
    report = variance.variance(three_runs())

    accuracy = report["metrics"]["tool_accuracy"]
    assert accuracy["values"] == [0.5, 0.5, 0.75]
    assert accuracy["mean"] == pytest.approx(7 / 12)
    assert (accuracy["min"], accuracy["max"], accuracy["range"]) == (0.5, 0.75, 0.25)
    assert report["metrics"]["latency_p50_s"]["range"] == pytest.approx(0.2)
    assert report["metrics"]["total_tokens"]["range"] == 0
    assert report["warnings"] == []


def test_a_metric_without_a_denominator_stays_empty():
    report = variance.variance(three_runs())

    assert report["metrics"]["escalation_recall"] == {
        "values": [None, None, None],
        "mean": None,
        "min": None,
        "max": None,
        "range": None,
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model", "claude-opus-5-5", "different model"),
        ("effort", "low", "different effort"),
        ("split", "dev", "different split"),
        ("dataset_sha256", "other", "different cases"),
        ("prompt_sha256", "other", "different prompt"),
        ("status", "incomplete", "did not score the whole split"),
        ("run_id", "r1", "same run"),
    ],
)
def test_variance_refuses_runs_that_do_not_match(field, value, message):
    runs = three_runs()
    runs[2][1][field] = value

    with pytest.raises(NotComparable, match=message):
        variance.variance(runs)


def test_variance_needs_three_runs():
    with pytest.raises(NotComparable, match="exactly 3"):
        variance.variance(three_runs()[:2])


def test_variance_warns_about_a_different_commit():
    runs = three_runs()
    runs[1][1]["commit"] = "b" * 40

    assert variance.variance(runs)["warnings"] == ["the runs have a different code commit"]


def test_compare_lists_fixed_and_broken_cases():
    observed = variance.variance(three_runs())
    a = result_file("a", [record("x", tool_calls=[]), record("y"), record("z")])
    b = result_file(
        "b",
        [record("x"), record("y", tool_calls=[call("escalate_to_human")]), record("z")],
        prompt_sha256="candidate",
        prompt_label="candidate",
    )

    report = compare_runs.compare(("a.json", a), ("b.json", b), observed)

    assert report["fixed"] == [{"id": "x", "was_failing": ["tool choice"]}]
    assert report["broken"] == [{"id": "y", "now_failing": ["tool choice", "escalation"]}]
    assert report["warnings"] == []


@pytest.mark.parametrize(
    ("passing_b", "verdict"),
    [(4, "improvement"), (3, "within range"), (2, "within range"), (0, "regression")],
)
def test_a_difference_counts_only_beyond_the_observed_range(passing_b, verdict):
    # The observed range of tool accuracy is 0.25 and A scores 0.5.
    observed = variance.variance(three_runs())
    b = run_of("b", passing_b, prompt_sha256="candidate")

    report = compare_runs.compare(("a", run_of("a", 2)), ("b", b), observed)

    assert report["metrics"]["tool_accuracy"]["verdict"] == verdict
    assert report["metrics"]["escalation_recall"]["verdict"] == "not comparable"


def test_for_latency_a_smaller_value_is_the_improvement():
    observed = variance.variance(three_runs())
    faster = run_of("b", 2, latency=0.5, prompt_sha256="candidate")

    report = compare_runs.compare(("a", run_of("a", 2)), ("b", faster), observed)

    assert report["metrics"]["latency_p50_s"]["verdict"] == "improvement"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model", "claude-opus-5-5", "different model"),
        ("effort", "low", "different effort"),
        ("split", "dev", "different split"),
        ("dataset_sha256", "other", "different cases"),
        ("status", "incomplete", "did not score the whole split"),
    ],
)
def test_compare_refuses_runs_that_do_not_match(field, value, message):
    observed = variance.variance(three_runs())
    b = run_of("b", 2, prompt_sha256="candidate")
    b[field] = value

    with pytest.raises(NotComparable, match=message):
        compare_runs.compare(("a", run_of("a", 2)), ("b", b), observed)


def test_compare_refuses_a_variance_report_of_another_configuration():
    observed = variance.variance(three_runs(effort="low"))

    with pytest.raises(NotComparable, match="different effort"):
        compare_runs.compare(("a", run_of("a", 2)), ("b", run_of("b", 3)), observed)


def test_compare_refuses_a_variance_report_of_a_third_prompt():
    observed = variance.variance(three_runs(prompt_sha256="third"))

    with pytest.raises(NotComparable, match="neither A nor B"):
        compare_runs.compare(("a", run_of("a", 2)), ("b", run_of("b", 3)), observed)


def test_compare_warns_when_both_prompts_are_the_same():
    observed = variance.variance(three_runs())

    report = compare_runs.compare(("a", run_of("a", 2)), ("b", run_of("b", 3)), observed)

    assert report["warnings"] == ["A and B used the same prompt and tool definitions"]


def test_commands_print_the_reports_and_the_refusals(tmp_path, capsys):
    paths = [save(tmp_path, name, content) for name, content in three_runs()]
    saved = tmp_path / "variance.json"

    assert variance.main([*map(str, paths), "--out", str(saved)]) == 0
    assert "tool_accuracy" in capsys.readouterr().out

    a = save(tmp_path, "a.json", run_of("a", 2))
    b = save(tmp_path, "b.json", run_of("b", 4, prompt_sha256="candidate"))
    assert compare_runs.main([str(a), str(b), "--variance", str(saved)]) == 0
    output = capsys.readouterr().out
    assert "Fixed in B: 2 of 4 cases" in output
    assert "improvement" in output

    other = save(tmp_path, "other.json", run_of("o", 4, model="claude-opus-5-5"))
    assert compare_runs.main([str(a), str(other), "--variance", str(saved)]) == 1
    assert "Refusing to compare: different model" in capsys.readouterr().err
    assert variance.main([str(paths[0]), str(paths[1]), str(other)]) == 1
    assert "different model" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["{broken", "[]", '{"schema_version": 99}'])
def test_a_file_that_is_not_a_result_is_refused(tmp_path, capsys, content):
    bad = tmp_path / "bad.json"
    bad.write_text(content, encoding="utf-8")

    assert variance.main([str(bad)] * 3) == 1
    assert "bad.json" in capsys.readouterr().err


def test_files_written_by_the_runner_can_be_compared(tmp_path):
    case = {
        "id": "a",
        "lang": "en",
        "category": "faq",
        "turns": ["Hours?"],
        "expected_tool": "search_faq",
        "expected_args": {},
        "must_escalate": False,
        "forbidden_claims": [],
        "split": "test",
        "notes": "",
    }

    def run(label, env=None):
        client = FakeClient(
            response(tool_use("search_faq", {"query": "hours"})), response(text("Mon to Fri."))
        )
        path, _ = run_evals.run(
            [case],
            split="test",
            label=label,
            max_cases=1,
            max_tokens=100,
            client=client,
            env=env or {},
            results_dir=tmp_path,
            report=lambda line: None,
        )
        return path

    paths = [run("baseline") for _ in range(3)]
    saved = tmp_path / "variance.json"
    assert variance.main([*map(str, paths), "--out", str(saved)]) == 0
    assert compare_runs.main([str(paths[0]), str(run("b")), "--variance", str(saved)]) == 0
    low = run("c", {"ANTHROPIC_EFFORT": "low"})
    assert compare_runs.main([str(paths[0]), str(low), "--variance", str(saved)]) == 1

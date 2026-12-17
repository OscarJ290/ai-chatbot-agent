"""Agreement between a person and the judge, with kappa values that are known by hand."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import FakeClient, response, text
from test_calibration_select import dev_records, results_path

import judge
from calibration import agreement
from calibration import select as selection

SCRIPT = Path(agreement.__file__)


def pairs(both_pass, person_pass_only, judge_pass_only, both_fail):
    """Pairs of (person, judge) from the four cells of the confusion table."""
    return (
        [("pass", "pass")] * both_pass
        + [("pass", "fail")] * person_pass_only
        + [("fail", "pass")] * judge_pass_only
        + [("fail", "fail")] * both_fail
    )


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        ((30, 0, 0, 10), 1.0),
        # Independent graders: agreement equals what chance gives.
        ((10, 10, 10, 10), 0.0),
        ((36, 4, 9, 1), 0.0),
        # Observed 0.7, chance 0.5.
        ((20, 5, 10, 15), 0.4),
        # Observed 0.8, chance 0.5.
        ((16, 4, 4, 16), 0.6),
        ((0, 20, 20, 0), -1.0),
        # One grader uses a single grade: chance agreement is the share of the other.
        ((30, 0, 10, 0), 0.0),
        ((30, 10, 0, 0), 0.0),
    ],
)
def test_kappa_of_known_tables(cells, expected):
    assert agreement.cohen_kappa(pairs(*cells)) == expected


@pytest.mark.parametrize(
    "sample", [pairs(40, 0, 0, 0), pairs(0, 0, 0, 40), pairs(1, 0, 0, 0), []]
)
def test_a_single_class_leaves_kappa_undefined_without_dividing_by_zero(sample):
    assert agreement.cohen_kappa(sample) is None


def sample_of(cells):
    """Grades, manifest and judge file whose pairs fill the four cells."""
    table = pairs(*cells)
    names = [f"c{number}" for number in range(len(table))]
    manifest = {
        "source": {"run_id": "run-1"},
        "cases": [{"id": name, "input_sha256": f"hash-{name}"} for name in names],
    }
    judged = {
        "judge_run_id": "j",
        "model": "claude-opus-5-5",
        "effort": "default",
        "judge_prompt_sha256": "p",
        "source": {"run_id": "run-1"},
        "verdicts": [
            {
                "id": name,
                "status": "judged",
                "verdict": verdict,
                "reason": f"because {name}",
                "input_sha256": f"hash-{name}",
            }
            for name, (_, verdict) in zip(names, table)
        ],
    }
    grades = {name: grade for name, (grade, _) in zip(names, table)}
    return grades, manifest, judged


def test_the_report_has_agreement_kappa_and_disagreements():
    report = agreement.compare(*sample_of((20, 5, 10, 15)), threshold=0.6)

    assert report["percent_agreement"] == pytest.approx(70.0)
    assert report["kappa"] == 0.4
    assert report["confusion"] == {
        "oscar_pass_judge_pass": 20,
        "oscar_pass_judge_fail": 5,
        "oscar_fail_judge_pass": 10,
        "oscar_fail_judge_fail": 15,
    }
    assert len(report["disagreements"]) == 15
    assert report["disagreements"][0] == {
        "id": "c20",
        "oscar": "pass",
        "judge": "fail",
        "reason": "because c20",
    }
    assert report["fit_for_gate"] is False
    assert "below the threshold 0.6" in report["why"]


@pytest.mark.parametrize(("threshold", "fit"), [(0.6, True), (0.61, False), (0.2, True)])
def test_the_judge_is_fit_only_when_kappa_reaches_the_threshold(threshold, fit):
    report = agreement.compare(*sample_of((16, 4, 4, 16)), threshold=threshold)

    assert report["fit_for_gate"] is fit


def test_a_single_class_is_not_fit_even_with_total_agreement():
    report = agreement.compare(*sample_of((40, 0, 0, 0)), threshold=0.6)

    assert report["percent_agreement"] == 100.0
    assert report["kappa"] is None
    assert report["fit_for_gate"] is False
    assert "undefined" in report["why"]


def test_a_reply_without_a_verdict_makes_the_judge_not_fit():
    grades, manifest, judged = sample_of((30, 0, 0, 10))
    judged["verdicts"][0].update(status="error", verdict=None, reason=None)

    report = agreement.compare(grades, manifest, judged, threshold=0.6)

    assert report["missing"] == ["c0"]
    assert (report["graded"], report["compared"]) == (40, 39)
    assert report["kappa"] == 1.0
    assert report["fit_for_gate"] is False


def test_a_judge_file_of_another_run_is_refused():
    grades, manifest, judged = sample_of((1, 0, 0, 1))
    judged["source"]["run_id"] = "run-2"

    with pytest.raises(ValueError, match="different runs"):
        agreement.compare(grades, manifest, judged, threshold=0.6)


def test_a_verdict_about_other_inputs_is_refused():
    grades, manifest, judged = sample_of((1, 0, 0, 1))
    judged["verdicts"][1]["input_sha256"] = "other"

    with pytest.raises(ValueError, match="c1"):
        agreement.compare(grades, manifest, judged, threshold=0.6)


def write_grades(path, rows, header=("id", "oscar_grade"), delimiter=","):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter=delimiter)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_grades_are_read_ignoring_case_and_spaces(tmp_path, delimiter):
    path = write_grades(
        tmp_path / "g.csv", [("a", " Pass "), ("b", "FAIL")], delimiter=delimiter
    )

    assert agreement.read_grades(path, ["a", "b"]) == {"a": "pass", "b": "fail"}


def test_grades_survive_a_file_saved_with_another_encoding(tmp_path):
    path = tmp_path / "g.csv"
    path.write_bytes("id,pregunta,oscar_grade\r\na,¿Envían?,pass\r\n".encode("cp1252"))

    assert agreement.read_grades(path, ["a"]) == {"a": "pass"}


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("a", "pass"), ("b", "")], "Check: b"),
        ([("a", "pass"), ("b", "yes")], "Check: b"),
        ([("a", "pass")], "ids differ"),
        ([("a", "pass"), ("a", "pass")], "ids differ"),
        ([("a", "pass"), ("b", "fail"), ("c", "fail")], "ids differ"),
    ],
)
def test_incomplete_or_altered_grades_are_refused(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        agreement.read_grades(write_grades(tmp_path / "g.csv", rows), ["a", "b"])


def test_grades_without_the_needed_columns_are_refused(tmp_path):
    path = write_grades(tmp_path / "g.csv", [("a", "pass")], header=("id", "grade"))

    with pytest.raises(ValueError, match="oscar_grade"):
        agreement.read_grades(path, ["a"])


def calibration_round(tmp_path, judge_says):
    """Select 40 replies, grade them and judge them with a scripted client.

    The person fails every fourth reply. `judge_says` turns a grade into a verdict.
    """
    source = results_path(tmp_path, dev_records())
    out = tmp_path / "to_grade.csv"
    assert selection.main([str(source), "--out", str(out)], env={}) == 0
    with out.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    grades = {}
    for number, row in enumerate(rows):
        row["oscar_grade"] = grades[row["id"]] = "fail" if number % 4 == 0 else "pass"
    with out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=selection.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    # The judge grades the whole run in file order.
    script = [
        response(
            text(
                json.dumps(
                    {
                        "verdict": judge_says(grades.get(item["id"], "pass")),
                        "reason": "Scripted.",
                    }
                )
            )
        )
        for item in dev_records()
    ]
    argv = [str(source), "--max-cases", str(len(dev_records())), "--max-tokens", "100000"]
    env = {"JUDGE_MODEL": "claude-opus-5-5"}
    assert judge.main(argv, env=env, client=FakeClient(*script)) == 0
    [judged] = tmp_path.glob("*_judge.json")
    return out, judged


def test_a_whole_round_with_a_judge_that_agrees(tmp_path, capsys):
    grades, judged = calibration_round(tmp_path, lambda grade: grade)
    report_path = tmp_path / "agreement.json"

    code = agreement.main([str(judged), "--grades", str(grades), "--out", str(report_path)])

    assert code == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert (report["compared"], report["kappa"], report["fit_for_gate"]) == (40, 1.0, True)
    assert report["judge"]["model"] == "claude-opus-5-5"
    output = capsys.readouterr().out
    assert "Agreement: 100.0%" in output
    assert "meets the threshold" in output


def test_a_whole_round_with_a_judge_that_passes_everything(tmp_path, capsys):
    grades, judged = calibration_round(tmp_path, lambda grade: "pass")

    assert agreement.main([str(judged), "--grades", str(grades)]) == 1

    output = capsys.readouterr().out
    assert "Agreement: 75.0%" in output
    assert "Cohen's kappa: 0.000" in output
    assert "below the threshold 0.6" in output
    assert "NOT FIT" in output


def test_the_threshold_can_be_changed(tmp_path):
    grades, judged = calibration_round(tmp_path, lambda grade: "pass")

    assert agreement.main([str(judged), "--grades", str(grades), "--threshold", "0"]) == 0


@pytest.mark.parametrize("raw", ["2", "-1.5", "nan", "high"])
def test_a_threshold_outside_the_range_of_kappa_is_rejected(raw):
    with pytest.raises(SystemExit):
        agreement.main(["j.json", "--threshold", raw])


def test_ungraded_replies_stop_the_report(tmp_path, capsys):
    source = results_path(tmp_path, dev_records())
    out = tmp_path / "to_grade.csv"
    selection.main([str(source), "--out", str(out)], env={})

    assert agreement.main([str(tmp_path / "none.json"), "--grades", str(out)]) == 1
    assert "pass or fail in every row" in capsys.readouterr().err


def test_the_script_runs_from_the_command_line():
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    assert "--threshold" in done.stdout

"""Choosing the replies to grade: the seed, the balance and the files written."""

import csv
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from eval_samples import record, result_file

import judge
from calibration import select as selection
from dataset import load_cases, select_split
from run_files import prompt_fingerprint
from techstore_agent.config import Settings

POLICIES = Settings().policies_path
SCRIPTS = Path(selection.__file__).parent


def completed(case, **changes):
    """A record of one dataset case with a made up reply."""
    return record(
        case["id"],
        lang=case["lang"],
        category=case["category"],
        turns=case["turns"],
        replies=[{"text": f"Reply {turn}"} for turn in range(len(case["turns"]))],
        tool_calls=[],
        final_text=f"Reply to {case['id']}",
        **changes,
    )


def dev_records():
    return [completed(case) for case in select_split(load_cases(), "dev")]


def results(records, **changes):
    changes = {"prompt_sha256": prompt_fingerprint(POLICIES), "split": "dev", **changes}
    return result_file("run-1", records, **changes)


def results_path(tmp_path, records, **changes):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(results(records, **changes), ensure_ascii=False), encoding="utf-8")
    return path


def ids(records):
    return [item["id"] for item in records]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_the_same_seed_gives_the_same_choice_in_any_order():
    records = dev_records()
    shuffled = records.copy()
    random.Random(1).shuffle(shuffled)

    first = ids(selection.choose(records, 40, seed=7))

    assert ids(selection.choose(records, 40, seed=7)) == first
    assert ids(selection.choose(shuffled, 40, seed=7)) == first
    assert len(set(first)) == 40


def test_another_seed_gives_another_choice():
    records = dev_records()

    assert set(ids(selection.choose(records, 40, seed=1))) != set(
        ids(selection.choose(records, 40, seed=2))
    )


@pytest.mark.parametrize("seed", range(10))
def test_the_choice_is_balanced_by_category_and_language(seed):
    records = dev_records()
    available = Counter(item["category"] for item in records)

    chosen = selection.choose(records, 40, seed=seed)

    categories = Counter(item["category"] for item in chosen)
    assert set(categories) == set(available)
    # A category gets less than the others only when it has no more cases.
    most = max(categories.values())
    for name, count in categories.items():
        assert count >= most - 1 or count == available[name]
    languages = Counter(item["lang"] for item in chosen)
    assert len(languages) == 3
    assert max(languages.values()) - min(languages.values()) <= 3


def test_too_few_completed_cases_is_an_error():
    with pytest.raises(ValueError, match="40 replies are needed and the file has 2"):
        selection.choose(dev_records()[:2], 40, seed=1)


def test_the_files_to_grade(tmp_path, capsys):
    records = dev_records()
    out = tmp_path / "grades" / "to_grade.csv"

    assert selection.main([str(results_path(tmp_path, records)), "--out", str(out)], env={}) == 0

    assert out.read_bytes().startswith(b"\xef\xbb\xbf")
    rows = read_rows(out)
    assert len(rows) == 40
    assert list(rows[0]) == ["id", "pregunta", "respuesta", "fuentes", "oscar_grade"]
    assert {row["oscar_grade"] for row in rows} == {""}
    manifest = json.loads(selection.manifest_path(out).read_text(encoding="utf-8"))
    assert [case["id"] for case in manifest["cases"]] == [row["id"] for row in rows]
    assert manifest["seed"] == selection.DEFAULT_SEED
    assert manifest["source"] == {"file": "run.json", "run_id": "run-1", "split": "dev"}
    assert sum(manifest["by_lang"].values()) == 40
    by_id = {item["id"]: item for item in records}
    first = judge.judge_inputs(by_id[rows[0]["id"]], POLICIES)
    assert rows[0]["pregunta"].replace("\r\n", "\n") == first["question"]
    assert rows[0]["respuesta"] == first["answer"]
    assert rows[0]["fuentes"].replace("\r\n", "\n") == first["sources"]
    assert manifest["cases"][0]["input_sha256"] == judge.input_sha256(first)
    assert "oscar_grade" in capsys.readouterr().out


def test_unfinished_cases_are_never_chosen(tmp_path):
    records = dev_records()
    records[0] = {**records[0], "status": "error"}
    out = tmp_path / "to_grade.csv"

    selection.write_sample(
        results(records), source_name="r", out=out, count=59, seed=1, policies=POLICIES
    )

    assert records[0]["id"] not in [row["id"] for row in read_rows(out)]


@pytest.mark.parametrize("existing", ["to_grade.csv", "to_grade.json"])
def test_files_that_may_hold_grades_are_not_overwritten(tmp_path, capsys, existing):
    (tmp_path / existing).write_text("graded", encoding="utf-8")
    source = results_path(tmp_path, dev_records())

    code = selection.main([str(source), "--out", str(tmp_path / "to_grade.csv")], env={})

    assert code == 1
    assert (tmp_path / existing).read_text(encoding="utf-8") == "graded"
    assert "already exists" in capsys.readouterr().err
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([existing, "run.json"])


def test_a_reply_that_looks_like_a_formula_is_written_as_text(tmp_path):
    records = [completed(case) for case in load_cases()[:1]]
    records[0]["final_text"] = '=HYPERLINK("x")'
    out = tmp_path / "to_grade.csv"

    selection.write_sample(
        results(records), source_name="r", out=out, count=1, seed=1, policies=POLICIES
    )

    assert read_rows(out)[0]["respuesta"] == "'=HYPERLINK(\"x\")"


def test_a_run_with_other_policies_is_refused(tmp_path, capsys):
    source = results_path(tmp_path, dev_records(), prompt_sha256="other")
    out = tmp_path / "to_grade.csv"

    assert selection.main([str(source), "--out", str(out)], env={}) == 1
    assert "changed since this run" in capsys.readouterr().err
    assert not out.exists()


def test_a_run_without_the_tool_outputs_is_refused(tmp_path, capsys):
    records = dev_records()
    records[5]["tool_calls"] = [{"name": "search_faq", "arguments": {}, "is_error": False}]
    out = tmp_path / "to_grade.csv"

    assert selection.main([str(results_path(tmp_path, records)), "--out", str(out)], env={}) == 1
    assert "does not have the tool outputs" in capsys.readouterr().err
    assert not out.exists()


def test_the_script_runs_from_the_command_line(tmp_path):
    out = tmp_path / "to_grade.csv"
    source = results_path(tmp_path, dev_records())

    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "select.py"), str(source), "--out", str(out)],
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    assert len(read_rows(out)) == 40


def test_the_script_folder_does_not_hide_the_standard_select_module():
    code = (
        "import runpy, sys\n"
        "script = sys.argv[1]\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "runpy.run_path(script, run_name='loaded')\n"
        "sys.modules.pop('select', None)\n"
        "import select\n"
        "assert hasattr(select, 'select')\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS / "select.py"), str(SCRIPTS)],
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )

    assert done.returncode == 0, done.stderr

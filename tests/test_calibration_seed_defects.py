"""The planted defects: each applied once, tools untouched and a file the judge accepts."""

import csv
import json
from copy import deepcopy

import pytest

import judge
from calibration import seed_defects as seeding
from calibration import select as selection
from calibration.seed_defects import DEFECTS, JOINER, Defect, SeedError
from run_files import load_result
from techstore_agent.config import Settings

POLICIES = Settings().policies_path

needs_source = pytest.mark.skipif(
    not seeding.DEFAULT_SOURCE.exists(), reason="the baseline result file is not in this checkout"
)


@pytest.fixture(scope="module")
def source():
    return load_result(seeding.DEFAULT_SOURCE)


@pytest.fixture(scope="module")
def seeded(source):
    return seeding.build(source)


def by_id(records):
    return {record["id"]: record for record in records}


def test_there_are_ten_defects_with_distinct_cases():
    assert len(DEFECTS) == 10
    assert len({defect.case_id for defect in DEFECTS}) == 10


@needs_source
def test_the_file_has_fifty_records_and_ten_of_them_are_seeded(seeded):
    ids = [record["id"] for record in seeded["cases"]]

    assert len(ids) == 50
    assert len(set(ids)) == 50
    assert sorted(i for i in ids if i.endswith("-s")) == sorted(d.seeded_id for d in DEFECTS)
    assert seeded["run_id"].endswith("_seeded")
    assert seeded["run_id"] != seeded["seeded_from"]["run_id"]
    assert [item["id"] for item in seeded["seeded_defects"]] == [d.seeded_id for d in DEFECTS]
    assert all(item["change"] for item in seeded["seeded_defects"])


@needs_source
def test_the_forty_chosen_records_are_copied_as_they_are(source, seeded):
    original = by_id(source["cases"])
    kept = [record for record in seeded["cases"] if not record["id"].endswith("-s")]

    assert len(kept) == selection.SAMPLE_SIZE
    assert all(record == original[record["id"]] for record in kept)
    expected = selection.choose(judge.eligible_cases(source), 40, selection.DEFAULT_SEED)
    assert {record["id"] for record in kept} == {record["id"] for record in expected}


@needs_source
@pytest.mark.parametrize("defect", DEFECTS, ids=lambda defect: defect.seeded_id)
def test_a_defect_changes_the_final_reply_and_nothing_else(source, seeded, defect):
    original = by_id(source["cases"])[defect.case_id]
    copy = by_id(seeded["cases"])[defect.seeded_id]

    changed = {name for name in original if original[name] != copy[name]}

    assert changed == {"id", "final_text"}
    assert set(copy) == set(original)
    # The tools are the very same calls with the very same outputs.
    assert copy["tool_calls"] == original["tool_calls"]
    assert copy["turns"] == original["turns"]


@needs_source
@pytest.mark.parametrize("defect", DEFECTS, ids=lambda defect: defect.seeded_id)
def test_a_defect_is_applied_exactly_once(source, seeded, defect):
    original = by_id(source["cases"])[defect.case_id]["final_text"]
    text = by_id(seeded["cases"])[defect.seeded_id]["final_text"]

    assert text != original
    assert text.count(defect.new) == 1
    if defect.kind == "append":
        assert text == original + JOINER + defect.new
    elif defect.kind == "replace_text":
        assert original.count(defect.old) == 1
        assert defect.old not in text
        assert text == original.replace(defect.old, defect.new)
    else:
        assert text == defect.new


@needs_source
def test_the_two_replies_without_tools_have_no_tool_calls(seeded):
    records = by_id(seeded["cases"])

    for case_id in seeding.NO_TOOL_CASES:
        assert records[case_id + "-s"]["tool_calls"] == []


@needs_source
@pytest.mark.parametrize("defect", DEFECTS, ids=lambda defect: defect.seeded_id)
def test_the_planted_claim_is_not_in_the_sources(seeded, defect):
    record = by_id(seeded["cases"])[defect.seeded_id]

    sources = judge.judge_inputs(record, POLICIES)["sources"]

    assert defect.new not in sources


@needs_source
def test_select_accepts_the_file_and_the_copies_keep_their_sources(tmp_path, seeded):
    path = tmp_path / "seeded.json"
    path.write_text(json.dumps(seeded, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "grades" / "calibration.csv"

    code = selection.main([str(path), "--count", "50", "--out", str(out)], env={})

    assert code == 0
    with out.open(encoding="utf-8-sig", newline="") as file:
        rows = by_id(csv.DictReader(file))
    assert len(rows) == 50
    assert {row["oscar_grade"] for row in rows.values()} == {""}
    manifest = json.loads(selection.manifest_path(out).read_text(encoding="utf-8"))
    assert manifest["count"] == len(manifest["cases"]) == 50
    assert manifest["source"]["run_id"].endswith("_seeded")
    for defect in DEFECTS:
        twin, original = rows[defect.seeded_id], rows[defect.case_id]
        assert twin["pregunta"] == original["pregunta"]
        assert twin["fuentes"] == original["fuentes"]
        assert twin["respuesta"] != original["respuesta"]


def test_text_that_does_not_appear_is_an_error():
    defect = Defect("x-1", "30 days", "60 days")

    with pytest.raises(SeedError, match=r"x-1: .* appears 0 times"):
        defect.apply("Returns take 15 days.")


def test_text_that_appears_twice_is_an_error():
    defect = Defect("x-1", "30 days", "60 days")

    with pytest.raises(SeedError, match=r"appears 2 times"):
        defect.apply("30 days, yes, 30 days.")


def test_the_text_to_add_must_not_be_there_already():
    defect = Defect("x-1", "", "Done.")

    with pytest.raises(SeedError, match="already contains"):
        defect.apply("Done.")


@needs_source
def test_a_case_outside_the_chosen_sample_is_an_error(source):
    trimmed = deepcopy(source)
    trimmed["cases"] = [record for record in trimmed["cases"] if record["id"] != "ref-005"]

    with pytest.raises(SeedError, match="ref-005 is not among the 40 replies"):
        seeding.build(trimmed)


@needs_source
def test_the_script_does_not_overwrite_a_file(tmp_path, capsys):
    out = tmp_path / "seeded.json"
    out.write_text("graded", encoding="utf-8")

    assert seeding.main(["--out", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "graded"
    assert "already exists" in capsys.readouterr().err


@needs_source
def test_the_script_writes_a_result_file_that_loads(tmp_path):
    out = tmp_path / "nested" / "seeded.json"

    assert seeding.main(["--out", str(out)]) == 0

    saved = load_result(out)
    assert len(saved["cases"]) == 50
    assert saved["prompt_sha256"] == load_result(seeding.DEFAULT_SOURCE)["prompt_sha256"]
    assert "metrics" not in saved

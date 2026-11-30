"""Compares the grades of a person with the verdicts of the judge. No API call.

Reports the share of equal grades and Cohen's kappa. The judge is fit to be used as a gate
only when every graded reply has a verdict and kappa reaches the threshold.
"""

import sys
from pathlib import Path

# The folder of this script holds select.py, which must not hide the standard module.
if not __package__:
    _HERE = Path(__file__).resolve().parent
    sys.path = [str(_HERE.parent)] + [
        entry for entry in sys.path if Path(entry or ".").resolve() != _HERE
    ]

import argparse
import csv
import json
from collections import Counter

from calibration.select import CALIBRATION_SCHEMA_VERSION, DEFAULT_OUT, manifest_path
from judge import VERDICTS, load_judge_file
from run_files import save_json

DEFAULT_THRESHOLD = 0.6


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Agreement between two graders beyond what chance would give.

    None when it is undefined: there are no pairs, or both graders gave one and the same
    grade to everything, so chance agreement is already total.
    """
    total = len(pairs)
    equal = sum(first == second for first, second in pairs)
    first_counts = Counter(first for first, _ in pairs)
    second_counts = Counter(second for _, second in pairs)
    # Both terms are whole numbers, scaled by total squared, so there is no rounding.
    chance = sum(count * second_counts[grade] for grade, count in first_counts.items())
    possible = total * total - chance
    return (equal * total - chance) / possible if possible else None


def compare(grades: dict, manifest: dict, judged: dict, threshold: float) -> dict:
    """The agreement report. `grades` maps each case id to the grade of the person."""
    if judged["source"]["run_id"] != manifest["source"]["run_id"]:
        raise ValueError("The judge file and the grades come from different runs.")
    verdicts = {
        entry["id"]: entry for entry in judged["verdicts"] if entry["status"] == "judged"
    }
    pairs, missing, disagreements = [], [], []
    for case in manifest["cases"]:
        case_id = case["id"]
        entry = verdicts.get(case_id)
        if entry is None:
            missing.append(case_id)
            continue
        if entry["input_sha256"] != case["input_sha256"]:
            raise ValueError(
                f"Case {case_id}: the judge and the person did not see the same question, "
                "reply and sources."
            )
        pair = (grades[case_id], entry["verdict"])
        pairs.append(pair)
        if pair[0] != pair[1]:
            disagreements.append(
                {"id": case_id, "oscar": pair[0], "judge": pair[1], "reason": entry["reason"]}
            )
    kappa = cohen_kappa(pairs)
    fit = not missing and kappa is not None and kappa >= threshold
    if missing:
        why = f"{len(missing)} graded replies have no verdict of the judge."
    elif kappa is None:
        why = (
            "Kappa is undefined because the person and the judge gave one and the same grade "
            "to every reply, so agreement beyond chance cannot be measured."
        )
    elif fit:
        why = f"Kappa {kappa:.3f} reaches the threshold {threshold}."
    else:
        why = f"Kappa {kappa:.3f} is below the threshold {threshold}."
    counts = Counter(pairs)
    return {
        "source": manifest["source"],
        "judge": {
            name: judged[name]
            for name in ("judge_run_id", "model", "effort", "judge_prompt_sha256")
        },
        "graded": len(manifest["cases"]),
        "compared": len(pairs),
        "missing": missing,
        "percent_agreement": (
            100 * (len(pairs) - len(disagreements)) / len(pairs) if pairs else None
        ),
        "kappa": kappa,
        "confusion": {
            f"oscar_{person}_judge_{model}": counts[(person, model)]
            for person in VERDICTS
            for model in VERDICTS
        },
        "disagreements": disagreements,
        "threshold": threshold,
        "fit_for_gate": fit,
        "why": why,
    }


def read_grades(path: Path, expected: list[str]) -> dict:
    """The grade of every expected case. Every one of them must be pass or fail."""
    # Only the ids and the grades are read, both plain ASCII, so the encoding that a
    # spreadsheet chose for the accents of the other columns does not matter.
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as file:
        header = file.readline()
        file.seek(0)
        # Some regional settings save CSV files with semicolons.
        delimiter = ";" if ";" in header and "," not in header else ","
        reader = csv.DictReader(file, delimiter=delimiter)
        if not {"id", "oscar_grade"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: the columns id and oscar_grade are required.")
        rows = [(row["id"], (row["oscar_grade"] or "").strip().lower()) for row in reader]
    found = [case_id for case_id, _ in rows]
    if Counter(found) != Counter(expected):
        raise ValueError(f"{path}: the ids differ from the sample that was selected.")
    ungraded = [case_id for case_id, grade in rows if grade not in VERDICTS]
    if ungraded:
        raise ValueError(
            f"{path}: oscar_grade must be pass or fail in every row. Check: "
            f"{', '.join(ungraded)}."
        )
    return dict(rows)


def load_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: cannot read the file: {error}") from None
    version = manifest.get("calibration_schema_version") if isinstance(manifest, dict) else None
    if version != CALIBRATION_SCHEMA_VERSION:
        raise ValueError(f"{path}: not a calibration file written by select.py")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Returns 0 only when the judge is fit to be used as a gate."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("judge_file", type=Path, help="A file written by judge.py")
    parser.add_argument("--grades", type=Path, default=DEFAULT_OUT, help="The graded CSV file")
    parser.add_argument("--threshold", type=_threshold, default=DEFAULT_THRESHOLD)
    parser.add_argument("--out", type=Path, help="Also save the report as JSON")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(manifest_path(args.grades))
        grades = read_grades(args.grades, [case["id"] for case in manifest["cases"]])
        report = compare(grades, manifest, load_judge_file(args.judge_file), args.threshold)
        if args.out:
            save_json(args.out, report)
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1

    judge = report["judge"]
    print(f"Judge: model {judge['model']}, effort {judge['effort']}")
    print(f"Compared {report['compared']} of {report['graded']} graded replies")
    if report["percent_agreement"] is not None:
        print(f"Agreement: {report['percent_agreement']:.1f}%")
    kappa = report["kappa"]
    print(f"Cohen's kappa: {'undefined' if kappa is None else f'{kappa:.3f}'}")
    for name, count in report["confusion"].items():
        print(f"  {name}: {count}")
    for item in report["disagreements"]:
        print(f"  {item['id']}: oscar {item['oscar']}, judge {item['judge']}: {item['reason']}")
    if report["missing"]:
        print(f"Without a verdict: {', '.join(report['missing'])}")
    print(report["why"])
    if report["fit_for_gate"]:
        print("The judge meets the threshold for use as a gate.")
        return 0
    print("The judge is NOT FIT to be used as a gate.")
    return 1


def _threshold(raw: str) -> float:
    value = float(raw)
    # Kappa lies between -1 and 1. This also rejects nan.
    if not -1 <= value <= 1:
        raise argparse.ArgumentTypeError("must be a number from -1 to 1")
    return value


if __name__ == "__main__":
    sys.exit(main())

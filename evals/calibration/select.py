"""Chooses the replies a person grades to calibrate the judge. No API call.

Writes a CSV file with an empty `oscar_grade` column and, next to it, a JSON file that ties
every row to its run and to the exact question, reply and sources.
"""

import sys
from pathlib import Path

# This file is named like a standard library module. When it runs as a script, its folder
# comes first in sys.path and would hide the real `select` from every later import.
if not __package__:
    _HERE = Path(__file__).resolve().parent
    sys.path = [str(_HERE.parent)] + [
        entry for entry in sys.path if Path(entry or ".").resolve() != _HERE
    ]

import argparse
import csv
import hashlib
import os
from collections import Counter
from collections.abc import Mapping

from judge import eligible_cases, input_sha256, judge_inputs, require_same_prompt
from run_files import NotComparable, load_result, positive, save_json
from techstore_agent.config import Settings

SAMPLE_SIZE = 40
DEFAULT_SEED = 2026
COLUMNS = ("id", "pregunta", "respuesta", "fuentes", "oscar_grade")
CALIBRATION_SCHEMA_VERSION = 1
DEFAULT_OUT = Path(__file__).parent / "to_grade.csv"
# A spreadsheet reads a cell that starts with one of these as a formula.
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def choose(records: list[dict], count: int, seed: int) -> list[dict]:
    """`count` records spread evenly over categories and then over languages.

    The same records and seed give the same choice, in any input order.
    """
    if len(records) < count:
        raise ValueError(
            f"{count} replies are needed and the file has {len(records)} completed cases."
        )
    remaining = sorted(
        records,
        key=lambda record: hashlib.sha256(f"{seed}:{record['id']}".encode()).hexdigest(),
    )
    categories, languages = Counter(), Counter()
    chosen = []
    while len(chosen) < count:
        # Ties go to the first one in the seeded order.
        best = min(
            remaining,
            key=lambda record: (categories[record["category"]], languages[record["lang"]]),
        )
        remaining.remove(best)
        chosen.append(best)
        categories[best["category"]] += 1
        languages[best["lang"]] += 1
    return chosen


def manifest_path(grades: Path) -> Path:
    return grades.with_suffix(".json")


def write_sample(
    result: dict,
    *,
    source_name: str,
    out: Path,
    count: int,
    seed: int,
    policies: Path,
) -> dict:
    """Write the CSV file to grade and its JSON companion. Existing files are kept."""
    if out.suffix.lower() != ".csv":
        raise ValueError(f"The output must be a .csv file, got {out}.")
    companion = manifest_path(out)
    for path in (out, companion):
        if path.exists():
            raise ValueError(f"{path} already exists and may hold grades. Choose another --out.")
    require_same_prompt(result, policies)
    chosen = choose(eligible_cases(result), count, seed)
    rows, cases = [], []
    for record in chosen:
        inputs = judge_inputs(record, policies)
        rows.append(
            (
                record["id"],
                _cell(inputs["question"]),
                _cell(inputs["answer"]),
                _cell(inputs["sources"]),
                "",
            )
        )
        cases.append(
            {
                **{name: record[name] for name in ("id", "lang", "category")},
                "input_sha256": input_sha256(inputs),
            }
        )
    manifest = {
        "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
        "source": {
            "file": source_name,
            "run_id": result["run_id"],
            "split": result["split"],
        },
        "seed": seed,
        "count": count,
        "by_lang": dict(sorted(Counter(case["lang"] for case in cases).items())),
        "by_category": dict(sorted(Counter(case["category"] for case in cases).items())),
        "cases": cases,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # The byte order mark makes spreadsheets read the accents correctly.
    with out.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    save_json(companion, manifest)
    return manifest


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="A result file written by run_evals.py")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="CSV file to write")
    parser.add_argument("--count", type=positive, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    try:
        manifest = write_sample(
            load_result(args.results),
            source_name=args.results.name,
            out=args.out,
            count=args.count,
            seed=args.seed,
            policies=Settings.from_env(env).policies_path,
        )
    except (NotComparable, ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1

    print(f"{manifest['count']} replies to grade, seed {manifest['seed']}")
    for name in ("by_lang", "by_category"):
        print(f"  {name}: {manifest[name]}")
    print(f"Write pass or fail in the oscar_grade column of {args.out}")
    return 0


def _cell(text: str) -> str:
    return f"'{text}" if text.startswith(FORMULA_STARTS) else text


if __name__ == "__main__":
    sys.exit(main())

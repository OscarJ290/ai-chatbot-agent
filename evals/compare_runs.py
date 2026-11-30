"""Compares prompt A with prompt B, case by case and metric by metric.

A change counts as an improvement only when the difference is larger than the
range observed between repeated runs, taken from a report of variance.py.
"""

import argparse
import json
import sys
from pathlib import Path

from metrics import METRICS, score_case
from run_files import (
    MUST_MATCH,
    NotComparable,
    load_result,
    metric_values,
    require_complete_and_distinct,
    require_same,
    warnings_for,
)
from variance import number

# Absorbs floating point noise: a difference equal to the range does not exceed it.
TOLERANCE = 1e-9


def compare(first: tuple[str, dict], second: tuple[str, dict], observed: dict) -> dict:
    """`first` is the baseline A, `second` the candidate B, `observed` a variance report."""
    named = [first, second]
    require_same(named)
    require_complete_and_distinct(named)
    require_same([first, ("variance report", observed)], MUST_MATCH)
    (_, a), (_, b) = named
    if observed["prompt_sha256"] not in (a["prompt_sha256"], b["prompt_sha256"]):
        raise NotComparable(
            "Refusing to compare: the variance report was measured with a prompt that is "
            "neither A nor B."
        )

    before = {case["id"]: score_case(case) for case in a["cases"]}
    after = {case["id"]: score_case(case) for case in b["cases"]}
    if before.keys() != after.keys():
        raise NotComparable("Refusing to compare: the two files hold different case ids.")
    fixed, broken = [], []
    for case_id, old in before.items():
        new = after[case_id]
        if old["passed"] == new["passed"]:
            continue
        if new["passed"]:
            fixed.append({"id": case_id, "was_failing": _failures(old)})
        else:
            broken.append({"id": case_id, "now_failing": _failures(new)})

    values_a, values_b = metric_values(a), metric_values(b)
    metrics = {}
    for name, higher_is_better in METRICS.items():
        spread = observed["metrics"][name]["range"]
        old, new = values_a[name], values_b[name]
        delta = None if old is None or new is None else new - old
        if delta is None or spread is None:
            verdict = "not comparable"
        elif abs(delta) <= spread + TOLERANCE:
            verdict = "within range"
        else:
            verdict = "improvement" if (delta > 0) == higher_is_better else "regression"
        metrics[name] = {"a": old, "b": new, "delta": delta, "range": spread, "verdict": verdict}

    warnings = warnings_for(named)
    if a["prompt_sha256"] == b["prompt_sha256"]:
        warnings.append("A and B used the same prompt and tool definitions")
    return {
        "a": {"file": first[0], "prompt_label": a["prompt_label"]},
        "b": {"file": second[0], "prompt_label": b["prompt_label"]},
        "cases": len(before),
        "fixed": fixed,
        "broken": broken,
        "metrics": metrics,
        "warnings": warnings,
    }


def render(report: dict) -> str:
    lines = [
        f"A: {report['a']['prompt_label']} ({report['a']['file']})",
        f"B: {report['b']['prompt_label']} ({report['b']['file']})",
        f"\nFixed in B: {len(report['fixed'])} of {report['cases']} cases",
        *(f"  {row['id']}: was failing {', '.join(row['was_failing'])}" for row in report["fixed"]),
        f"Broken in B: {len(report['broken'])} of {report['cases']} cases",
        *(f"  {row['id']}: now failing {', '.join(row['now_failing'])}" for row in report["broken"]),
        f"\n{'metric':<22}{'A':>12}{'B':>12}{'delta':>12}{'range':>12}  verdict",
    ]
    for name, row in report["metrics"].items():
        cells = "".join(f"{number(row[key]):>12}" for key in ("a", "b", "delta", "range"))
        lines.append(f"{name:<22}{cells}  {row['verdict']}")
    lines.extend(f"Warning: {warning}" for warning in report["warnings"])
    return "\n".join(lines)


def _failures(score: dict) -> list[str]:
    checks = (
        ("tool choice", not score["tool_correct"]),
        ("arguments", score["args_correct"] is False),
        ("escalation", not score["escalation_correct"]),
        ("forbidden claim", bool(score["claims_found"])),
    )
    return [name for name, failed in checks if failed]


def _load_variance(path: Path) -> dict:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NotComparable(f"{path}: cannot read the file: {error}") from None
    if not isinstance(report, dict) or report.get("kind") != "variance":
        raise NotComparable(f"{path}: not a report saved by variance.py --out")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path, help="Result file of prompt A, the baseline")
    parser.add_argument("b", type=Path, help="Result file of prompt B, the candidate")
    parser.add_argument(
        "--variance", type=Path, required=True, help="Report saved by variance.py --out"
    )
    args = parser.parse_args(argv)

    try:
        report = compare(
            (str(args.a), load_result(args.a)),
            (str(args.b), load_result(args.b)),
            _load_variance(args.variance),
        )
    except NotComparable as error:
        print(error, file=sys.stderr)
        return 1
    print(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())

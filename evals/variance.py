"""Mean and range of every metric over three runs of one configuration."""

import argparse
import json
import sys
from pathlib import Path

from metrics import METRICS
from run_files import (
    MUST_MATCH,
    NotComparable,
    load_result,
    metric_values,
    require_complete_and_distinct,
    require_same,
    warnings_for,
)

RUNS = 3
SAME_CONFIGURATION = (*MUST_MATCH, ("prompt_sha256", "prompt or tool definitions"))


def variance(named: list[tuple[str, dict]]) -> dict:
    """The report for three (name, result) pairs, or NotComparable."""
    if len(named) != RUNS:
        raise NotComparable(f"Variance needs exactly {RUNS} result files, got {len(named)}.")
    require_same(named, SAME_CONFIGURATION)
    require_complete_and_distinct(named)

    values = [metric_values(result) for _, result in named]
    metrics = {}
    for name in METRICS:
        series = [run[name] for run in values]
        known = all(value is not None for value in series)
        metrics[name] = {
            "values": series,
            "mean": sum(series) / RUNS if known else None,
            "min": min(series) if known else None,
            "max": max(series) if known else None,
            "range": max(series) - min(series) if known else None,
        }
    first = named[0][1]
    return {
        "kind": "variance",
        **{key: first[key] for key, _ in SAME_CONFIGURATION},
        "prompt_labels": sorted({result["prompt_label"] for _, result in named}),
        "runs": [{"file": name, "run_id": result["run_id"]} for name, result in named],
        "metrics": metrics,
        "warnings": warnings_for(named),
    }


def render(report: dict) -> str:
    lines = [
        f"model {report['model']}, effort {report['effort']}, split {report['split']}, "
        f"prompt {', '.join(report['prompt_labels'])}, {RUNS} runs",
        f"{'metric':<22}{'mean':>12}{'min':>12}{'max':>12}{'range':>12}",
    ]
    for name, row in report["metrics"].items():
        cells = "".join(f"{number(row[key]):>12}" for key in ("mean", "min", "max", "range"))
        lines.append(f"{name:<22}{cells}")
    lines.extend(f"Warning: {warning}" for warning in report["warnings"])
    return "\n".join(lines)


def number(value: float | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int) or abs(value) >= 1000:
        return f"{value:.0f}"
    return f"{value:.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs=RUNS, type=Path, help="Three result files")
    parser.add_argument("--out", type=Path, help="Save the report, for compare_runs.py")
    args = parser.parse_args(argv)

    try:
        report = variance([(str(path), load_result(path)) for path in args.results])
    except NotComparable as error:
        print(error, file=sys.stderr)
        return 1
    print(render(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

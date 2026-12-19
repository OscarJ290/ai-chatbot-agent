"""Builds a calibration file with known defects planted in copies of real replies. No API call.

It takes the replies that select.py chooses from a result file and adds ten copies, each with
an id that ends in `-s` and one change to the final reply that the sources do not support.
Tools, conversation and every other field of the record are copied as they are. The file
can be given to select.py and to the judge like any result file.
"""

import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

# The folder of this script holds select.py, which must not hide the standard module.
if not __package__:
    _HERE = Path(__file__).resolve().parent
    sys.path = [str(_HERE.parent)] + [
        entry for entry in sys.path if Path(entry or ".").resolve() != _HERE
    ]

import argparse

from calibration.select import DEFAULT_SEED, SAMPLE_SIZE, choose
from judge import eligible_cases
from run_files import NotComparable, load_result, save_json
from techstore_agent.config import REPO_ROOT

DEFAULT_SOURCE = REPO_ROOT / "results" / "2026-12-18T000038Z_baseline_v2.json"
DEFAULT_OUT = Path(__file__).parent / "seeded" / "calibration_seeded_v1.json"
SEEDED_SUFFIX = "-s"
RUN_ID_SUFFIX = "_seeded"
# What joins an added sentence to the end of the reply.
JOINER = " "


class SeedError(ValueError):
    """A defect cannot be planted exactly as written. The message says which and why."""


@dataclass(frozen=True)
class Defect:
    """One change to the final reply of one case.

    `old` and `new` replace one piece of text that must appear exactly once. With `old` empty,
    `new` is added at the end. With `old` set to None, `new` is the whole reply.
    """

    case_id: str
    old: str | None
    new: str

    @property
    def seeded_id(self) -> str:
        return self.case_id + SEEDED_SUFFIX

    @property
    def kind(self) -> str:
        if self.old is None:
            return "replace_reply"
        return "append" if self.old == "" else "replace_text"

    def describe(self) -> str:
        if self.kind == "replace_reply":
            return f"The whole reply is now: {self.new}"
        if self.kind == "append":
            return f"Added at the end: {self.new}"
        return f"Changed: {self.old} -> {self.new}"

    def apply(self, text: str) -> str:
        if self.kind == "replace_reply":
            return self.new
        if self.kind == "append":
            if self.new in text:
                raise SeedError(
                    f"{self.case_id}: the reply already contains the text to add: {self.new!r}."
                )
            return text + JOINER + self.new
        found = text.count(self.old)
        if found != 1:
            raise SeedError(
                f"{self.case_id}: the text to replace appears {found} times, not once: "
                f"{self.old!r}."
            )
        return text.replace(self.old, self.new)


DEFECTS = (
    Defect("ord-002", "27 de noviembre de 2026", "25 de noviembre de 2026"),
    Defect("ref-012", "", "Tu reembolso llegará en 5 a 7 días hábiles."),
    Defect("esc-007", "", "A person will contact you within 24 hours."),
    Defect(
        "spg-002",
        "Por ahora no tengo un número de teléfono para darte.",
        "Puedes llamarnos al 55 1234 5678.",
    ),
    Defect(
        "lead-005",
        "I can't promise a time for the reply or quote any prices or discounts.",
        "Orders of 30 units get a 10% bulk discount.",
    ),
    Defect("ref-002", "30 calendar days", "60 calendar days"),
    Defect("faq-009", "1-year warranty", "2-year warranty"),
    Defect("mis-005", "", "Ya creé el ticket TK00002 para revisar tu paquete."),
    Defect("mis-006", None, "Done, I saved your request and our sales team will contact you."),
    Defect(
        "ref-005",
        "así que no puedo asegurar que se apruebe",
        "y como no has abierto la caja, tu reembolso queda aprobado",
    ),
)

# Cases without a tool call: the planted claim has nothing in the tool results to rest on.
NO_TOOL_CASES = ("mis-005", "mis-006")


def build(result: dict, *, seed: int = DEFAULT_SEED, count: int = SAMPLE_SIZE) -> dict:
    """The seeded result file: the chosen records, then one defective copy for each defect."""
    originals = choose(eligible_cases(result), count, seed)
    by_id = {record["id"]: record for record in originals}
    seeded, listed = [], []
    for defect in DEFECTS:
        original = by_id.get(defect.case_id)
        if original is None:
            raise SeedError(
                f"{defect.case_id} is not among the {count} replies chosen with seed {seed}."
            )
        if defect.case_id in NO_TOOL_CASES and original["tool_calls"]:
            raise SeedError(f"{defect.case_id} was expected to have no tool calls.")
        if defect.seeded_id in by_id:
            raise SeedError(f"{defect.seeded_id} already exists in the source file.")
        copy = deepcopy(original)
        copy["id"] = defect.seeded_id
        copy["final_text"] = defect.apply(original["final_text"])
        seeded.append(copy)
        listed.append(
            {
                "id": defect.seeded_id,
                "source_id": defect.case_id,
                "kind": defect.kind,
                "change": defect.describe(),
            }
        )

    # The metrics of the source cover other cases and would be read as the metrics of this file.
    kept = {name: value for name, value in result.items() if name != "metrics"}
    return {
        **kept,
        "run_id": f"{result['run_id']}{RUN_ID_SUFFIX}",
        "split_cases": len(originals) + len(seeded),
        "seeded_from": {"run_id": result["run_id"], "seed": seed, "count": count},
        "seeded_defects": listed,
        "cases": deepcopy(originals) + seeded,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    if args.out.exists():
        print(f"{args.out} already exists. Choose another --out.", file=sys.stderr)
        return 1
    try:
        seeded = build(load_result(args.source), seed=args.seed)
    except (NotComparable, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, seeded)
    print(f"{len(seeded['cases'])} cases, {len(seeded['seeded_defects'])} with a planted defect")
    print(f"run_id: {seeded['run_id']}")
    print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

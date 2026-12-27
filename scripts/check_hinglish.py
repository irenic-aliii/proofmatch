"""Run the real reader on Ali's Hinglish fixture and let Ali judge the English. Run: python scripts/check_hinglish.py"""

import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import common
from app.schemas import Brief
from common import stop

TYPES = ("negation", "code-switching", "amounts", "deliverables", "ambiguity")
MARKS = ["id", "expected", "reader_output", "mark"]
WORDS = "one two three four five six seven eight nine ten eleven twelve".split()


class Expected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meaning: str
    kind: Literal["must", "nice"] | None
    amount: int | None
    count: int | None
    languages: list[str]
    missing: list[str]


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    type: Literal[TYPES]
    text: str
    expected: Expected


def load_examples() -> list[Example]:
    raw = common.read_json("hinglish_validation.json",
                           "Ali must write at least 20 Hinglish examples, with expected results, by hand.")
    try:
        examples = TypeAdapter(list[Example]).validate_python(raw)
    except ValidationError as error:
        first = error.errors()[0]
        stop(f"data/hinglish_validation.json, {'.'.join(map(str, first['loc']))}: {first['msg']}")
    if len({e.id for e in examples}) != len(examples):
        stop("data/hinglish_validation.json has repeated ids.")
    common.check_repeated_texts()
    counts = Counter(e.type for e in examples)
    if len(examples) < 20 or any(counts[t] < 4 for t in TYPES):
        stop("data/hinglish_validation.json needs at least 20 examples and 4 of each type; it has "
             + ", ".join(f"{counts[t]} {t}" for t in TYPES) + ".")
    return examples


def automatic_problems(expected: Expected, brief: Brief) -> list[str]:
    """What code can check by itself: amounts, counts, languages and must/nice."""
    english = " ".join([r.text_en for r in brief.requirements] + brief.deliverables).lower()
    numbers = {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", english)}
    numbers |= {n for n, word in enumerate(WORDS, 1) if re.search(rf"\b{word}\b", english)}
    problems = []
    if expected.amount != brief.budget_total_inr and (expected.amount is None or expected.amount not in numbers):
        problems.append(f"amount: expected {expected.amount}, got {brief.budget_total_inr}")
    if expected.count is not None and expected.count not in numbers:
        problems.append(f"count: expected {expected.count}, not found")
    languages = {name.strip().title() for name in expected.languages}
    got = set(brief.communication_languages) | set(brief.output_languages)
    if languages != got:
        problems.append(f"languages: expected {sorted(languages)}, got {sorted(got)}")
    if expected.kind and expected.kind not in {r.kind for r in brief.requirements}:
        problems.append(f"kind: expected {expected.kind}, not found")
    return problems


def summary(examples: list[Example], marks: dict[str, str], problems: dict[str, list[str]]) -> str:
    """marks: 1 = right meaning, 0 = wrong, r = a negation came out reversed (also wrong)."""
    lines = [f"{'type':<16}{'right meaning':>14}{'checks passed':>15}"]
    for t in TYPES:
        ids = [e.id for e in examples if e.type == t]
        lines.append(f"{t:<16}{f'{sum(marks[i] == '1' for i in ids)}/{len(ids)}':>14}"
                     f"{f'{sum(not problems[i] for i in ids)}/{len(ids)}':>15}")
    right = sum(m == "1" for m in marks.values())
    reversed_ = [i for i, m in marks.items() if m == "r"]
    lines += [f"{i}: {'; '.join(p)}" for i, p in problems.items() if p]
    lines += [f"Right meaning: {right} of {len(marks)} ({right / len(marks):.0%}, needs 90%). "
              f"Reversed negations: {', '.join(reversed_) or 'none'} (needs none)."]
    if right / len(marks) >= 0.9 and not reversed_:
        lines.append("Condition met: bge-small can stay.")
        failed = sum(map(bool, problems.values()))
        if failed:
            lines.append(f"But {failed} examples failed the automatic checks listed above: look at them first.")
    else:
        lines.append("Condition NOT met: stop here and decide with Ali before using bge-small.")
    lines.append("This is a tuning check, not a held-out result.")
    return "\n".join(lines)


def main() -> None:
    examples = load_examples()
    settings = common.reader_settings()
    items, problems = [], {}
    for number, e in enumerate(examples, 1):
        print(f"Reading {number} of {len(examples)}")
        brief = common.read_live(e.text, settings)
        problems[e.id] = automatic_problems(e.expected, brief)
        output = "\n".join([f"[{r.kind}] {r.text_en}" for r in brief.requirements]
                           + [f"budget: {brief.budget_total_inr}", f"missing: {brief.missing}"])
        items.append(dict(id=e.id, expected=e.expected.meaning, reader_output=output, example=e))

    def show(item):
        e = item["example"]
        print(f"Hinglish:       {e.text}\nYou expected:   {e.expected.meaning}")
        if e.expected.missing:
            print(f"Should ask for: {', '.join(e.expected.missing)}")
        print(f"\nThe reader wrote:\n{item['reader_output']}\n\n"
              "1 = right meaning, 0 = wrong meaning, r = wrong because a negation was reversed")

    if not common.ask(items, "hinglish.csv", MARKS, MARKS[:-1], "10r", show):
        stop("No result until every example is marked.")
    saved = {tuple(r[k] for k in MARKS[:-1]): r["mark"]
             for r in common.read_labels("hinglish.csv", MARKS, "10r", MARKS[:-1])}
    print("\n" + summary(examples, {i["id"]: saved[tuple(i[k] for k in MARKS[:-1])] for i in items}, problems))


if __name__ == "__main__":
    main()

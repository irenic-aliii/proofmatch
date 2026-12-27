"""Hand label.py's questions to an outside judge as a file, then save the answers through label.py's own checks.

python scripts/judge.py export FILE pairs|claims|second|grades --split dev|test
python scripts/judge.py import FILE ANSWERS pairs|claims|second|grades --split dev|test

The export holds only what label.py shows on screen. ANSWERS is a JSON object: {"question number": "answer"}.
"""

import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import common
import label
from common import stop


def questions(items, show) -> list[dict]:
    found = []
    for number, item in enumerate(items, 1):
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            show(item)
        found.append({"number": number, "question": shown.getvalue().strip()})
    return found


def main(argv: list[str]) -> None:
    if len(argv) < 3 or argv[0] not in ("export", "import"):
        stop(__doc__.strip())
    action, path, rest = argv[0], Path(argv[1]), argv[2:]
    real_ask = common.ask

    def export(items, name, fields, keys, options, show):
        path.write_text(json.dumps(questions(items, show), indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{len(items)} questions written to {path}. Allowed answers: {', '.join(options)}.")
        return False

    def save(items, name, fields, keys, options, show):
        if json.loads(path.read_text(encoding="utf-8")) != questions(items, show):
            stop("The questions changed since the export. Export them again and have them judged again.")
        answers = json.loads(answer_text)
        wanted = [str(n) for n in range(1, len(items) + 1)]
        if sorted(answers) != sorted(wanted) or any(str(a) not in list(options) for a in answers.values()):
            stop(f"ANSWERS needs exactly one of {', '.join(options)} for each question from 1 to {len(items)}.")
        if common.read_labels(name, fields, options, keys) and name != "grades.csv":
            stop(f"data/labels/{name} already has answers.")
        done = {tuple(str(r[k]) for k in keys) for r in common.read_labels(name, fields, options, keys)}
        typed = iter([str(answers[n]) for n, item in zip(wanted, items) if tuple(str(item[k]) for k in keys) not in done])
        label.input = lambda prompt="": next(typed)
        common.input = label.input
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                finished = real_ask(items, name, fields, keys, options, show)
        finally:
            del label.input, common.input
        print(f"Saved {len(items)} answers in data/labels/{name}. Question file: "
              f"{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}")
        return finished

    if action == "import":
        answer_text = Path(rest[0]).read_text(encoding="utf-8")
        rest = rest[1:]
    common.ask = export if action == "export" else save
    try:
        label.main(rest)
    finally:
        common.ask = real_ask


if __name__ == "__main__":
    main(sys.argv[1:])

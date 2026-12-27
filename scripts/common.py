"""Loading and terminal-labelling code shared by the evaluation scripts."""

import csv
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pydantic import TypeAdapter, ValidationError  # noqa: E402

from app import rank, search  # noqa: E402
from app.brief_reader import PROMPT_VERSION, SYSTEM_PROMPT, ReaderUnavailable, read_brief  # noqa: E402
from app.config import Settings  # noqa: E402
from app.schemas import Brief, Freelancer, ParsedBrief, build_brief  # noqa: E402

DATA = ROOT / "data"
RUN_LOG = ROOT / "docs" / "test_runs.md"
BASELINES = ["skill_tags", "bm25", "embeddings"]
METHODS = [*BASELINES, "proofmatch"]
SEED = 20261227

GRADES = ["brief_id", "freelancer_id", "shown_hash", "grade"]
PAIRS = ["brief_id", "requirement_id", "item_id", "quote", "similarity", "label"]
CLAIMS = ["brief_id", "freelancer_id", "requirement_id", "item_id", "quote", "label"]


@dataclass
class TestedBrief:
    id: str
    split: str
    language: str
    brief: Brief


def stop(message: str):
    raise SystemExit(message)


def read_json(name: str, needed: str):
    path = DATA / name
    if not path.exists():
        stop(f"Missing data/{name}: {needed}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        stop(f"data/{name} is not valid JSON: {error}")


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def check_repeated_texts() -> None:
    """The same words in dev, test or the Hinglish fixture would leak from one to another."""
    seen = {}
    for name, field in (("briefs.json", "original_text"), ("hinglish_validation.json", "text")):
        for entry in read_json(name, "") if (DATA / name).exists() else []:
            text = " ".join(str(entry.get(field, "")).casefold().split())
            where = f"{entry.get('id')} in data/{name}"
            if text and text in seen:
                stop(f"The same text appears twice: {seen[text]} and {where}. Ali must rewrite one of them.")
            seen[text] = where


def load_briefs(split: str) -> list[TestedBrief]:
    entries = read_json("briefs.json", "Ali must write the briefs, with their correct fields, by hand.")
    check_repeated_texts()
    seen, found = set(), []
    for number, entry in enumerate(entries, 1):
        name = entry.get("id") or f"number {number}"
        if not entry.get("id") or entry["id"] in seen:
            stop(f"data/briefs.json: brief {name} has a missing or repeated id.")
        seen.add(entry["id"])
        if entry.get("split") not in ("dev", "test") or entry.get("language") not in ("english", "hinglish"):
            stop(f"data/briefs.json: brief {name} needs split dev or test, and language english or hinglish.")
        if entry["split"] != split:
            continue
        fields = {k: v for k, v in entry.items() if k not in ("id", "split", "language", "original_text")}
        try:
            brief = build_brief(ParsedBrief.model_validate(fields), entry.get("original_text", ""))
        except ValidationError as error:
            first = error.errors()[0]
            stop(f"data/briefs.json: brief {name}, field {'.'.join(map(str, first['loc']))}: {first['msg']}")
        if not brief.original_text or not brief.requirements or not brief.is_brief or brief.category == "other":
            stop(f"data/briefs.json: brief {name} needs original_text, requirements, is_brief true and one of "
                 "the four categories.")
        found.append(TestedBrief(entry["id"], split, entry["language"], brief))
    if not found:
        stop(f"data/briefs.json has no {split} briefs yet: Ali must write them by hand.")
    return found


def load_index() -> "search.Index":
    path = Path(Settings().index_path)
    if not (ROOT / path).exists():
        stop(f"Missing {path}: run python scripts/build_index.py first.")
    index = search.load_index(ROOT / path)
    profiles = TypeAdapter(list[Freelancer]).validate_python(read_json("profiles.json", "restore it from git."))
    if list(index.freelancers.values()) != profiles:
        stop("data/profiles.json changed after the index was built: run python scripts/build_index.py first.")
    return index


def load_tuning() -> "rank.Tuning":
    read_json("settings.json", "restore it from git.")
    return rank.load_tuning(DATA / "settings.json")


# --- the test split ---

def refuse_after_test_use() -> None:
    if (DATA / "test_lock.json").exists():
        stop("The test split has been used (data/test_lock.json), so the dev pairs and threshold can no longer "
             "change.")


def open_test(command: str, reader_model: str | None = None) -> tuple:
    """The only way into the test split: returns the test briefs, index, tuning and run number.

    The first use locks everything a result depends on, and later uses must match it.

    shortcut: the lock does not cover the ranking code itself, compare Git commits if app/ changes after the first run.
    """
    from choose_threshold import choose, labelled_pairs

    tuning = load_tuning()
    if not tuning.frozen or tuning.threshold is None:
        stop('The test split is closed until the dev choices are final: data/settings.json needs a threshold and '
             '"frozen": true, set by Ali.')
    dev, test, index = load_briefs("dev"), load_briefs("test"), load_index()
    if len(dev) != 10 or len(test) not in (10, 20):
        stop(f"The test split is closed: data/briefs.json has {len(dev)} dev and {len(test)} test briefs. It needs "
             "10 dev and 20 test (or 10 test, if Ali decides that before any test run).")

    now = {
        "settings": tuning.model_dump(exclude={"live_label_downgraded", "frozen"}),
        "reader prompt": {"version": PROMPT_VERSION, "hash": short_hash(SYSTEM_PROMPT)},
        "briefs": {b.id: {"split": b.split, "hash": short_hash(b.language + b.brief.model_dump_json())}
                   for b in dev + test},
        "profiles": short_hash(json.dumps([[f.model_dump_json() for f in index.freelancers.values()],
                                           index.item_texts])),
    }
    path = DATA / "test_lock.json"
    lock = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if bool(lock) != RUN_LOG.exists() or (not lock and (DATA / "results.json").exists()):
        stop("The test split has been used, but data/test_lock.json or docs/test_runs.md is missing. "
             "Ali must restore it from Git.")
    if lock:
        changed = [name for name in now if lock[name] != now[name]]
        if reader_model and lock["LLM_MODEL"] not in (None, reader_model):
            changed.append("LLM_MODEL")
        if changed:
            stop(f"Refused: {', '.join(changed)} changed since the test split was first used on {lock['date']}. "
                 "Going on means treating the test set as used, which is Ali's decision to record in "
                 "docs/decisions.md.")

    threshold, precision, count, met = choose(
        [p for pairs in labelled_pairs(dev, index).values() for p in pairs])
    if not (math.isclose(tuning.threshold, threshold) and math.isclose(tuning.measured_precision or 0, precision)
            and tuning.pairs_at_or_above_threshold == count and tuning.precision_target_met is met):
        stop("Refused: the threshold figures in data/settings.json are not what data/labels/pairs.csv gives. "
             "Ali must restore the edited file or, if the test split is still unused, set frozen to false and run "
             "python scripts/choose_threshold.py again.")

    lock = lock or {"date": datetime.date.today().isoformat(), **now, "LLM_MODEL": None}
    lock["LLM_MODEL"] = lock["LLM_MODEL"] or reader_model
    path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    if not RUN_LOG.exists():
        RUN_LOG.write_text("# Test runs\n\nEvery command that opened the test split, oldest first. A run without a "
                           "\"finished\" line was stopped before its end.\n\n", encoding="utf-8")
    number = len(re.findall(r", run \d+ started", RUN_LOG.read_text(encoding="utf-8"))) + 1
    model = f", model {reader_model}, prompt {now['reader prompt']}" if reader_model else ""
    log_test(number, f"started: {command}{model}")
    return test, index, tuning, number


def log_test(number: int, text: str) -> None:
    with RUN_LOG.open("a", encoding="utf-8") as file:
        file.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M}, run {number} {text}\n")


# --- pools ---

def dev_variants(tuning) -> list:
    """The ProofMatch settings compared on dev: k 60 or 10, and the gate on or off once it may be on."""
    gates = [False, True] if tuning.threshold is not None and tuning.precision_target_met else [False]
    return [tuning.model_copy(update={"k": k, "gate_affects_ranking": g}) for k in (60, 10) for g in gates]


def top_five(brief: Brief, method: str, index, tuning) -> list[str]:
    return [m.freelancer.id for m in rank.rank(brief, method, index, tuning, limit=5).matches]


def pool(tested: TestedBrief, index, tuning) -> list[str]:
    """Everyone who must be graded: the four top fives, plus on dev the settings being compared."""
    people = {p for method in METHODS for p in top_five(tested.brief, method, index, tuning)}
    if tested.split == "dev":
        people |= {p for v in dev_variants(tuning) for p in top_five(tested.brief, "proofmatch", index, v)}
    return sorted(people)


# --- label files ---

def read_labels(name: str, fields: list[str], options: str, keys: list[str]) -> list[dict]:
    """The finished rows of a label file. Rows with a blank answer count as not done."""
    path = DATA / "labels" / name
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != fields:
            stop(f"data/labels/{name} must have the columns {','.join(fields)}.")
        rows = [row for row in reader if row[fields[-1]]]
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in seen:
            stop(f"data/labels/{name} has two rows for {', '.join(key[:3])}: Ali must delete one.")
        seen.add(key)
        if row[fields[-1]] not in list(options):
            stop(f"data/labels/{name}: {fields[-1]} must be one of {', '.join(options)}, not {row[fields[-1]]!r}.")
    return rows


def grader_view(brief: Brief, person_id: str, index) -> str:
    """Exactly what a grader sees. Its hash is stored with the grade, so an edit makes the old grade not count."""
    texts = [t for t, owner in zip(index.item_texts, index.item_owners) if owner == person_id]
    return "\n".join([f"BRIEF: {brief.original_text}\n", *(f"  [{r.kind}] {r.text_en}" for r in brief.requirements),
                      f"\nPORTFOLIO ({index.freelancers[person_id].origin} profile)", *(f"\n- {t}" for t in texts)])


def current_grades(name: str, briefs: list[TestedBrief], pools: dict, index) -> tuple[dict[tuple[str, str], int], int]:
    """The grades that still match what is shown now, and how many people in the pools have none."""
    saved = {(r["brief_id"], r["freelancer_id"], r["shown_hash"]): int(r["grade"])
             for r in read_labels(name, GRADES, "0123", GRADES[:-1])}
    keys = [(b.id, p, short_hash(grader_view(b.brief, p, index))) for b in briefs for p in pools[b.id]]
    return {key[:2]: saved[key] for key in keys if key in saved}, sum(key not in saved for key in keys)


def quote_labels(items: list[dict], name: str, fields: list[str]) -> list[dict]:
    """The labels for a sample of quotes. Labels for anything else mean the data changed underneath them."""
    keys = [f for f in fields if f not in ("similarity", "label")]
    current = {tuple(i[k] for k in keys): i.get("similarity", 0) for i in items}
    rows = read_labels(name, fields, "01", keys)
    old = 0
    for row in rows:
        similarity = current.get(tuple(row[k] for k in keys))
        old += similarity is None or abs(float(row.get("similarity", 0)) - similarity) > 1e-4
    if old:
        stop(f"{old} labels in data/labels/{name} no longer match the current briefs, profiles or settings. "
             "Ali must move that file away and label again, or restore the data it was made from.")
    return rows


def ask(items: list[dict], name: str, fields: list[str], keys: list[str], options: str, show) -> bool:
    """Ask Ali about each unanswered item, saving after every answer. True when all are answered."""
    path, answer = DATA / "labels" / name, fields[-1]

    def key(row):
        return tuple(str(row[k]) for k in keys)

    rows = {key(r): r for r in read_labels(name, fields, options, keys)}
    i, revisiting = 0, False
    while i < len(items):
        old = rows.get(key(items[i]))
        if old and not revisiting:
            i += 1
            continue
        done = sum(key(item) in rows for item in items)
        print("\n" + "=" * 78 + f"\n{done} of {len(items)} done\n")
        show(items[i])
        kept = f", Enter = keep {old[answer]}" if old else ""
        try:
            typed = input(f"\n[{'/'.join(options)}], b = back, q = quit{kept}: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            typed = "q"
        if typed == "q":
            print(f"\nSaved. {done} of {len(items)} done; run the same command to carry on.")
            return False
        if typed == "b":
            i, revisiting = max(i - 1, 0), i > 0
            continue
        if typed in list(options):
            rows[key(items[i])] = {f: items[i].get(f) for f in fields[:-1]} | {answer: typed}
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            with part.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fields)
                writer.writeheader()
                writer.writerows(rows.values())
            os.replace(part, path)
        elif not (old and typed == ""):
            print(f"Please type one of {', '.join(options)}, b or q.")
            continue
        i, revisiting = i + 1, False
    print(f"\nAll {len(items)} done. Saved in data/labels/{name}.")
    return True


# --- live reader ---

def reader_settings() -> Settings:
    settings = Settings()
    if not settings.reader_configured:
        stop("The brief reader is not set up: Ali must put GROQ_API_KEY and LLM_MODEL in .env first.")
    return settings.model_copy(update={"visitor_per_hour": 10**6})


def read_live(text: str, settings: Settings) -> Brief:
    """Read one brief, waiting out the provider's per-minute limit."""
    for attempt in range(5):
        try:
            return read_brief(text, "evaluation", settings)
        except ReaderUnavailable as error:
            if error.reason != "provider_limit" or attempt == 4:
                stop(f"The reader stopped ({error.reason}). Try again later; most finished briefs are cached.")
            print("Provider limit reached, waiting 60 seconds...")
            time.sleep(60)

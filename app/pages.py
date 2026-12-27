"""What the pages show, as plain data for the templates. No requests, matching or scoring here."""

import json
from pathlib import Path
from urllib.parse import quote, urlencode

from pydantic import BaseModel, ConfigDict, TypeAdapter

from app.schemas import Brief, BriefText, Freelancer, MatchResponse, ParsedBrief, WorkItem
from app.search import Index

DATA = Path("data")
# method -> its name and what it does
METHODS = {
    "proofmatch": ("ProofMatch", "Combines the keyword search and the meaning search."),
    "skill_tags": ("Skill tags", "Compares the tags people list with the tags on your requirements."),
    "bm25": ("BM25 (keyword search)", "Looks for the words of your requirements in portfolios."),
    "embeddings": ("Embeddings (meaning search)", "Looks for portfolio text that means something similar."),
}


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    text: BriefText
    parsed: ParsedBrief


def read_data(name: str):
    path = DATA / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_samples() -> list[Sample]:
    return TypeAdapter(list[Sample]).validate_python(read_data("samples.json") or [])


class Failure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brief_id: str
    note: str


def load_failures() -> list[Failure]:
    return TypeAdapter(list[Failure]).validate_python(read_data("failures.json") or [])


def rupees(amount: int) -> str:
    return f"₹{amount:,}"


def signed(value: float) -> str:
    return f"{round(value, 3) + 0.0:+.3f}"  # adding 0.0 turns -0.0 into 0.0


def cards(result: MatchResponse, brief: Brief, index: Index) -> list[dict]:
    """One card per match: each requirement beside its evidence, and a link to the full portfolio."""
    found = []
    for match in result.matches:
        titles = {item.id: item.title for item in match.freelancer.items}
        # Links name a sentence by item id and number, so a link can never put text on the page.
        refs = dict.fromkeys(
            f"{e.item_id}.{index.sentences[e.item_id][0].index(e.quote)}" for e in match.evidence if e.quote)
        found.append({
            "match": match,
            "rows": [(r, e, titles.get(e.item_id)) for r, e in zip(brief.requirements, match.evidence)],
            "link": f"/freelancers/{quote(match.freelancer.id, safe='')}?{urlencode([('s', ref) for ref in refs])}",
        })
    return found


def left_out(excluded: dict[str, int], brief: Brief) -> list[str]:
    """Which filter removed how many people, in plain words."""
    reasons = {
        "category": "not considered because they work in other categories. This is normal.",
        "budget": f"left out because their minimum project price is above your budget of "
                  f"{rupees(brief.budget_total_inr or 0)}.",
        "language": f"left out because they share no language you want to talk in "
                    f"({', '.join(brief.communication_languages)}).",
    }
    return [f"{'1 person was' if excluded[name] == 1 else f'{excluded[name]} people were'} {reason}"
            for name, reason in reasons.items() if excluded.get(name)]


def highlighted(person: Freelancer, refs: list[str], index: Index) -> list[tuple[WorkItem, list[tuple[str, bool]]]]:
    """Each item with its description cut into (text, is highlighted) parts. Unknown references match nothing."""
    items = []
    for item in person.items:
        parts, at = [], 0
        for number, sentence in enumerate(index.sentences[item.id][0]):
            start = item.description.index(sentence, at)
            end = start + len(sentence)
            parts += [(item.description[at:start], False), (sentence, f"{item.id}.{number}" in refs)]
            at = end
        items.append((item, [*parts, (item.description[at:], False)]))
    return items

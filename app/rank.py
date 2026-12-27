from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app import search
from app.schemas import Brief, Evidence, EvidenceStatus, Match, MatchResponse, Method
from app.search import Index

WEIGHTS = {"must": 1.0, "nice": 0.4}


class Tuning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: int = Field(default=60, gt=0)
    threshold: float | None = None  # null until Ali has labelled the dev pairs
    gate_affects_ranking: bool = False
    use_reranker: Literal[False] = False  # not built, so turning it on must fail loudly
    precision_target_met: bool | None = None
    measured_precision: float | None = None
    pairs_at_or_above_threshold: int | None = None
    frozen: bool = False
    # Test claims fell below 80%: show found as possible. The ranking stays as frozen.
    live_label_downgraded: bool = False


def load_tuning(path: str = "data/settings.json") -> Tuning:
    return Tuning.model_validate_json(Path(path).read_text(encoding="utf-8"))


def eligible(brief: Brief, index: Index) -> tuple[list[str], dict[str, int]]:
    if brief.category == "other":
        raise ValueError("choose one of the four categories before matching")
    wanted = {_language(name) for name in brief.communication_languages}
    ids, excluded = [], {"category": 0, "budget": 0, "language": 0}
    for person in index.freelancers.values():
        if brief.category not in (person.primary_category, person.secondary_category):
            excluded["category"] += 1
        elif brief.budget_total_inr is not None and person.min_project_inr > brief.budget_total_inr:
            excluded["budget"] += 1
        elif wanted and wanted.isdisjoint(_language(name) for name in person.communication_languages):
            excluded["language"] += 1
        else:
            ids.append(person.id)
    return ids, excluded


def rank(brief: Brief, method: Method, index: Index, tuning: Tuning, limit: int = 5) -> MatchResponse:
    ids, excluded = eligible(brief, index)
    if not brief.requirements:
        raise ValueError("add at least one requirement before matching")
    if not ids:
        return MatchResponse(method=method, matches=[], excluded_counts=excluded, notice=_nobody(brief, index, excluded))

    allowed = set(ids)
    rows = np.array([n for n, owner in enumerate(index.item_owners) if owner in allowed])
    texts = [index.item_texts[n] for n in rows]
    owners = np.array([index.item_owners[n] for n in rows])
    own_rows = [np.flatnonzero(owners == person_id) for person_id in ids]
    vectors = search.embed([r.text_en for r in brief.requirements])
    gate_ranks = tuning.gate_affects_ranking and tuning.precision_target_met is True and tuning.threshold is not None

    scores, ungated = [], []  # one array of s(f, j) over eligible freelancers per requirement
    evidence: dict[str, list[Evidence]] = {person_id: [] for person_id in ids}
    for req, vector in zip(brief.requirements, vectors):
        bm25 = search.bm25_scores(req.text_en, texts)
        cosine = _cosine(index.item_vectors[rows], vector)
        rrf = _rrf(bm25, cosine, tuning.k)
        gate = np.ones(len(ids))
        for n, (person_id, own) in enumerate(zip(ids, own_rows)):
            # Equal best items: the one listed first in the portfolio.
            item_id = index.item_ids[rows[own[np.argmax(rrf[own])]]]
            quote, similarity = best_quote(vector, item_id, index)
            status = _status(similarity, tuning)
            if status == "no_evidence_found":
                evidence[person_id].append(Evidence(requirement_id=req.id, status=status))
                gate[n] = 0
            else:
                evidence[person_id].append(
                    Evidence(requirement_id=req.id, status=status, item_id=item_id, quote=quote))

        if method == "skill_tags":
            tags = set(req.skill_tags)
            score = np.array([len(tags & set(index.freelancers[i].skills)) / len(tags) if tags else 0.0 for i in ids])
        elif method == "bm25":
            score = _scale(np.array([bm25[own].max() for own in own_rows]))
        elif method == "embeddings":
            score = _scale(np.array([cosine[own].max() for own in own_rows]))
        else:
            score = np.array([rrf[own].max() for own in own_rows])
        ungated.append(score)
        scores.append(score * gate if method == "proofmatch" and gate_ranks else score)

    weights = [WEIGHTS[r.kind] for r in brief.requirements]
    final, before_gate = _weighted(scores, weights), _weighted(ungated, weights)
    # Without the gate the two scores are equal, so every other method's ties fall through to the id.
    order = sorted(range(len(ids)), key=lambda n: (-final[n], -before_gate[n], ids[n]))[:limit]
    matches = [Match(
        freelancer=index.freelancers[ids[n]], score=final[n], total=len(brief.requirements),
        evidence=evidence[ids[n]],
        evidence_count=sum(e.status == "portfolio_evidence_found" for e in evidence[ids[n]]),
        possible_count=sum(e.status == "possible_evidence" for e in evidence[ids[n]]),
    ) for n in order]

    notices = []
    if not any(m.evidence_count or m.possible_count for m in matches):
        notices.append("No strong match: nobody shown has portfolio evidence for any requirement.")
    if len(ids) < limit:
        people = "1 freelancer fits" if len(ids) == 1 else f"{len(ids)} freelancers fit"
        notices.append(f"Only {people} this brief's filters. {_removed(excluded)}".strip())
    return MatchResponse(method=method, matches=matches, excluded_counts=excluded, notice=" ".join(notices) or None)


def best_quote(requirement_text_vector: np.ndarray, item_id: str, index: Index) -> tuple[str, float]:
    sentences, vectors = index.sentences[item_id]
    similarity = _cosine(vectors, requirement_text_vector)
    best = int(np.argmax(similarity))
    return sentences[best], float(similarity[best])


def _language(name: str) -> str:
    return name.strip().casefold()


def _cosine(vectors: np.ndarray, vector: np.ndarray) -> np.ndarray:
    # Rounded to float32's real precision, so identical texts tie instead of differing by noise.
    return (vectors @ vector).astype(float).round(6)


def _rrf(bm25: np.ndarray, cosine: np.ndarray, k: int) -> np.ndarray:
    bm25_part = np.where(bm25 > 0, 1 / (k + _ranks(bm25)), 0)
    return (bm25_part + 1 / (k + _ranks(cosine))) / (2 / (k + 1))


def _ranks(values: np.ndarray) -> np.ndarray:
    """Competition ranks, highest first: 1, 1, 3."""
    return 1 + (values[None, :] > values[:, None]).sum(axis=1)


def _scale(best: np.ndarray) -> np.ndarray:
    spread = best.max() - best.min()
    return (best - best.min()) / spread if spread else np.zeros(len(best))


def _weighted(scores: list[np.ndarray], weights: list[float]) -> list[float]:
    # Rounded so that equal scores tie whatever order they were added in.
    return (np.average(scores, axis=0, weights=weights)).round(12).tolist()


def _status(similarity: float, tuning: Tuning) -> EvidenceStatus:
    if tuning.threshold is None:
        return "possible_evidence"
    if similarity < tuning.threshold:
        return "no_evidence_found"
    if tuning.precision_target_met is True and not tuning.live_label_downgraded:
        return "portfolio_evidence_found"
    return "possible_evidence"


def _removed(excluded: dict[str, int]) -> str:
    counts = ", ".join(f"{name} {count}" for name, count in excluded.items() if count)
    return f"Removed by filter: {counts}." if counts else ""


def _nobody(brief: Brief, index: Index, excluded: dict[str, int]) -> str:
    options = {
        "raise the total budget": {"budget_total_inr": None},
        "accept another communication language": {"communication_languages": []},
    }
    enough_alone = [text for text, change in options.items() if eligible(brief.model_copy(update=change), index)[0]]
    advice = " or ".join(enough_alone) or " and ".join(options)
    if not excluded["budget"] and not excluded["language"]:
        advice = "choose a different category"
    return f"No freelancers fit this brief's filters. {_removed(excluded)} To see people, {advice}."

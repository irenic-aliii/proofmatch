"""Hand-worked ranking examples. No model: query vectors are (1, 0), so (c, sqrt(1 - c*c)) has cosine c."""

import math

import numpy as np
import pytest
from pydantic import ValidationError

from app import search
from app.rank import Tuning, best_quote, eligible, load_tuning, rank
from app.schemas import Brief, Freelancer, Requirement
from app.search import Index

METHODS = ["skill_tags", "bm25", "embeddings", "proofmatch"]
FOUND, POSSIBLE, NONE = "portfolio_evidence_found", "possible_evidence", "no_evidence_found"


def vec(cosine):
    return [cosine, math.sqrt(1 - cosine**2)]


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setattr(search, "embed", lambda texts: np.array([vec(1)] * len(texts), np.float32))


@pytest.fixture
def given_bm25(monkeypatch):
    """Each item's text is its BM25 score, so the examples can choose it."""
    monkeypatch.setattr(search, "bm25_scores", lambda query, texts: np.array([float(t) for t in texts]))


def person(person_id, *items, **changes):
    """items: (BM25 score or text, item cosine, [sentence cosines])"""
    fields = {
        "id": person_id, "name": "Asha", "primary_category": "video_editing", "secondary_category": None,
        "city": "Surat", "communication_languages": ["Hindi"], "skills": [], "min_project_inr": 1000,
        "origin": "synthetic",
        "items": [{"id": f"{person_id}-{n}", "title": "T",
                   "description": " ".join(f"Line {s}." for s in range(len(item[2])))}
                  for n, item in enumerate(items)],
    }
    return Freelancer(**fields | changes), items


def make_index(*people):
    rows = [(p, item, given) for p, items in people for item, given in zip(p.items, items)]
    return Index(
        freelancers={p.id: p for p, _ in people},
        item_ids=[item.id for _, item, _ in rows],
        item_owners=[p.id for p, _, _ in rows],
        item_texts=[str(given[0]) for _, _, given in rows],
        item_vectors=np.array([vec(given[1]) for _, _, given in rows], np.float32),
        sentences={item.id: ([f"Line {s}." for s in range(len(given[2]))],
                             np.array([vec(c) for c in given[2]], np.float32)) for _, item, given in rows},
    )


def req(number=1, kind="must", tags=()):
    return Requirement(id=f"r{number}", text_en="Edit reels", source_text=None, kind=kind, skill_tags=list(tags))


def brief(*requirements, **changes):
    fields = {
        "original_text": "x", "is_brief": True, "category": "video_editing", "budget_total_inr": None,
        "communication_languages": [], "output_languages": [], "deadline_days": None, "deliverables": [],
        "missing": [], "requirements": list(requirements) or [req()],
    }
    return Brief(**fields | changes)


def scores(response):
    return {m.freelancer.id: m.score for m in response.matches}


# --- formulas ---

@pytest.mark.parametrize("k", [60, 10])
def test_rrf_with_ties_and_zero_bm25(given_bm25, k):
    index = make_index(
        person("a", (5, .9, [.5])), person("b", (5, .8, [.5])), person("c", (0, .8, [.5])), person("d", (2, .1, [.5])))
    # BM25 ranks: a 1, b 1, d 3, and c scores 0 so it gets nothing. Embedding ranks: a 1, b 2, c 2, d 4.
    top = 2 / (k + 1)
    assert scores(rank(brief(), "proofmatch", index, Tuning(k=k))) == pytest.approx({
        "a": 1,
        "b": (1 / (k + 1) + 1 / (k + 2)) / top,
        "c": (1 / (k + 2)) / top,
        "d": (1 / (k + 3) + 1 / (k + 4)) / top,
    })


def test_proofmatch_takes_the_best_single_item_not_the_best_of_each_list(given_bm25):
    index = make_index(person("a", (9, .1, [.5]), (0, .9, [.6])), person("b", (5, .8, [.5])))
    # a's items: BM25 1st + embedding 3rd = 1/61 + 1/63; and nothing + 1st = 1/61. b: 1/62 + 1/62.
    result = rank(brief(), "proofmatch", index, Tuning())
    assert scores(result) == pytest.approx({"a": (1 / 61 + 1 / 63) * 61 / 2, "b": 61 / 62})
    assert {m.freelancer.id: m.evidence[0].item_id for m in result.matches} == {"a": "a-0", "b": "b-0"}


@pytest.mark.parametrize("method", ["bm25", "embeddings"])
def test_min_max_comes_after_best_item_and_covers_only_eligible_people(given_bm25, method):
    # Best items: a 10, b 4, c 2 -> (10-2)/8 = 1, (4-2)/8 = 0.25, 0.
    # Scaling items first would use a's weak item (1) as the minimum and give b 3/9.
    def item(value):
        return (value, value / 20, [.5])
    index = make_index(
        person("a", item(1), item(10)), person("b", item(4)), person("c", item(2)),
        person("z", item(19), item(0), primary_category="web_development"))
    assert scores(rank(brief(), method, index, Tuning())) == pytest.approx({"a": 1, "b": .25, "c": 0}, abs=1e-5)


@pytest.mark.parametrize("method", ["bm25", "embeddings"])
def test_all_equal_scores_become_zero_and_ties_use_the_id(given_bm25, method):
    index = make_index(*(person(i, (3, .7, [.5])) for i in "cab"))
    assert list(scores(rank(brief(), method, index, Tuning())).items()) == [("a", 0), ("b", 0), ("c", 0)]


def test_skill_tags_share_and_weights(given_bm25):
    index = make_index(person("a", (1, .5, [.5]), skills=["subtitles", "youtube"]), person("b", (9, .9, [.9])))
    needs = brief(req(1, "must", ["subtitles", "event-video"]), req(2, "nice", ["youtube"]), req(3, "must"))
    # a: must 1/2, nice 1/1, must without tags 0 -> (1*0.5 + 0.4*1 + 1*0) / (1 + 0.4 + 1) = 0.9 / 2.4
    assert scores(rank(needs, "skill_tags", index, Tuning())) == pytest.approx({"a": 0.375, "b": 0})


def test_real_bm25_uses_only_eligible_items():
    people = [person("a", ("edit reels", .5, [.5])), person("b", ("menu", .5, [.5])), person("c", ("edit", .5, [.5]))]
    alone = rank(brief(), "bm25", make_index(*people), Tuning())
    others = [person(f"z{n}", ("reels reels", .5, [.5]), primary_category="web_development") for n in range(9)]
    assert scores(rank(brief(), "bm25", make_index(*people, *others), Tuning())) == scores(alone)
    assert 0 < scores(alone)["c"] < scores(alone)["a"] == 1


# --- filters ---

def test_filters_run_in_order_and_count_each_person_once():
    item = ("x", .5, [.5])
    index = make_index(
        person("a", item, min_project_inr=6000),
        person("b", item, primary_category="graphic_design", secondary_category="video_editing"),
        person("c", item, primary_category="graphic_design", min_project_inr=9000, communication_languages=["Tamil"]),
        person("d", item, min_project_inr=6001, communication_languages=["Tamil"]),
        person("e", item, communication_languages=["Tamil"]),
    )
    needs = brief(budget_total_inr=6000, communication_languages=["Hindi", "Gujarati"])
    assert eligible(needs, index) == (["a", "b"], {"category": 1, "budget": 1, "language": 1})
    assert eligible(brief(), index) == (["a", "b", "d", "e"], {"category": 1, "budget": 0, "language": 0})


def test_language_ignores_letter_case():
    index = make_index(person("a", ("x", .5, [.5]), communication_languages=["hINDI"]))
    assert eligible(brief(communication_languages=["Hindi"]), index)[0] == ["a"]


@pytest.mark.parametrize("bad", [{"category": "other"}, {"requirements": []}])
def test_briefs_that_cannot_be_matched(bad):
    with pytest.raises(ValueError):
        rank(brief(**bad), "bm25", make_index(person("a", ("x", .5, [.5]))), Tuning())


@pytest.mark.parametrize("method", METHODS)
def test_deadline_city_name_and_origin_change_nothing(method):
    def run(deadline, **changes):
        index = make_index(
            person("a", ("edit", .5, [.4]), skills=["subtitles"], **changes), person("b", ("edit reels", .6, [.7])))
        result = rank(brief(req(tags=["subtitles"]), deadline_days=deadline), method, index, Tuning())
        return [(m.freelancer.id, m.score, m.evidence) for m in result.matches], result.notice
    assert run(None) == run(1, city="Pune", name="Zed", origin="real")


# --- evidence and gate ---

def two_people():
    # a wins both lists, but its best sentence (0.3) is weaker than b's (0.7).
    return make_index(person("a", (9, .9, [.1, .3])), person("b", (5, .5, [.7, .2])))


MET = {"threshold": .5, "precision_target_met": True}
MISSED = {"threshold": .5, "precision_target_met": False}
B = 61 / 62


@pytest.mark.parametrize("tuning, a_status, b_status, expected", [
    ({}, POSSIBLE, POSSIBLE, [("a", 1), ("b", B)]),
    ({"gate_affects_ranking": True}, POSSIBLE, POSSIBLE, [("a", 1), ("b", B)]),
    (MET, NONE, FOUND, [("a", 1), ("b", B)]),
    (MET | {"gate_affects_ranking": True}, NONE, FOUND, [("b", B), ("a", 0)]),
    (MET | {"gate_affects_ranking": True, "live_label_downgraded": True}, NONE, POSSIBLE, [("b", B), ("a", 0)]),
    (MISSED, NONE, POSSIBLE, [("a", 1), ("b", B)]),
    (MISSED | {"gate_affects_ranking": True}, NONE, POSSIBLE, [("a", 1), ("b", B)]),
    ({"threshold": .5, "gate_affects_ranking": True}, NONE, POSSIBLE, [("a", 1), ("b", B)]),
])
def test_status_and_gate_rules(given_bm25, tuning, a_status, b_status, expected):
    result = rank(brief(), "proofmatch", two_people(), Tuning(**tuning))
    assert list(scores(result).items()) == [(i, pytest.approx(s)) for i, s in expected]
    by_id = {m.freelancer.id: m for m in result.matches}
    quotes = {"a": ("a-0", "Line 1."), "b": ("b-0", "Line 0.")}
    for person_id, status in (("a", a_status), ("b", b_status)):
        match, found = by_id[person_id], by_id[person_id].evidence[0]
        assert (found.requirement_id, found.status) == ("r1", status)
        assert (found.item_id, found.quote) == ((None, None) if status == NONE else quotes[person_id])
        assert (match.evidence_count, match.possible_count, match.total) == (status == FOUND, status == POSSIBLE, 1)


def test_similarity_equal_to_the_threshold_counts(given_bm25):
    result = rank(brief(), "proofmatch", two_people(), Tuning(threshold=.7, precision_target_met=True))
    assert result.matches[1].evidence[0].status == FOUND


def test_gate_never_changes_the_baselines(given_bm25):
    index = two_people()
    for method in ("skill_tags", "bm25", "embeddings"):
        gated = rank(brief(), method, index, Tuning(**MET, gate_affects_ranking=True))
        assert scores(gated) == scores(rank(brief(), method, index, Tuning()))


def test_gated_ties_use_the_score_without_the_gate_then_the_id(given_bm25):
    index = make_index(
        person("a", (1, .1, [.1])), person("d", (5, .5, [.1])), person("c", (5, .5, [.1])), person("b", (2, .2, [.9])))
    result = rank(brief(), "proofmatch", index, Tuning(**MET, gate_affects_ranking=True))
    assert [m.freelancer.id for m in result.matches] == ["b", "c", "d", "a"]


def test_every_method_shows_the_same_evidence_and_quotes_are_exact(given_bm25):
    # a's best RRF item is a-1, first in both lists, although a-0 holds the closest sentence.
    index = make_index(person("a", (1, .2, [.99]), (9, .9, [.2, .6, .4])), person("b", (5, .5, [.7])))
    seen = []
    for method in METHODS:
        matches = rank(brief(), method, index, Tuning()).matches
        seen.append({m.freelancer.id: m.evidence for m in matches})
        for match in matches:
            descriptions = {i.id: i.description for i in match.freelancer.items}
            assert all(e.quote and e.quote in descriptions[e.item_id] for e in match.evidence)
    assert seen[0]["a"][0].item_id == "a-1" and seen[0]["a"][0].quote == "Line 1."
    assert all(s == seen[0] for s in seen)


def test_best_quote():
    assert best_quote(np.array(vec(1), np.float32), "a-0", two_people()) == ("Line 1.", pytest.approx(.3))


# --- list length and notices ---

def test_five_of_six_and_no_notice(given_bm25):
    result = rank(brief(), "proofmatch", make_index(*(person(i, (3, .7, [.5])) for i in "fedcba")), Tuning())
    assert [m.freelancer.id for m in result.matches] == list("abcde")
    assert result.notice is None


def test_fewer_than_five_says_so(given_bm25):
    result = rank(brief(budget_total_inr=500), "bm25", make_index(
        person("a", (1, .5, [.5]), min_project_inr=500), person("b", (1, .5, [.5]))), Tuning())
    assert len(result.matches) == 1
    assert result.notice == "Only 1 freelancer fits this brief's filters. Removed by filter: budget 1."


@pytest.mark.parametrize("needs, words", [
    ({"budget_total_inr": 500}, ["budget 1", "raise the total budget"]),
    ({"communication_languages": ["Tamil"]}, ["language 1", "accept another communication language"]),
    ({"budget_total_inr": 500, "communication_languages": ["Tamil"]},
     ["budget 1", "raise the total budget and accept another communication language"]),
    ({"category": "content_writing"}, ["category 1", "choose a different category"]),
])
def test_empty_pool(needs, words):
    result = rank(brief(**needs), "proofmatch", make_index(person("a", ("x", .5, [.5]))), Tuning())
    assert result.matches == [] and sum(result.excluded_counts.values()) == 1
    assert all(word in result.notice for word in words)


def test_no_strong_match(given_bm25):
    result = rank(brief(), "proofmatch", two_people(), Tuning(threshold=.95, precision_target_met=True))
    assert len(result.matches) == 2 and result.notice.startswith("No strong match")


# --- settings ---

def test_settings_file_loads_and_mistakes_are_rejected():
    assert load_tuning().k in (60, 10)
    for bad in ({"treshold": .5}, {"use_reranker": True}, {"k": 0}):
        with pytest.raises(ValidationError):
            Tuning(**bad)

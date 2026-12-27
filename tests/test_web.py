import copy
import html
import json
import re
from html.parser import HTMLParser

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main, pages, search
from app.rank import Tuning
from app.brief_reader import ReaderUnavailable
from app.schemas import Freelancer, ParsedBrief, build_brief

client = TestClient(main.app)
REAL_ENGINE = main.engine
TEXT = main.SAMPLE
REASONS = ["not_configured", "provider_limit", "visitor_limit", "provider_error", "bad_output"]
PARSED = {
    "is_brief": True,
    "category": "video_editing",
    "budget_total_inr": 6000,
    "communication_languages": [],
    "output_languages": ["Hindi", "English"],
    "deadline_days": 14,
    "deliverables": ["8 reels"],
    "missing": ["Who films the footage?"],
    "requirements": [{
        "text_en": "Edit 8 reels of 30 seconds each",
        "source_text": "8 reels chahiye, 30 sec each",
        "kind": "must",
        "skill_tags": ["short-form-video"],
    }],
}
FORM = {
    "original_text": TEXT,
    "category": "video_editing",
    "row": ["0"],
    "text_en-0": "Edit 8 reels",
    "source_text-0": "8 reels chahiye",
    "kind-0": "must",
    "skill_tags-0": ["short-form-video", "subtitles"],
    "budget_total_inr": "₹6,000",
    "communication_languages": "Gujarati",
    "output_languages": "Hindi and English",
    "deadline_days": "14",
    "deliverables": "8 reels\r\nCover images",
    "missing": ["Who films the footage?"],
    "action": "check",
}
DONE = ">Shortlist</h2>"
NOTICE = "Evidence comes from freelancers' own portfolio descriptions. ProofMatch has not independently verified these skills."


LINE = "I cut <b>twelve</b> reels."


def someone(person_id, **changes):
    return Freelancer(**{
        "id": person_id, "name": f"Person {person_id}", "primary_category": "video_editing",
        "secondary_category": None, "city": "Surat", "communication_languages": ["Gujarati"], "skills": [],
        "min_project_inr": 1000, "origin": "synthetic",
        "items": [{"id": f"{person_id}-w1", "title": "Reels", "description": LINE}], **changes,
    })


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    """An empty data folder, so tests never depend on or touch the real one."""
    monkeypatch.setattr(pages, "DATA", tmp_path)
    return tmp_path


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    """Two small profiles and a fake model. Returns a function that swaps the tuning."""
    people = [someone("f1"), someone("f2", min_project_inr=9000)]
    one = np.array([[1, 0]], np.float32)
    index = search.Index(
        freelancers={p.id: p for p in people}, item_ids=[p.items[0].id for p in people],
        item_owners=[p.id for p in people], item_texts=[LINE] * 2, item_vectors=np.repeat(one, 2, axis=0),
        sentences={p.items[0].id: ([LINE], one) for p in people},
    )

    def use(**tuning):
        monkeypatch.setattr(main, "engine", lambda: (index, Tuning(**tuning)))

    monkeypatch.setattr(search, "embed", lambda texts: np.repeat(one, len(texts), axis=0))
    use()
    return use


@pytest.fixture
def reader(monkeypatch):
    """Call with a reason or with changed fields to set what the faked reader does."""
    def fake(reason=None, **changes):
        def read_brief(text, visitor, settings):
            if reason:
                raise ReaderUnavailable(reason)
            return build_brief(ParsedBrief(**{**PARSED, **changes}), text)
        monkeypatch.setattr(main, "read_brief", read_brief)
    return fake


def check(**changes):
    response = client.post("/brief/check", data={**FORM, **changes})
    assert response.status_code == 200
    return response.text


def tag(html, element_id):
    return re.search(rf'<[^<>]*\bid="{element_id}"[^<>]*>', html).group()


class Fields(HTMLParser):
    """Collects what a browser would send for the rendered form."""

    def __init__(self, html):
        super().__init__()
        self.data, self.area, self.select = {}, None, None
        self.feed(html)

    def add(self, name, value):
        self.data.setdefault(name, []).append(value)

    def handle_starttag(self, name, attrs):
        a = dict(attrs)
        if name == "textarea":
            self.area, self.text = a["name"], ""
        elif name == "select":
            self.select = a["name"]
        elif name == "option" and "selected" in a:
            self.add(self.select, a["value"])
        elif name == "input" and (a.get("type") not in ("radio", "checkbox") or "checked" in a):
            self.add(a["name"], a.get("value") or "")

    def handle_data(self, data):
        if self.area:
            self.text += data

    def handle_endtag(self, name):
        if name == "textarea":
            self.add(self.area, self.text.removeprefix("\n"))
            self.area = None


def resubmit(html, action="check", **changes):
    """Send the rendered form back the way a browser would."""
    response = client.post("/brief/check", data={**Fields(html).data, "action": action, **changes})
    assert response.status_code == 200
    return response.text


# --- API ---

def test_api_parse(reader):
    reader()
    response = client.post("/api/briefs/parse", json={"text": TEXT})
    assert response.status_code == 200
    assert response.json()["original_text"] == TEXT
    assert response.json()["budget_total_inr"] == 6000


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "short"}, {"text": " " * 50}, {"text": "x" * 2001}])
def test_api_rejects_bad_input(reader, body):
    reader()
    assert client.post("/api/briefs/parse", json=body).status_code == 422


@pytest.mark.parametrize("body", [r'{"text": "\ud800 aaaaaaaaaaaaaaa"}', '{"text": NaN}', "not json"])
def test_api_rejects_unencodable_input(reader, body):
    reader()
    response = client.post("/api/briefs/parse", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_both_routes_pass_the_visitor_address(monkeypatch):
    seen = []

    def read_brief(text, visitor, settings):
        seen.append(visitor)
        raise ReaderUnavailable("visitor_limit")

    monkeypatch.setattr(main, "read_brief", read_brief)
    visitor = TestClient(main.app, client=("203.0.113.7", 5000))
    visitor.post("/api/briefs/parse", json={"text": TEXT})
    visitor.post("/brief", data={"text": TEXT})
    assert seen == ["203.0.113.7"] * 2
    seen.clear()
    headers = {"CF-Connecting-IP": "198.51.100.9", "X-Forwarded-For": "6.6.6.6"}
    visitor.post("/api/briefs/parse", json={"text": TEXT}, headers=headers)
    visitor.post("/brief", data={"text": TEXT}, headers=headers)
    assert seen == ["198.51.100.9"] * 2


@pytest.mark.parametrize("reason", REASONS)
def test_api_reader_unavailable(reader, reason):
    reader(reason)
    expected = 429 if reason.endswith("_limit") else 503
    assert client.post("/api/briefs/parse", json={"text": TEXT}).status_code == expected


def test_health():
    body = client.get("/api/health").json()
    assert set(body) == {"status", "reader_configured", "peak_memory_mb"}
    assert body["status"] == "ok"
    assert 5 < body["peak_memory_mb"] < 5000  # catches bytes and kilobytes being mixed up


def match_body(method="proofmatch", **changes):
    return {"method": method, "brief": build_brief(ParsedBrief(**PARSED), TEXT).model_dump() | changes}


@pytest.mark.parametrize("method", ["skill_tags", "bm25", "embeddings", "proofmatch"])
def test_api_match(method):
    body = client.post("/api/match", json=match_body(method)).json()
    assert set(body) == {"method", "matches", "excluded_counts", "notice"}
    assert body["method"] == method
    assert [m["freelancer"]["id"] for m in body["matches"]] == ["f1"]
    assert body["excluded_counts"] == {"category": 0, "budget": 1, "language": 0}
    assert body["matches"][0]["evidence"][0]["quote"] == LINE


REQ = {"id": "r1", "text_en": "Edit reels", "source_text": None, "kind": "must", "skill_tags": []}


@pytest.mark.parametrize("changes", [
    {"is_brief": False}, {"category": "other"}, {"requirements": []}, {"requirements": [REQ] * 22},
    {"requirements": [REQ | {"text_en": "x" * 501}]}, {"requirements": [REQ | {"text_en": "साफ"}]},
    {"requirements": [REQ | {"text_en": "!!!"}]},
])
def test_api_match_rejects_what_it_cannot_match(changes):
    assert client.post("/api/match", json=match_body(**changes)).status_code == 422


@pytest.mark.parametrize("field", ["id", "text_en"])
def test_api_match_rejects_invalid_unicode(field):
    body = json.dumps(match_body(requirements=[REQ | {field: "\ud800 abc"}]))
    response = client.post("/api/match", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_api_match_rejects_unknown_method():
    assert client.post("/api/match", json=match_body("magic")).status_code == 422


def test_api_freelancer():
    assert client.get("/api/freelancers/f1").json()["name"] == "Person f1"
    assert client.get("/api/freelancers/nobody").status_code == 404


# --- Shortlist ---

def test_shortlist_shows_label_notice_and_escaped_quote():
    page = check()
    assert "Person f1" in page and "Person f2" not in page
    assert "Synthetic profile" in page
    assert "ProofMatch has not independently verified these skills." in page
    assert "Possible evidence — confidence threshold not met" in page
    assert "Portfolio evidence found" not in page
    assert "I cut &lt;b&gt;twelve&lt;/b&gt; reels." in page


def test_shortlist_statuses_follow_the_tuning(engine):
    engine(threshold=0.5, precision_target_met=True)
    assert "Portfolio evidence found" in check()
    engine(threshold=1.1, precision_target_met=True)
    page = check()
    assert "No evidence found" in page and "No strong match" in page and LINE[:5] not in page


def test_page_ranks_with_proofmatch_and_pairs_evidence_with_its_requirement(monkeypatch):
    seen, real = [], main.find_matches
    monkeypatch.setattr(main, "find_matches", lambda brief, method: seen.append(method) or real(brief, method))
    page = check(row=["0", "1"], **{"text_en-1": "Add subtitles", "kind-1": "nice"})
    assert seen == ["proofmatch"]
    shortlist = page.split(DONE)[1]
    order = [shortlist.index(t) for t in ("Edit 8 reels", "Add subtitles", "Deliver in Hindi and English")]
    assert order == sorted(order)


def test_page_shows_real_origin_and_escapes_names(engine, monkeypatch):
    index, tuning = main.engine()
    index.freelancers["f1"] = someone("f1", name="<i>Asha</i>", origin="real")
    page = check()
    assert "Synthetic profile" not in page
    assert "&lt;i&gt;Asha&lt;/i&gt;" in page and "<i>Asha" not in page


def visible(page):
    """The text a reader sees, on one line."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def card(page):
    return page.split('<section class="card"')[1].split("</section>")[0]


def test_card_shows_the_facts_and_each_requirement_beside_its_quote():
    text = visible(card(check(row=["0", "1"], **{"text_en-1": "Add subtitles", "kind-1": "nice"})))
    for part in ("Person f1", "Surat", "Minimum project price ₹1,000", "Synthetic profile",
                 "Possible evidence for 3 of 3 requirements", "From: Reels"):
        assert part in text
    status = "Possible evidence — confidence threshold not met"
    assert re.search(rf"Edit 8 reels \(must have\) {status} {LINE}.*Add subtitles \(nice to have\) {status} {LINE}", text)
    assert "%" not in text and "score" not in text.lower()


def test_card_summary_and_styles_follow_the_evidence(engine):
    assert 'class="possible"' in check() and 'class="found"' not in check()
    engine(threshold=0.5, precision_target_met=True)
    page = check()
    assert "Portfolio evidence for 2 of 2 requirements" in visible(page)
    assert 'class="found"' in page and 'class="possible"' not in page
    engine(threshold=1.1, precision_target_met=True)
    page = check()
    assert "Portfolio evidence for 0 of 2 requirements" in visible(page)
    assert page.count('class="none"') == 2 and "<q>I cut" not in page


def test_unevaluated_labels_are_stated_once(engine):
    said = "evidence labels have not been evaluated yet"
    assert check().count(said) == 1
    engine(threshold=0.5, precision_target_met=False)
    assert said not in check()


def test_page_explains_each_filter_once():
    index, _ = main.engine()
    index.freelancers |= {p.id: p for p in (
        someone("f3", primary_category="graphic_design"), someone("f4", primary_category="graphic_design"),
        someone("f5", communication_languages=["Tamil"]))}
    text = visible(check())
    assert "2 people were not considered because they work in other categories. This is normal." in text
    assert "1 person was left out because their minimum project price is above your budget of ₹6,000." in text
    assert "1 person was left out because they share no language you want to talk in (Gujarati)." in text
    assert "Only 1 freelancer fits this brief's filters." in text  # fewer than five, never padded
    assert "Removed by filter" not in text


def test_nobody_left_says_what_to_relax():
    page = check(budget_total_inr="500")
    text = visible(page)
    assert NOTICE in text and '<section class="card"' not in page
    assert "No freelancers fit this brief's filters. To see people, raise the total budget." in text
    assert "2 people were left out because their minimum project price is above your budget of ₹500." in text
    assert "Removed by filter" not in text


# --- Method switch ---

def current_method(page):
    return re.findall(r'<button[^>]*name="method" value="(\w+)"[^>]*aria-current="true"', page)


@pytest.mark.parametrize("method", list(pages.METHODS))
def test_method_switch_ranks_marks_and_keeps_the_method(monkeypatch, method):
    seen, real = [], main.find_matches
    monkeypatch.setattr(main, "find_matches", lambda brief, m: seen.append(m) or real(brief, m))
    first = check()
    assert current_method(first) == ["proofmatch"]
    buttons = re.findall(r'<button form="brief-form" name="method" value="(\w+)"', first)
    assert buttons == list(pages.METHODS) and 'form id="brief-form"' in first
    assert all(what in first for _, what in pages.METHODS.values())

    data = {k: v for k, v in Fields(first).data.items()}
    page = client.post("/brief/check", data={**data, "method": method}).text  # a method button sends no action
    assert current_method(page) == [method]
    assert NOTICE in visible(page)
    assert f"Ranked by {pages.METHODS[method][0]}" in visible(page)
    assert "autofocus" in tag(page, "shortlist")
    assert {k: v for k, v in Fields(page).data.items() if k != "current_method"} == \
        {k: v for k, v in data.items() if k != "current_method"}

    edited = resubmit(resubmit(page, action="add"), action="remove-2")  # the choice survives other steps
    assert current_method(resubmit(edited)) == [method]
    assert seen == ["proofmatch", method, method]


@pytest.mark.parametrize("field", ["method", "current_method"])
@pytest.mark.parametrize("value", ["magic", "<script>alert(1)</script>", ""])
def test_forged_method_falls_back_to_proofmatch(field, value):
    page = check(**{field: value})
    assert current_method(page) == ["proofmatch"]
    assert "<script>alert" not in page and "magic" not in page


# --- Freelancer page ---

def two_sentences():
    """f1 with one item: the same sentence twice, around a line break and markup."""
    index, _ = main.engine()
    text = "Cut <b>reels</b>.\nAdded captions. Cut <b>reels</b>."
    index.freelancers["f1"] = someone("f1", items=[{"id": "f1-w1", "title": "<i>Cafe</i>", "description": text}])
    index.sentences["f1-w1"] = (search.split_sentences(text), np.array([[0, 1], [1, 0], [0, 1]], np.float32))
    assert len(index.sentences["f1-w1"][0]) == 3


def marked(page):
    return re.findall("<mark>(.*?)</mark>", page.split("<h2>Portfolio</h2>")[1].split("<section", 1)[1])


def test_card_link_highlights_the_quoted_sentence():
    two_sentences()
    link = re.search(r'href="(/freelancers/[^"]+)"', check()).group(1)
    assert link == "/freelancers/f1?s=f1-w1.1"  # a reference, never the text, and only once
    page = client.get(link).text
    assert marked(page) == ["Added captions."]
    assert "Highlighted</mark> sentences" in page
    assert NOTICE in visible(page) and "Synthetic profile" in page and "₹1,000" in page
    assert "&lt;i&gt;Cafe&lt;/i&gt;" in page and "<b>reels" not in page


def test_highlight_keeps_the_text_and_tells_equal_sentences_apart():
    two_sentences()
    page = client.get("/freelancers/f1?s=f1-w1.2").text
    description = re.search(r'<p class="description">(.*?)</p>', page, re.S).group(1)
    same = "Cut &lt;b&gt;reels&lt;/b&gt;."
    assert description == f"{same}\nAdded captions. <mark>{same}</mark>"


@pytest.mark.parametrize("ref", [
    "f1-w1.9", "f1-w1.-1", "f1-w1", "f2-w1.0", "nobody.0", ".", "", "f1-w1." + "9" * 5000, "<script>alert(1)</script>",
])
def test_forged_sentence_references_are_ignored(ref):
    response = client.get("/freelancers/f1", params={"s": ref})
    assert response.status_code == 200
    assert "<mark>" not in response.text and "alert(1)" not in response.text
    assert "I cut &lt;b&gt;twelve&lt;/b&gt; reels." in response.text


def test_unknown_freelancer_is_a_404_page():
    response = client.get("/freelancers/<script>alert(1)")
    assert response.status_code == 404
    assert "could not find that freelancer" in response.text and "alert(1)" not in response.text


# --- Results page. Every number is made up and lives in tmp_path. ---

def comparison(difference, low, high, won, lost, tied):
    return {"difference": difference, "interval_95": [low, high], "won": won, "lost": lost, "tied": tied}


def scores(ndcg, precision, decoys):
    return {"ndcg_at_5": ndcg, "precision_at_3": precision, "decoys_in_top_5": decoys}


FAKE_RESULTS = {
    "split": "test", "date": "1999-01-02", "n": 13, "labelled_by": "FAKE labellers", "synthetic_profiles": 77, "settings": {},
    "precision_target_met": False, "measured_precision": 0.613, "pairs_at_or_above_threshold": 31,
    "methods": {"skill_tags": scores(.111, .222, 1.25), "bm25": scores(.567, .333, .75),
                "embeddings": scores(.444, .555, .5), "proofmatch": scores(.432, .654, .15)},
    "strongest_baseline": "bm25",
    "comparisons": {"skill_tags": comparison(.321, .1, .5, 11, 1, 1), "bm25": comparison(-.135, -.246, .017, 3, 8, 2),
                    "embeddings": comparison(-.012, -.2, .3, 5, 6, 2)},
    "all_zero_briefs": ["fake-t9"], "no_eligible_briefs": ["fake-t8"], "run_number": 58,
    "second_grader_progress": {"graded": 41, "needed": 41},
    "reader_setup": {"model": "fake/model", "prompt_version": "v-fake", "run_number": 59},
    "briefs": [{"eligible": 14, "graded_pool": 9}, {"eligible": 23, "graded_pool": 12}],
    "claims": {"judged": 97, "sampled": 97, "precision": 0.701},
    "second_grader": {"people": 41, "briefs": 5, "same_grade": 0.63, "within_one": 0.92},
    "reader": {"english": {"briefs": 9, "budget": .89, "deadline": .78, "category": 1, "requirements_found": .814,
                           "requirements": 43}},
    "a_key_from_the_future": {"x": 1},
}


def results(data, failures=None, **changes):
    (data / "results.json").write_text(json.dumps(copy.deepcopy(FAKE_RESULTS) | changes))
    if failures is not None:
        (data / "failures.json").write_text(json.dumps(failures))
    response = client.get("/results")
    assert response.status_code == 200
    return visible(response.text.split("<main")[1])


def test_results_without_a_file():
    text = visible(client.get("/results").text.split("<h1>")[1].split("</main>")[0])
    assert "Not evaluated yet" in text and "supports its requirement" in text
    assert not re.search(r"\d", text.replace("BM25", ""))


def test_results_come_from_the_file(data):
    text = results(data)
    for part in (
        "ProofMatch 0.432 0.654 0.15", "Skill tags 0.111 0.222 1.25", "BM25 (keyword search) 0.567 0.333 0.75",
        "Embeddings (meaning search) 0.444 0.555 0.50",
        "In this small test, ProofMatch scored lower than the strongest baseline, BM25 (keyword search).",
        "Difference in nDCG@5 -0.135 95% interval -0.246 to +0.017", "It includes zero", "3 won, 8 lost, 2 tied",
        "exploratory", "13 test briefs, run on 1999-01-02",
        "Skill tags: +0.321 nDCG@5 (95% interval +0.100 to +0.500). Briefs: 11 won, 1 lost, 1 tied.",
        "Evidence precision target of 80% was not achieved. Measured: 61.3% on 31 pairs.",
        "70.1% of 97 judged quotes", "This misses the goal of 80%.",
        "per brief: 14 to 23.", "graded per brief: 9 to 12.", "nobody was suitable, so every method scored zero: fake-t9.",
        "filters left nobody, so every method scored zero: fake-t8.", "Test log entry 58.",
        "Model: fake/model, prompt version v-fake, test log entry 59.",
        "checked 41 of the same people on 5 briefs", "same grade 63% of the time", "within one grade 92%",
        "English (9 briefs)", "Budget (goal 90%) 89%", "Deadline (goal 90%) 78%", "Requirements found (goal 80%) 81.4%",
        "same 77 synthetic profiles served the development and test briefs", "only 13 test briefs",
        "grading was done by FAKE labellers", "examples have not been chosen yet",
    ):
        assert part in text, part
    assert not re.search("significant|proven|verified", text, re.I)


@pytest.mark.parametrize("difference, low, words, zero", [
    (.05, .01, "higher than", False), (-.05, -.09, "lower than", True), (-.0002, -.01, "the same as", True),
])
def test_headline_follows_the_sign(data, difference, low, words, zero):
    comparisons = FAKE_RESULTS["comparisons"] | {"bm25": comparison(difference, low, .09, 4, 4, 5)}
    text = results(data, comparisons=comparisons)
    assert f"In this small test, ProofMatch scored {words} the strongest baseline" in text
    assert ("It includes zero" in text) == zero
    assert "-0.000" not in text


def test_results_with_parts_missing(data):
    text = results(data, claims=None, second_grader=None, reader=None, precision_target_met=None,
                   second_grader_progress={"graded": 16, "needed": 45})
    assert "On the test briefs: not measured yet." in text and "Second grader: not finished yet. 16 of 45 people have been graded." in text
    assert "same grade" not in text and "fake/model" not in text
    assert "How well briefs are read Not measured yet." in text
    assert "on the development briefs: not measured yet" in text
    text = results(data, claims={"judged": 12, "sampled": 88, "precision": None}, precision_target_met=True)
    assert "12 of 88 quotes have been judged" in text
    assert "was achieved on the development briefs. Measured: 61.3% on 31 pairs." in text


def test_results_with_only_the_reader_measured(data):
    (data / "results.json").write_text(json.dumps({"reader": FAKE_RESULTS["reader"]}))
    text = visible(client.get("/results").text)
    assert "Not evaluated yet" in text and "Budget (goal 90%) 89%" in text and "Limits" not in text


def test_failures_are_shown_as_written_and_escaped(data):
    results(data, failures=[{"brief_id": "fake-t1", "note": "Missed <b>menus</b>."}, {"brief_id": "fake-t2", "note": "Two"}])
    page = client.get("/results").text
    assert "Brief fake-t1" in page and "Missed &lt;b&gt;menus&lt;/b&gt;." in page and "Brief fake-t2" in page
    assert "not been chosen yet" not in page


@pytest.mark.parametrize("name, text", [
    ("results.json", '{"n": 1'), ("failures.json", '[{"brief": "x"}]'), ("failures.json", '{"brief_id": "x"}'),
    ("samples.json", '[{"label": "x"}]'),
])
def test_a_broken_data_file_stops_the_app_from_starting(data, name, text):
    with TestClient(main.app):
        pass  # starts without the optional files
    (data / name).write_text(text)
    with pytest.raises(ValueError), TestClient(main.app):
        pass


# --- Samples and navigation ---

def test_only_row_changes_use_htmx(reader):
    reader()
    pages = client.get("/").text + client.post("/brief", data={"text": TEXT}).text + check()
    assert len(re.findall(r"<button[^>]*hx-post", pages)) == pages.count("hx-post=")
    for button in re.findall(r"<button[^>]*>", pages):
        in_place = 'value="add"' in button or 'value="remove-' in button
        assert ("hx-post" in button) == in_place, button


@pytest.mark.parametrize("sample", ["abc", "-1", "99", "0"])
def test_unknown_sample_is_an_empty_home_page(sample):
    response = client.get(f"/?sample={sample}")
    assert response.status_code == 200 and TEXT not in response.text


def test_must_and_nice_are_listed_under_their_own_heading():
    page = check(row=["0", "1"], **{"text_en-1": "Food videos", "kind-1": "nice"})
    must, nice = page.split("<dt>Must have</dt>")[1].split("<dt>Nice to have</dt>")
    assert "Edit 8 reels" in must and "Food videos" not in must
    assert "Food videos" in nice.split("<dt>")[0]



def test_saved_samples_open_without_the_reader(data, monkeypatch):
    def no_call(*args):
        raise AssertionError("a saved sample must not call the reader")
    monkeypatch.setattr(main, "read_brief", no_call)
    (data / "samples.json").write_text(json.dumps([
        {"label": f"FAKE sample {n}", "text": f"FAKE text number {n}", "parsed": PARSED | {"budget_total_inr": n}}
        for n in (1, 2, 3)]))
    home = client.get("/").text
    assert re.findall(r'href="/\?sample=(\d)">(.*?)</a>', home) == [(str(n), f"FAKE sample {n}") for n in (1, 2, 3)]
    page = client.get("/?sample=2").text
    assert "Sample: FAKE sample 2." in page
    sent = Fields(page).data
    assert (sent["original_text"], sent["budget_total_inr"]) == (["FAKE text number 2"], ["2"])
    assert DONE in resubmit(page, budget_total_inr="6000")
    assert "Find freelancers by the work they describe" in client.get("/?sample=9").text
    # Section 7: nonsense still gets a sample to try.
    assert "FAKE sample 1" in client.post("/brief", data={"text": ""}).text


def test_navigation():
    for path in ("/", "/results", "/freelancers/f1"):
        header = client.get(path).text.split("<header>")[1].split("</header>")[0]
        assert 'href="/"' in header and 'href="/results"' in header
        assert header.count('aria-current="page"') == (path != "/freelancers/f1")


def test_page_limits_requirements():
    def rows(n):
        return {"row": [str(i) for i in range(n)], **{f"text_en-{i}": f"Edit reel {i}" for i in range(n)},
                **{f"kind-{i}": "must" for i in range(n)}}
    assert DONE in check(**rows(20))  # plus the added output-language requirement
    page = check(**rows(22))
    assert "Use at most 20 requirements." in page and DONE not in page


def test_engine_uses_the_settings_file(monkeypatch):
    monkeypatch.setattr(search, "load_index", lambda path: path)
    monkeypatch.setattr(main.rank, "load_tuning", lambda: "from settings.json")
    assert REAL_ENGINE.__wrapped__() == (main.settings.index_path, "from settings.json")


def test_no_api_docs_pages():
    assert [client.get(p).status_code for p in ("/docs", "/redoc", "/openapi.json")] == [404] * 3


# --- Submitting a brief ---

def test_home_notice_and_sample():
    page = client.get("/").text
    assert "Your text is sent to an AI provider. Leave out private details." in page
    assert "independent prototype" in page
    assert TEXT not in page
    assert TEXT in client.get("/?sample=1").text


def test_brief_becomes_editable_form(reader):
    reader()
    page = client.post("/brief", data={"text": TEXT}).text
    assert "Edit 8 reels of 30 seconds each</textarea>" in page
    assert "<q>8 reels chahiye, 30 sec each</q>" in page
    assert "Who films the footage?" in page
    assert "Confirm this deadline with the freelancer." in page
    assert 'value="6000"' in tag(page, "budget_total_inr")
    assert 'value="14"' in tag(page, "deadline_days")
    assert 'value="short-form-video" checked' in page
    assert DONE not in page


@pytest.mark.parametrize("reason", REASONS)
def test_reader_unavailable_gives_manual_form(reader, reason):
    reader(reason)
    page = client.post("/brief", data={"text": TEXT}).text
    assert main.UNAVAILABLE[reason] in page
    assert TEXT in page
    assert 'action="/brief/check"' in page
    assert 'value=""' in tag(page, "budget_total_inr")


def test_nonsense_gets_a_message_and_no_form(reader):
    reader(is_brief=False)
    page = client.post("/brief", data={"text": "asdf qwer zxcv"}).text
    assert "does not look like a project brief" in page
    assert "asdf qwer zxcv</textarea>" in page
    assert "Try a sample" in page
    assert "/brief/check" not in page


@pytest.mark.parametrize("text, message", [("", "a little more"), ("too short", "a little more"), ("x" * 2001, "too long")])
def test_input_limits(reader, text, message):
    reader()
    page = client.post("/brief", data={"text": text}).text
    assert message in page
    assert f"\n{text}</textarea>" in page
    assert "Try a sample" in page
    assert "/brief/check" not in page


# --- The edited form ---

def test_valid_form_ends_at_the_shortlist():
    page = check()
    assert DONE in page
    assert "₹6,000" in page
    assert "8 reels, Cover images" in page
    assert "<summary>Edit</summary>" in page
    said = page.replace("ProofMatch has not independently verified these skills.", "").lower()
    assert "proven" not in said and "verified" not in said


def test_languages_are_kept_apart():
    page = check()
    assert 'value="Gujarati"' in tag(page, "communication_languages")
    assert 'value="Hindi, English"' in tag(page, "output_languages")
    assert "Deliver in Hindi and English" in page
    assert "Deliver in Gujarati" not in page


def test_output_requirement_is_not_duplicated_when_resubmitted():
    assert check().count("<legend>") == 2
    again = check(**{"row": ["0", "1"], "text_en-1": "Deliver in Hindi and English", "kind-1": "must"})
    assert DONE in again
    assert again.count("<legend>") == 2


def test_rendered_form_keeps_every_field_when_sent_back(reader):
    reader(communication_languages=["Gujarati"], requirements=[
        *PARSED["requirements"],
        {"text_en": "Food <work> & \"cafes\"", "source_text": "Food ka kaam", "kind": "nice", "skill_tags": ["subtitles"]},
    ])
    first = client.post("/brief", data={"text": TEXT}).text
    sent = Fields(first).data
    assert sent["original_text"] == [TEXT]
    assert sent["row"] == ["0", "1", "2"]  # the third is the added output-language requirement
    assert sent["text_en-1"] == ['Food <work> & "cafes"']
    assert sent["source_text-1"] == ["Food ka kaam"]
    assert (sent["kind-0"], sent["kind-1"]) == (["must"], ["nice"])
    assert sent["skill_tags-1"] == ["subtitles"]
    assert sent["missing"] == PARSED["missing"]
    assert (sent["category"], sent["budget_total_inr"], sent["deadline_days"]) == (["video_editing"], ["6000"], ["14"])
    assert (sent["communication_languages"], sent["output_languages"]) == (["Gujarati"], ["Hindi, English"])
    done = resubmit(first)
    assert DONE in done
    assert Fields(done).data == sent


@pytest.mark.parametrize("languages, expected", [("Tamil", ["Deliver in Tamil"]), ("", [])])
def test_changed_output_language_replaces_the_added_requirement(reader, languages, expected):
    reader()
    page = client.post("/brief", data={"text": TEXT}).text
    page = resubmit(page, action="add", output_languages=languages)  # the change survives another step
    page = resubmit(page, action="remove-2")
    page = resubmit(page)
    assert DONE in page
    texts = [v[0] for k, v in Fields(page).data.items() if k.startswith("text_en-")]
    assert texts == ["Edit 8 reels of 30 seconds each", *expected]


@pytest.mark.parametrize("text", ["Hindi aur English", "Hindi + English", "Hindi; English", "hindi/english"])
def test_language_separators(text):
    assert Fields(check(communication_languages=text)).data["communication_languages"] == ["Hindi, English"]


def test_devanagari_blocks():
    page = check(**{"text_en-0": "8 रील चाहिए"})
    assert DONE not in page
    assert "Please write this requirement in English." in page
    assert "8 रील चाहिए</textarea>" in page
    assert 'aria-describedby="requirement-0-error' in page


def test_devanagari_language_name_blocks():
    page = check(output_languages="हिन्दी")
    assert DONE not in page
    assert "output_languages-error" in tag(page, "output_languages")


def test_hinglish_warns_but_does_not_block(reader):
    row = {**PARSED["requirements"][0], "text_en": "Clean style, zyada flashy nahi"}
    reader(requirements=[row])
    assert "may not be plain English" in client.post("/brief", data={"text": TEXT}).text
    page = check(**{"text_en-0": "Clean style, zyada flashy nahi"})
    assert "may not be plain English" in page
    assert DONE in page


def test_category_other_must_be_changed(reader):
    reader(category="other")
    assert "We only cover four categories" in client.post("/brief", data={"text": TEXT}).text
    page = check(category="other")
    assert "We only cover four categories" in page
    assert DONE not in page


@pytest.mark.parametrize("field, value", [
    ("budget_total_inr", "6k"), ("budget_total_inr", "6.000"), ("budget_total_inr", "-5"), ("deadline_days", "0"), ("deadline_days", "two weeks"),
    ("category", ""), ("category", "plumbing"),
])
def test_bad_field_is_explained_and_input_kept(field, value):
    page = check(**{field: value})
    assert DONE not in page
    assert main.ERRORS[field] in page
    assert f"{field}-error" in tag(page, field)
    assert "Edit 8 reels</textarea>" in page
    if field != "category":
        assert f'value="{value}"' in tag(page, field)


@pytest.mark.parametrize("changes", [{"text_en-0": "  "}, {"kind-0": "maybe"}, {"skill_tags-0": ["hacking"]}, {"row": []}])
def test_bad_requirements_block(changes):
    page = check(**changes)
    assert DONE not in page
    assert "Please fix this before continuing" in page


def test_add_and_remove_requirement():
    added = check(action="add")
    assert added.count("<legend>") == 2
    assert "Edit 8 reels</textarea>" in added
    two = {"row": ["0", "1"], "text_en-1": "Add captions", "kind-1": "nice"}
    removed = check(**two, action="remove-0")
    assert removed.count("<legend>") == 1
    assert "Add captions</textarea>" in removed
    assert "Edit 8 reels</textarea>" not in removed


def test_original_text_is_unchanged_and_line_breaks_survive(reader):
    reader(requirements=[{**PARSED["requirements"][0], "source_text": "8 reels\n30 sec"}])
    page = client.post("/brief", data={"text": "Need 8 reels\r\n30 sec each"}).text
    assert 'name="original_text" value="Need 8 reels\n30 sec each"' in page
    assert "<q>8 reels\n30 sec</q>" in page


def test_forged_source_phrase_is_dropped():
    assert "never said this" not in check(**{"source_text-0": "never said this"})


def test_forged_original_text_is_rejected():
    page = check(original_text="x" * 2001)
    assert "too long" in page
    assert DONE not in page


def test_html_is_escaped(reader):
    bad = '"><script>alert(1)</script>'
    reader()
    assert "<script>alert" not in client.post("/brief", data={"text": TEXT + bad}).text
    for action in ("check", "add"):
        page = check(**{
            "original_text": TEXT + bad, "text_en-0": bad, "source_text-0": bad, "deliverables": bad,
            "communication_languages": bad, "budget_total_inr": bad, "missing": [bad], "action": action,
        })
        assert "<script>alert" not in page
        assert "&lt;script&gt;alert" in page
    assert "<script>alert" not in check(**{"text_en-0": bad, "deliverables": bad, "missing": [bad]}).lower()

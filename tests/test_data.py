import json
from collections import Counter
from pathlib import Path

from app.schemas import Freelancer

ROOT = Path(__file__).parent.parent
PEOPLE = [Freelancer(**p) for p in json.loads((ROOT / "data/profiles.json").read_text())]
DECOYS = json.loads((ROOT / "data/decoys.json").read_text())
CYCLE = ["video_editing", "graphic_design", "web_development", "content_writing"]


def test_exact_population():
    assert [p.id for p in PEOPLE] == [f"f{n:03}" for n in range(1, 81)]
    assert len(DECOYS) == len(set(DECOYS)) == 16
    assert set(DECOYS) <= {p.id for p in PEOPLE}


def test_category_counts():
    decoys = [p for p in PEOPLE if p.id in DECOYS]
    normal = [p for p in PEOPLE if p.id not in DECOYS]
    assert Counter(p.primary_category for p in normal) == {c: 16 for c in CYCLE}
    assert Counter(p.primary_category for p in decoys) == {c: 4 for c in CYCLE}
    assert Counter(p.secondary_category for p in normal if p.secondary_category) == {c: 4 for c in CYCLE}
    assert all(p.secondary_category is None for p in decoys)
    for p in normal:
        if p.secondary_category:
            assert p.secondary_category == CYCLE[(CYCLE.index(p.primary_category) + 1) % 4]


def test_items_and_labels():
    ids = [i.id for p in PEOPLE for i in p.items]
    assert len(ids) == len(set(ids)) == 240
    assert all(len(p.items) == 3 and p.origin == "synthetic" for p in PEOPLE)
    assert len({p.name for p in PEOPLE}) == 80
    assert all(i.description.strip() and i.title.strip() for p in PEOPLE for i in p.items)


def test_home_page_example_is_a_real_line_from_the_data():
    home = (ROOT / "app/templates/home.html").read_text()
    quote = home.split("<q>")[1].split("</q>")[0]
    title = home.split("From: ")[1].split("<")[0]
    assert any(quote in i.description and i.title == title for p in PEOPLE for i in p.items)


def test_app_cannot_tell_who_is_a_decoy():
    # The results page may name the measure; no app file may read the list or mention a decoy's id.
    for path in (ROOT / "app").rglob("*"):
        if path.suffix in {".py", ".html"}:
            text = path.read_text()
            assert "decoys.json" not in text and not any(i in text for i in DECOYS), path
    assert "decoy" not in (ROOT / "data/profiles.json").read_text().lower()


def test_docker_image_leaves_out_evaluation_data():
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert ignored[0] == "*"
    assert {"data/decoys.json", "data/briefs.json", "data/labels", "data/hinglish_validation.json"} <= set(ignored)

import json
import math
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from app import search
from app.schemas import Freelancer
from app.search import bm25_scores, load_index, split_sentences
from scripts.build_index import build


def fake_embed(texts):
    """No model: a unit vector made from letter counts."""
    counts = np.array([[text.lower().count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for text in texts], np.float32)
    return counts / np.linalg.norm(counts, axis=1, keepdims=True)


@pytest.mark.parametrize("text, expected", [
    ("Cut 8 reels. Added captions! Was it fast? Yes.", ["Cut 8 reels.", "Added captions!", "Was it fast?", "Yes."]),
    ("Charged Rs. 4,500 for it. Took 2.5 days.", ["Charged Rs. 4,500 for it.", "Took 2.5 days."]),
    ("Worked with Dr. Rao and Mr. A. Shah. Done.", ["Worked with Dr. Rao and Mr. A. Shah.", "Done."]),
    ("Used tools, e.g. Figma. Ranked No. 1 there.", ["Used tools, e.g. Figma.", "Ranked No. 1 there."]),
    ("The answer was no. Then we redid it.", ["The answer was no.", "Then we redid it."]),
    ("Logos, menus etc. for a cafe. Ok", ["Logos, menus etc. for a cafe.", "Ok"]),
    ('They said "wow." We shipped.', ['They said "wow."', "We shipped."]),
    ("First line\n\nsecond line.  Third.", ["First line", "second line.", "Third."]),
    ("  No full stop  ", ["No full stop"]),
    (" \n ", []),
])
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected
    assert all(sentence in text for sentence in expected)


def test_bm25_length_and_rarity():
    # N=2, n=1: idf = ln(1 + 1.5/1.5) = ln 2. Lengths 1 and 3, mean 2.
    # First text: 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 1/2)) = 2.5 / 1.9375
    assert bm25_scores("Reels", ["reels", "a b c"]) == pytest.approx([math.log(2) * 2.5 / 1.9375, 0])


def test_bm25_adds_terms_and_saturates():
    # Both lengths are 2, so the length part is 1. idf = ln 2 for each word.
    # First: tf 2 -> 2 * 2.5 / (2 + 1.5). Second: two words with tf 1 -> 2.5 / 2.5 each.
    scores = bm25_scores("reels logo menu", ["reels reels", "logo menu"])
    assert scores == pytest.approx([math.log(2) * 5 / 3.5, 2 * math.log(2)])


def test_bm25_common_word_stays_positive_and_unknown_word_is_zero():
    assert (bm25_scores("cafe", ["cafe a", "cafe b", "cafe c"]) > 0).all()
    assert bm25_scores("zebra", ["cafe a", ""]).tolist() == [0, 0]


def test_model_loads_once_across_threads_and_vectors_are_normalised(monkeypatch):
    loads = []

    class SlowModel:
        def __init__(self, name, **options):
            loads.append((name, options["threads"]))
            time.sleep(0.05)

        def embed(self, texts, batch_size):
            assert batch_size == 1  # so a text always gets the same vector
            return (np.array([3.0, 4.0]) for _ in texts)

    monkeypatch.setattr(search, "TextEmbedding", SlowModel)
    monkeypatch.setattr(search, "_model", None)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(search.embed, [["a", "b"]] * 4))
    assert loads == [("BAAI/bge-small-en-v1.5", 1)]
    assert results[0].dtype == np.float32
    assert results[0] == pytest.approx(np.array([[0.6, 0.8], [0.6, 0.8]]))


def profile(person_id, *items):
    return {
        "id": person_id, "name": "Asha", "primary_category": "video_editing", "secondary_category": None,
        "city": "Surat", "communication_languages": ["Hindi"], "skills": ["subtitles"], "min_project_inr": 4000,
        "origin": "synthetic",
        "items": [{"id": i, "title": title, "description": text} for i, title, text in items],
    }


PROFILES = [
    profile("f002", ("f002-1", "Cafe reels", "Cut 8 reels. Fee was Rs. 900."), ("f002-2", "Wedding", "One film.")),
    profile("f001", ("f001-1", "Promo", "Made a promo. Added captions. Sent it.")),
]


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "embed", fake_embed)

    def run(profiles):
        (tmp_path / "profiles.json").write_text(json.dumps(profiles), encoding="utf-8")
        path = str(tmp_path / "my index.sqlite3")
        return path, build(str(tmp_path / "profiles.json"), path)
    return run


def test_index_round_trip(built, tmp_path):
    path, counts = built(PROFILES)
    assert counts == {"freelancers": 2, "items": 3, "sentences": 6}
    index = load_index(path)
    assert list(index.freelancers.values()) == [Freelancer(**p) for p in PROFILES]
    assert index.item_ids == ["f002-1", "f002-2", "f001-1"]
    assert index.item_owners == ["f002", "f002", "f001"]
    assert index.item_texts[0] == "Cafe reels\nCut 8 reels. Fee was Rs. 900."
    assert index.item_vectors.dtype == np.float32
    assert (index.item_vectors == fake_embed(index.item_texts)).all()
    texts, vectors = index.sentences["f002-1"]
    assert texts == ["Cut 8 reels.", "Fee was Rs. 900."]
    assert (vectors == fake_embed(texts)).all()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["my index.sqlite3", "profiles.json"]


@pytest.mark.parametrize("bad", [
    [PROFILES[0], PROFILES[0]],
    [PROFILES[0], profile("f003", ("f002-1", "Same item id", "Text."))],
    [profile("f003")],
    [profile("f003", ("f003-1", "Blank", " "))],
    [PROFILES[0] | {"rating": 5}],
    [],
])
def test_bad_profiles_leave_the_old_index_alone(built, bad):
    path, _ = built(PROFILES)
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        built(bad)
    assert len(load_index(path).freelancers) == 2


def test_missing_index_is_an_error_and_creates_no_file(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        load_index(str(tmp_path / "none.sqlite3"))
    assert list(tmp_path.iterdir()) == []

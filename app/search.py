import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from app.config import Settings
from app.schemas import Freelancer

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
_model: TextEmbedding | None = None
_model_lock = threading.Lock()

# A sentence ends at . ! or ? (plus closing quotes) and whitespace, unless a lowercase letter follows; or at a newline.
_SENTENCE_END = re.compile(r"[.!?]+[\"'”’)\]]*\s+(?![a-z\s])|\s*\n\s*")
# Never an end: these abbreviations, single letters ("e.g.", "U.S.", "A. Rao"), and "No." before a number.
_NOT_AN_END = re.compile(r"(?:\b(?:rs|mr|mrs|ms|dr|st|vs|approx|incl|pvt)|(?<!['’])\b[a-z])\.\s+$", re.IGNORECASE)
_NUMBER_SIGN = re.compile(r"\bno\.\s+$", re.IGNORECASE)


@dataclass
class Index:
    freelancers: dict[str, Freelancer]
    # item_ids, item_owners, item_texts and the rows of item_vectors are in the same order.
    item_ids: list[str]
    item_owners: list[str]
    item_texts: list[str]
    item_vectors: np.ndarray
    # item id -> its description's sentences, and one vector per sentence
    sentences: dict[str, tuple[list[str], np.ndarray]]


def embed(texts: list[str]) -> np.ndarray:
    global _model
    with _model_lock:
        if _model is None:
            _model = TextEmbedding(EMBEDDING_MODEL, cache_dir=Settings().model_dir, threads=1)
    # One at a time: padding a batch shifts vectors slightly, and the evidence threshold needs them repeatable.
    vectors = np.array(list(_model.embed(texts, batch_size=1)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def split_sentences(text: str) -> list[str]:
    sentences, start = [], 0
    for end in _SENTENCE_END.finditer(text):
        before = text[start:end.end()]
        if "\n" not in end.group() and (
            _NOT_AN_END.search(before) or (_NUMBER_SIGN.search(before) and text[end.end():][:1].isdigit())
        ):
            continue
        sentences.append(before.strip())
        start = end.end()
    sentences.append(text[start:].strip())
    return [s for s in sentences if s]


def load_index(path: str) -> Index:
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        people = [Freelancer.model_validate_json(row[0]) for row in db.execute(
            "SELECT profile FROM freelancers ORDER BY position")]
        items = db.execute("SELECT id, freelancer_id, text, vector FROM items ORDER BY position").fetchall()
        rows = db.execute("SELECT item_id, text, vector FROM sentences ORDER BY position").fetchall()
    finally:
        db.close()
    by_item: dict[str, list] = {}
    for item_id, text, vector in rows:
        by_item.setdefault(item_id, []).append((text, vector))
    return Index(
        freelancers={f.id: f for f in people},
        item_ids=[i[0] for i in items],
        item_owners=[i[1] for i in items],
        item_texts=[i[2] for i in items],
        item_vectors=_vectors(i[3] for i in items),
        sentences={k: ([text for text, _ in v], _vectors(vector for _, vector in v)) for k, v in by_item.items()},
    )


def _vectors(blobs) -> np.ndarray:
    return np.stack([np.frombuffer(blob, dtype=np.float32) for blob in blobs])


def bm25_scores(query: str, texts: list[str]) -> np.ndarray:
    """Okapi BM25, k1=1.5, b=0.75, tokens = lowercase \\w+ runs, idf = ln(1 + (N - n + 0.5) / (n + 0.5)), never negative."""
    k1, b = 1.5, 0.75
    docs = [Counter(_tokens(text)) for text in texts]
    lengths = np.array([doc.total() for doc in docs], dtype=float)
    scores = np.zeros(len(texts))
    for term in _tokens(query):
        tf = np.array([doc[term] for doc in docs], dtype=float)
        n = np.count_nonzero(tf)
        if n:
            idf = np.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
            scores += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths / lengths.mean()))
    return scores


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

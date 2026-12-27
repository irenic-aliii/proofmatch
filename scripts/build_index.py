"""Build the read-only search index. Run from the repo root: python scripts/build_index.py"""

import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import TypeAdapter

from app import search
from app.config import Settings
from app.schemas import Freelancer


def build(profiles_path: str, index_path: str) -> dict[str, int]:
    people = TypeAdapter(list[Freelancer]).validate_json(Path(profiles_path).read_text(encoding="utf-8"))
    items = [(person.id, item) for person in people for item in person.items]
    sentences = [(item.id, text) for _, item in items for text in search.split_sentences(item.description)]
    if not people or any(not person.items for person in people):
        raise ValueError("there must be at least one freelancer, and each needs at least one work item")
    if empty := {item.id for _, item in items} - {item_id for item_id, _ in sentences}:
        raise ValueError(f"work items without a description: {sorted(empty)}")

    item_texts = [f"{item.title}\n{item.description}" for _, item in items]
    item_vectors = search.embed(item_texts)
    sentence_vectors = search.embed([text for _, text in sentences])

    temp = f"{index_path}.tmp"
    Path(temp).unlink(missing_ok=True)
    db = sqlite3.connect(temp)
    try:
        with db:
            # Primary keys and UNIQUE reject duplicate freelancer or item ids.
            db.execute("CREATE TABLE freelancers (position INTEGER PRIMARY KEY, id TEXT UNIQUE, profile TEXT)")
            db.execute("CREATE TABLE items (position INTEGER PRIMARY KEY, id TEXT UNIQUE, freelancer_id TEXT, "
                       "text TEXT, vector BLOB)")
            db.execute("CREATE TABLE sentences (position INTEGER PRIMARY KEY, item_id TEXT, text TEXT, vector BLOB)")
            db.executemany("INSERT INTO freelancers (id, profile) VALUES (?, ?)",
                           [(person.id, person.model_dump_json()) for person in people])
            db.executemany("INSERT INTO items (id, freelancer_id, text, vector) VALUES (?, ?, ?, ?)",
                           [(item.id, owner, text, vector.tobytes())
                            for (owner, item), text, vector in zip(items, item_texts, item_vectors)])
            db.executemany("INSERT INTO sentences (item_id, text, vector) VALUES (?, ?, ?)",
                           [(item_id, text, vector.tobytes())
                            for (item_id, text), vector in zip(sentences, sentence_vectors)])
    finally:
        db.close()
    os.replace(temp, index_path)
    return {"freelancers": len(people), "items": len(items), "sentences": len(sentences)}


if __name__ == "__main__":
    index_path = Settings().index_path
    print(index_path, build("data/profiles.json", index_path))

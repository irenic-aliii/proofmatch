"""Save up to three dev briefs, read by the real reader, as the home page's samples.

Run: python scripts/save_samples.py DEV_BRIEF_ID [DEV_BRIEF_ID ...]
"""

import argparse
import json

import common
from common import stop


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brief_id", nargs="+", help="a dev brief id from data/briefs.json")
    ids = parser.parse_args(argv).brief_id
    if len(ids) > 3 or len(set(ids)) < len(ids):
        stop("Choose one to three different dev briefs.")
    dev = {b.id: b for b in common.load_briefs("dev")}
    for id in ids:
        if id not in dev:
            stop(f"Refused: {id} is not a dev brief. Samples never use test briefs.")
    settings = common.reader_settings()

    samples = []
    for id in ids:
        print(f"Reading {id}")
        text = dev[id].brief.original_text
        brief = common.read_live(text, settings)
        if not brief.is_brief:
            stop(f"The reader did not see {id} as a project brief. Nothing was saved; choose another.")
        samples.append({
            "label": f"{brief.category.replace('_', ' ').capitalize()}, in {dev[id].language.capitalize()}",
            "text": text,
            # Back to the reader's own fields. The app attaches the text and requirement ids again.
            "parsed": brief.model_dump(exclude={"original_text": True, "requirements": {"__all__": {"id"}}}),
        })
    path = common.DATA / "samples.json"
    path.write_text(json.dumps(samples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(samples)} samples in data/samples.json.")


if __name__ == "__main__":
    main()

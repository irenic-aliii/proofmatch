"""Memory and speed of the real pipeline, with and without 48 reranks. Run: python scripts/benchmark.py"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

import common
from app import rank
from app.config import Settings
from app.schemas import ParsedBrief, build_brief

RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
REQUIREMENTS, ITEMS = 6, 8  # 48 reranks
MATCHES = 100

# Used only to time the code while Ali's dev briefs do not exist. They are not evaluation data.
TIMING_ONLY = {
    "video_editing": ["Edit 8 short reels", "Add English subtitles", "Clean style with little on-screen text",
                      "Colour grade the footage", "Add background music", "Past work for a food business"],
    "graphic_design": ["Design a logo", "Design a printed menu", "Make 10 social media posts",
                       "Choose brand colours", "Deliver print-ready files", "Past work for a small shop"],
    "web_development": ["Build an online store", "Accept UPI payments", "Work well on phones",
                        "Fast landing page", "Contact form that sends email", "Past work with small sellers"],
    "content_writing": ["Write 5 blog posts", "Research search keywords", "Write product descriptions",
                        "Friendly tone", "Proofread existing pages", "Past work about health topics"],
}


def timing_briefs() -> list:
    return [build_brief(ParsedBrief.model_validate({
        "is_brief": True, "category": category, "budget_total_inr": None, "communication_languages": [],
        "output_languages": [], "deadline_days": None, "deliverables": [], "missing": [],
        "requirements": [{"text_en": t, "source_text": None, "kind": "must", "skill_tags": []} for t in texts],
    }), "timing only") for category, texts in TIMING_ONLY.items()]


def measure(rerank: bool) -> dict:
    """Runs in its own process, because peak memory never goes down."""
    from app import main  # the web app itself, so its memory is counted too

    index, tuning = common.load_index(), common.load_tuning()
    if (common.DATA / "briefs.json").exists():
        briefs, source = [b.brief for b in common.load_briefs("dev")], "dev briefs"
    else:
        briefs, source = timing_briefs(), "timing-only briefs, not evaluation data"
    reranker = None
    if rerank:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        reranker = TextCrossEncoder(RERANKER, cache_dir=Settings().model_dir, threads=1)

    def match(brief) -> None:
        rank.rank(brief, "proofmatch", index, tuning)
        if reranker:
            people = set(rank.eligible(brief, index)[0])
            texts = [t for t, owner in zip(index.item_texts, index.item_owners) if owner in people][:ITEMS]
            for n in range(REQUIREMENTS):
                list(reranker.rerank(brief.requirements[n % len(brief.requirements)].text_en, texts))

    match(briefs[0])  # warm up: the first match loads the model
    times = []
    for n in range(MATCHES):
        start = time.perf_counter()
        match(briefs[n % len(briefs)])
        times.append(time.perf_counter() - start)
    p50, p95 = np.percentile(times, [50, 95])
    return {"source": source, "briefs": len(briefs), "peak_mb": main.health().peak_memory_mb,
            "p50_s": float(p50), "p95_s": float(p95)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", choices=["plain", "rerank"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        print(json.dumps(measure(args.measure == "rerank")))
        return

    common.load_index()
    on_render = bool(os.environ.get("RENDER"))
    print(f"Ran {'on Render' if on_render else 'LOCALLY, so these are not Render figures'}: "
          f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs")
    for name, label in (("plain", "without reranks"), ("rerank", "with 48 reranks")):
        # One after the other: running both at once would slow each other down.
        # The Docker image blocks model downloads, and it does not hold the reranker.
        done = subprocess.run([sys.executable, __file__, "--measure", name], capture_output=True, text=True,
                              env=os.environ | {"HF_HUB_OFFLINE": "0"})
        if done.returncode:
            print(f"{label}: FAILED (exit {done.returncode}). {(done.stderr.strip().splitlines() or [''])[-1]}")
            continue
        r = json.loads(done.stdout.strip().splitlines()[-1])
        print(f"{label}: peak memory {r['peak_mb']:.0f} MB, match time p50 {r['p50_s']:.3f} s, "
              f"p95 {r['p95_s']:.3f} s ({MATCHES} warm matches over {r['briefs']} {r['source']})")
    print("Goals, on Render only: peak memory under 450 MB and p95 under 3 s.")


if __name__ == "__main__":
    main()

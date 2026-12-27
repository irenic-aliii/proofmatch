"""Ali's labelling tool. Run: python scripts/label.py pairs | grades --split dev|test | claims | second"""

import argparse
import random

import common
from app import rank, search
from common import CLAIMS, GRADES, PAIRS, SEED, stop

PAIR_COUNT = 150
CLAIM_COUNT = 100
SECOND_BRIEFS = 5
GRADE_HELP = """\
3 = portfolio supports nearly every must-have
2 = worth contacting
1 = related work only
0 = not suitable"""


def pick_pairs(briefs, index, count=PAIR_COUNT) -> list[dict]:
    """An equal share from each brief, evenly spaced from its least to its most similar sentence.

    A brief with too few sentences passes the rest of its share to the others.
    """
    by_brief = []
    for tested in briefs:
        people = set(rank.eligible(tested.brief, index)[0])
        items = [i for i, owner in zip(index.item_ids, index.item_owners) if owner in people]
        candidates = []
        for req, vector in zip(tested.brief.requirements,
                               search.embed([r.text_en for r in tested.brief.requirements])):
            for item in items:
                quote, similarity = rank.best_quote(vector, item, index)
                candidates.append(dict(brief_id=tested.id, requirement_id=req.id, item_id=item, quote=quote,
                                       similarity=float(similarity)))
        by_brief.append(candidates)

    count = min(count, sum(map(len, by_brief)))
    quotas = [0] * len(by_brief)
    while sum(quotas) < count:
        for n, candidates in enumerate(by_brief):
            quotas[n] += quotas[n] < len(candidates) and sum(quotas) < count

    picked = []
    for quota, candidates in zip(quotas, by_brief):
        if not quota:
            continue
        low, high = min(c["similarity"] for c in candidates), max(c["similarity"] for c in candidates)
        for step in range(quota):
            target = low + (high - low) * step / max(quota - 1, 1)
            nearest = min(candidates, key=lambda c: abs(c["similarity"] - target))
            candidates.remove(nearest)
            picked.append(nearest)
    random.Random(SEED).shuffle(picked)
    return picked


def current_pairs(briefs, index) -> list[dict]:
    pairs = pick_pairs(briefs, index)
    if len(pairs) < PAIR_COUNT:
        stop(f"The dev briefs give only {len(pairs)} different quotes and the plan needs {PAIR_COUNT}: Ali must widen "
             "the budget or language of some dev briefs, or record a smaller number in docs/decisions.md.")
    return pairs


def pick_people(briefs, index, tuning) -> list[dict]:
    rows = []
    for tested in briefs:
        people = common.pool(tested, index, tuning)
        random.Random(f"{SEED}{tested.id}").shuffle(people)
        rows += [dict(brief_id=tested.id, freelancer_id=person,
                      shown_hash=common.short_hash(common.grader_view(tested.brief, person, index)))
                 for person in people]
    return rows


def pick_claims(briefs, index, tuning, count=CLAIM_COUNT) -> list[dict]:
    """A random sample of the quotes ProofMatch shows, whether labelled found or possible."""
    claims = [
        dict(brief_id=tested.id, freelancer_id=match.freelancer.id, requirement_id=e.requirement_id,
             item_id=e.item_id, quote=e.quote)
        for tested in briefs
        for match in rank.rank(tested.brief, "proofmatch", index, tuning, limit=5).matches
        for e in match.evidence if e.quote
    ]
    return random.Random(SEED).sample(claims, min(count, len(claims)))


def pick_second(briefs) -> list:
    chosen = {b.id for b in random.Random(SEED).sample(briefs, min(SECOND_BRIEFS, len(briefs)))}
    return [b for b in briefs if b.id in chosen]


def label_quotes(items, name, fields, briefs, index) -> bool:
    by_id = {b.id: b.brief for b in briefs}
    texts = dict(zip(index.item_ids, index.item_texts))
    common.quote_labels(items, name, fields)

    def show(item):
        requirement = next(r for r in by_id[item["brief_id"]].requirements if r.id == item["requirement_id"])
        print(f"The client wants:  {requirement.text_en}\n\nQuote:             \"{item['quote']}\"\n\n"
              f"From this work item:\n{texts[item['item_id']]}\n\n"
              "Does the quote show work that supports what the client wants?  1 = yes, 0 = no")

    return common.ask(items, name, fields, [f for f in fields if f not in ("similarity", "label")], "01", show)


def label_people(briefs, name, index, tuning) -> bool:
    by_id = {b.id: b.brief for b in briefs}

    def show(item):
        print(common.grader_view(by_id[item["brief_id"]], item["freelancer_id"], index) + f"\n\n{GRADE_HELP}")

    return common.ask(pick_people(briefs, index, tuning), name, GRADES, GRADES[:-1], "0123", show)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pairs", help=f"{PAIR_COUNT} dev quotes, used to choose the threshold")
    grades = commands.add_parser("grades", help="grade everyone in the pooled top fives")
    grades.add_argument("--split", choices=["dev", "test"], required=True)
    commands.add_parser("claims", help=f"about {CLAIM_COUNT} ProofMatch quotes on the test briefs")
    commands.add_parser("second", help=f"a second person grades {SECOND_BRIEFS} test briefs")
    args = parser.parse_args(argv)

    if args.command == "pairs":
        common.refuse_after_test_use()
        if common.load_tuning().frozen:
            stop("data/settings.json is frozen, so the dev pairs can no longer change.")
        briefs, index = common.load_briefs("dev"), common.load_index()
        label_quotes(current_pairs(briefs, index), "pairs.csv", PAIRS, briefs, index)
        return
    if args.command == "grades" and args.split == "dev":
        label_people(common.load_briefs("dev"), "grades.csv", common.load_index(), common.load_tuning())
        return

    briefs, index, tuning, run = common.open_test(f"label.py {args.command}")
    if args.command == "grades":
        done = label_people(briefs, "grades.csv", index, tuning)
    elif args.command == "second":
        done = label_people(pick_second(briefs), "second_grader.csv", index, tuning)
    else:
        pools = {b.id: common.pool(b, index, tuning) for b in briefs}
        missing = common.current_grades("grades.csv", briefs, pools, index)[1]
        if missing:
            stop(f"Claims come after grading: {missing} people in the test pools have no grade. "
                 "Ali must finish python scripts/label.py grades --split test.")
        done = label_quotes(pick_claims(briefs, index, tuning), "claims.csv", CLAIMS, briefs, index)
    common.log_test(run, "finished" if done else "paused")


if __name__ == "__main__":
    main()

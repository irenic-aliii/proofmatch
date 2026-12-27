"""Compare the four methods on Ali's grades. Run: python scripts/evaluate.py --split dev|test [--reader]

--reader measures the brief reader instead, with live provider calls.
"""

import argparse
import datetime
import json
import math

import numpy as np

import common
from app import rank
from common import BASELINES, CLAIMS, METHODS, SEED, stop

RESAMPLES = 10_000
WORDING = "in this small test"
# Shown with every result. Change it only if people redo the briefs and labels.
LABELLED_BY = "an LLM judge (Claude)"
EPSILON = 1e-9
READER = ["brief_id", "requirement_id", "expected", "reader_output", "label"]


# --- metrics ---

def ndcg(top: list[int], everyone: list[int]) -> float:
    """nDCG@5 with gain 2^grade - 1. The ideal order comes from the whole graded pool; an all-zero pool scores 0."""
    def dcg(grades):
        return sum((2 ** g - 1) / math.log2(place + 2) for place, g in enumerate(grades[:5]))
    ideal = dcg(sorted(everyone, reverse=True))
    return dcg(top) / ideal if ideal else 0.0


def precision_at_3(top: list[int]) -> float:
    return sum(g >= 2 for g in top[:3]) / 3


def compare(ours: list[float], theirs: list[float]) -> dict:
    """Mean paired difference, its bootstrap 95% interval over briefs, and briefs won, lost and tied."""
    difference = np.array(ours) - np.array(theirs)
    draws = np.random.default_rng(SEED).integers(0, len(difference), (RESAMPLES, len(difference)))
    low, high = np.percentile(difference[draws].mean(axis=1), [2.5, 97.5])
    return {
        "difference": float(difference.mean()), "interval_95": [float(low), float(high)],
        "won": int((difference > EPSILON).sum()), "lost": int((difference < -EPSILON).sum()),
        "tied": int((abs(difference) <= EPSILON).sum()),
    }


def agreement(first: dict, second: dict, missing: int) -> dict | None:
    """How often the second grader gave the same grade, only once nobody in the five pools is missing."""
    if missing or not second:
        return None
    return {
        "people": len(second), "briefs": len({k[0] for k in second}),
        "same_grade": sum(first[k] == second[k] for k in second) / len(second),
        "within_one": sum(abs(first[k] - second[k]) <= 1 for k in second) / len(second),
    }


# --- ranking ---

def mean_ndcg(briefs, tops, pools, grades) -> list[float]:
    return [ndcg([grades[b.id, p] for p in tops[b.id]], [grades[b.id, p] for p in pools[b.id]]) for b in briefs]


def dev_choices(briefs, index, tuning, pools, grades) -> dict:
    """The plan's rules for k and the gate. Nothing here changes data/settings.json."""
    scores = {}
    for v in common.dev_variants(tuning):
        tops = {b.id: common.top_five(b.brief, "proofmatch", index, v) for b in briefs}
        scores[v.k, v.gate_affects_ranking] = float(np.mean(mean_ndcg(briefs, tops, pools, grades)))
    k = 10 if scores[10, False] > scores[60, False] + EPSILON else 60
    gate = (k, True) in scores and scores[k, True] >= scores[k, False] - EPSILON
    return {"scores": scores, "k": k, "gate_affects_ranking": gate}


def judged_claims(briefs, index, tuning) -> dict:
    """Evidence precision, only once every sampled claim is judged."""
    from label import pick_claims  # label.py owns the sample
    wanted = pick_claims(briefs, index, tuning)
    labels = [int(r["label"]) for r in common.quote_labels(wanted, "claims.csv", CLAIMS)]
    done = bool(wanted) and len(labels) == len(wanted)
    return {"judged": len(labels), "sampled": len(wanted), "precision": sum(labels) / len(labels) if done else None}


def run(split: str) -> dict:
    decoys = set(common.read_json("decoys.json", "the list of decoy ids belongs with data/profiles.json."))
    if split == "test":
        briefs, index, tuning, number = common.open_test("evaluate.py")
    else:
        briefs, index, tuning = common.load_briefs("dev"), common.load_index(), common.load_tuning()
    pools = {b.id: common.pool(b, index, tuning) for b in briefs}
    grades, missing = common.current_grades("grades.csv", briefs, pools, index)
    if missing:
        stop(f"No results yet: {missing} of {sum(map(len, pools.values()))} pooled people have no current grade. "
             f"Ali must finish python scripts/label.py grades --split {split}.")

    tops = {m: {b.id: common.top_five(b.brief, m, index, tuning) for b in briefs} for m in METHODS}
    scores = {m: mean_ndcg(briefs, tops[m], pools, grades) for m in METHODS}
    result = {
        "split": split, "date": datetime.date.today().isoformat(), "n": len(briefs), "wording": WORDING,
        "labelled_by": LABELLED_BY,
        "synthetic_profiles": sum(f.origin == "synthetic" for f in index.freelancers.values()),
        "settings": tuning.model_dump(),
        "precision_target_met": tuning.precision_target_met,
        "measured_precision": tuning.measured_precision,
        "pairs_at_or_above_threshold": tuning.pairs_at_or_above_threshold,
        "methods": {m: {
            "ndcg_at_5": float(np.mean(scores[m])),
            "precision_at_3": float(np.mean(
                [precision_at_3([grades[b.id, p] for p in tops[m][b.id]]) for b in briefs])),
            "decoys_in_top_5": float(np.mean([len(decoys & set(tops[m][b.id])) for b in briefs])),
        } for m in METHODS},
        # max keeps the first of equals, in the order of BASELINES
        "strongest_baseline": max(BASELINES, key=lambda m: np.mean(scores[m])),
        "comparisons": {m: compare(scores["proofmatch"], scores[m]) for m in BASELINES},
        "all_zero_briefs": [b.id for b in briefs
                            if pools[b.id] and not any(grades[b.id, p] for p in pools[b.id])],
        "no_eligible_briefs": [b.id for b in briefs if not pools[b.id]],
        "briefs": [{
            "id": b.id, "language": b.language, "eligible": len(rank.eligible(b.brief, index)[0]),
            "graded_pool": len(pools[b.id]), "ndcg_at_5": {m: scores[m][n] for m in METHODS},
            "top_five": {m: tops[m][b.id] for m in METHODS},
        } for n, b in enumerate(briefs)],
    }
    if split == "test":
        from label import pick_second
        second, left = common.current_grades("second_grader.csv", pick_second(briefs), pools, index)
        result["run_number"] = number
        result["claims"] = judged_claims(briefs, index, tuning)
        result["second_grader"] = agreement(grades, second, left)
        result["second_grader_progress"] = {"graded": len(second), "needed": len(second) + left}
    else:
        result["choices"] = dev_choices(briefs, index, tuning, pools, grades)
    return result


# --- output ---

def difference_line(baseline: str, c: dict) -> str:
    return (f"ProofMatch minus {baseline}: {c['difference']:+.3f} (95% interval {c['interval_95'][0]:+.3f} to "
            f"{c['interval_95'][1]:+.3f}); won {c['won']}, lost {c['lost']}, tied {c['tied']}")


def report(r: dict) -> str:
    strongest = r["strongest_baseline"]
    eligible = [b["eligible"] for b in r["briefs"]]
    graded = [b["graded_pool"] for b in r["briefs"]]
    lines = [
        f"{r['split']} split, {r['n']} briefs, {r['synthetic_profiles']} synthetic profiles. "
        "Exploratory: the intervals come from very few briefs.", "",
        f"{'method':<12}{'nDCG@5':>8}{'P@3':>8}{'decoys in top 5':>18}",
        *(f"{m:<12}{v['ndcg_at_5']:>8.3f}{v['precision_at_3']:>8.3f}{v['decoys_in_top_5']:>18.2f}"
          for m, v in r["methods"].items()),
        "Goal for ProofMatch: 0.25 or fewer decoys in the top 5.", "",
        f"Strongest baseline {WORDING}: {strongest}",
        difference_line(strongest, r["comparisons"][strongest]),
        *(difference_line(m, c) for m, c in r["comparisons"].items() if m != strongest), "",
        f"Eligible people per brief: {min(eligible)} to {max(eligible)}, mean {np.mean(eligible):.1f}",
        f"Graded pool per brief: {min(graded)} to {max(graded)}, mean {np.mean(graded):.1f}",
        f"Briefs where the whole pool is graded 0: {', '.join(r['all_zero_briefs']) or 'none'}",
        f"Briefs where nobody is eligible (every method scores 0): {', '.join(r['no_eligible_briefs']) or 'none'}",
    ]
    if r["precision_target_met"] is None:
        lines.append("Evidence threshold: not chosen yet.")
    else:
        lines.append(
            f"Evidence precision target of 80% was {'' if r['precision_target_met'] else 'not '}achieved on dev. "
            f"Measured: {r['measured_precision']:.0%} on {r['pairs_at_or_above_threshold']} pairs.")
    if "claims" in r:
        c = r["claims"]
        if c["precision"] is None:
            lines.append(f"Evidence precision on test: not measured yet, {c['judged']} of {c['sampled']} claims "
                         "judged (python scripts/label.py claims).")
        else:
            lines.append(f"Evidence precision on test: {c['precision']:.0%} of {c['judged']} claims (goal 80%).")
            if c["precision"] < 0.8 and r["precision_target_met"] and not r["settings"]["live_label_downgraded"]:
                lines.append('Below 80%: Ali must set "live_label_downgraded": true in data/settings.json. '
                             "Change nothing else.")
    if "second_grader" in r:
        s = r["second_grader"]
        if not s:
            done = r["second_grader_progress"]
            lines.append(f"Second grader: not finished, {done['graded']} of {done['needed']} people graded "
                         "(python scripts/label.py second).")
        else:
            lines.append(f"Second grader: same grade for {s['same_grade']:.0%} of {s['people']} people on "
                         f"{s['briefs']} briefs, within one grade for {s['within_one']:.0%}.")
    if "choices" in r:
        choice = r["choices"]
        lines += ["", "Dev-only choices (ProofMatch nDCG@5):"]
        lines += [f"  k={k}, gate {'on' if gate else 'off'}: {score:.3f}"
                  for (k, gate), score in choice["scores"].items()]
        if not r["precision_target_met"]:
            lines.append("  gate on: not tried, because the 80% precision target has not been met.")
        now = r["settings"]
        lines.append(f"  The plan's rules give k={choice['k']}, gate_affects_ranking="
                     f"{str(choice['gate_affects_ranking']).lower()}. data/settings.json has k={now['k']}, "
                     f"gate_affects_ranking={str(now['gate_affects_ranking']).lower()}; this script never changes it.")
    return "\n".join(lines)


def save_results(changes: dict) -> None:
    """Ranking results and reader accuracy share data/results.json, so each run keeps the other's part."""
    path = common.DATA / "results.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps(old | changes, indent=2) + "\n", encoding="utf-8")


# --- reader accuracy ---

def reader_accuracy(briefs, settings) -> dict:
    """Budget and deadline are compared by code. Ali marks whether each hand-written requirement was found."""
    outputs, items = {}, []
    for number, b in enumerate(briefs, 1):
        print(f"Reading brief {number} of {len(briefs)}")
        outputs[b.id] = common.read_live(b.brief.original_text, settings)
        listed = "\n".join(f"[{r.kind}] {r.text_en}" for r in outputs[b.id].requirements) or "(nothing)"
        items += [dict(brief_id=b.id, requirement_id=r.id, expected=f"[{r.kind}] {r.text_en}", reader_output=listed)
                  for r in b.brief.requirements]

    def show(item):
        print(f"You wrote:  {item['expected']}\n\nThe reader found:\n{item['reader_output']}\n\n"
              "Is what you wrote in the reader's list, with the same meaning?  1 = yes, 0 = no")

    if not common.ask(items, "reader.csv", READER, READER[:-1], "01", show):
        stop("No reader accuracy until every requirement is marked.")
    marks = {tuple(r[k] for k in READER[:-1]): int(r["label"])
             for r in common.read_labels("reader.csv", READER, "01", READER[:-1])}

    result = {}
    for language in ("english", "hinglish"):
        group = [b for b in briefs if b.language == language]
        if not group:
            continue
        found = [marks[tuple(i[k] for k in READER[:-1])] for i in items if i["brief_id"] in {b.id for b in group}]
        result[language] = {
            "briefs": len(group),
            "budget": float(np.mean([outputs[b.id].budget_total_inr == b.brief.budget_total_inr for b in group])),
            "deadline": float(np.mean([outputs[b.id].deadline_days == b.brief.deadline_days for b in group])),
            "category": float(np.mean([outputs[b.id].category == b.brief.category for b in group])),
            "requirements_found": sum(found) / len(found), "requirements": len(found),
        }
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--reader", action="store_true", help="measure the brief reader, with live provider calls")
    args = parser.parse_args(argv)

    if args.reader:
        settings = common.reader_settings()
        if args.split == "test":
            briefs, _, _, number = common.open_test("evaluate.py --reader", settings.llm_model)
        else:
            briefs = common.load_briefs("dev")
        accuracy = reader_accuracy(briefs, settings)
        lines = [f"{language}, {a['briefs']} briefs: budget {a['budget']:.0%}, deadline {a['deadline']:.0%} "
                 f"(goal 90% each), category {a['category']:.0%}, requirements found {a['requirements_found']:.0%} "
                 f"of {a['requirements']} (goal 80%)" for language, a in accuracy.items()]
        if args.split == "test":
            common.log_test(number, "finished: " + "; ".join(lines))
            save_results({"reader": accuracy, "reader_setup": {
                "model": settings.llm_model, "prompt_version": common.PROMPT_VERSION, "run_number": number}})
        print(f"\nReader accuracy, {args.split} split\n" + "\n".join(lines))
        return

    result = run(args.split)
    if args.split == "test":
        strongest = result["strongest_baseline"]
        scores = ", ".join(f"{m} {v['ndcg_at_5']:.3f}" for m, v in result["methods"].items())
        difference = difference_line(strongest, result["comparisons"][strongest])
        common.log_test(result["run_number"], f"finished: {scores} nDCG@5 on {result['n']} briefs. {difference}. "
                                              f"Settings: {json.dumps(result['settings'])}")
        save_results(result)
    print(report(result))


if __name__ == "__main__":
    main()

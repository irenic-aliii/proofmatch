"""Choose the evidence threshold from Ali's dev pairs. Run: python scripts/choose_threshold.py"""

import json

import common
from common import PAIRS, stop
from label import PAIR_COUNT, current_pairs

TARGET = 0.80
MIN_PAIRS = 20


def choose(pairs: list[tuple[float, int]]) -> tuple[float, float, int, bool] | None:
    """(threshold, precision, pairs at or above it, target met), or None with fewer than MIN_PAIRS pairs."""
    options = []
    for t in sorted({similarity for similarity, _ in pairs}):
        labels = [label for similarity, label in pairs if similarity >= t]
        if len(labels) >= MIN_PAIRS:
            options.append((t, sum(labels) / len(labels), len(labels)))
    if not options:
        return None
    for option in options:
        if option[1] >= TARGET:
            return *option, True
    # Quotes are then only "possible evidence", so losing a good one costs more than showing a weak one: take the best
    # F2 score (recall counts more than precision). max keeps the first of equals, the lowest threshold.
    good = sum(label for _, label in pairs)
    return *max(options, key=lambda o: 5 * o[1] * o[2] / (4 * good + o[2])), False


def leave_one_out(pairs: dict[str, list[tuple[float, int]]]) -> tuple[int, int]:
    """Choose on all briefs but one, apply to that one: (right, total) over every brief."""
    right = total = 0
    for left_out, held in pairs.items():
        chosen = choose([p for brief, rows in pairs.items() if brief != left_out for p in rows])
        if chosen:
            labels = [label for similarity, label in held if similarity >= chosen[0]]
            right, total = right + sum(labels), total + len(labels)
    return right, total


def labelled_pairs(dev, index) -> dict[str, list[tuple[float, int]]]:
    """Ali's (similarity, label) pairs for each dev brief, once all are labelled and still match the data."""
    rows = common.read_labels("pairs.csv", PAIRS, "01", PAIRS[:4])
    if not rows:
        stop("Missing data/labels/pairs.csv: Ali must label the dev pairs with python scripts/label.py pairs.")
    outside = {r["brief_id"] for r in rows} - {b.id for b in dev}
    if outside:
        stop(f"Refused: data/labels/pairs.csv has pairs from briefs that are not dev briefs: {sorted(outside)}")
    rows = common.quote_labels(current_pairs(dev, index), "pairs.csv", PAIRS)
    if len(rows) < PAIR_COUNT:
        stop(f"Only {len(rows)} of {PAIR_COUNT} dev pairs are labelled: Ali must finish python scripts/label.py pairs.")
    pairs: dict[str, list[tuple[float, int]]] = {}
    for r in rows:
        pairs.setdefault(r["brief_id"], []).append((float(r["similarity"]), int(r["label"])))
    return pairs


def main() -> None:
    common.refuse_after_test_use()
    settings = common.read_json("settings.json", "restore it from git.")
    if settings.get("frozen"):
        stop("data/settings.json is frozen, so the threshold can no longer change.")
    pairs = labelled_pairs(common.load_briefs("dev"), common.load_index())
    threshold, precision, count, met = choose([p for brief in pairs.values() for p in brief])
    settings |= {"threshold": threshold, "precision_target_met": met, "measured_precision": precision,
                 "pairs_at_or_above_threshold": count}
    (common.DATA / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    print(f"Threshold {threshold:.4f}: precision {precision:.0%} on {count} of {PAIR_COUNT} dev pairs.")
    print("The pairs are spread evenly over similarity, so this is not the precision of the quotes people will see. "
          "The test claims measure that.")
    if not met:
        print(f"Evidence precision target of 80% was not achieved. Measured: {precision:.0%} on {count} pairs.\n"
              "Quotes will be shown as possible evidence, and the gate must stay out of the ranking.")
        if settings.get("gate_affects_ranking"):
            print('Ali must set "gate_affects_ranking": false in data/settings.json.')
    right, total = leave_one_out(pairs)
    print("Leaving out one dev brief at a time: "
          + (f"precision {right / total:.0%} on {total} held-out pairs." if total else "no held-out pair reached it."))
    print("Saved to data/settings.json.")


if __name__ == "__main__":
    main()

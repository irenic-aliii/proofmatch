"""Every brief, profile, grade and label here is made up, lives in tmp_path and is never evaluation data."""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchmark  # noqa: E402
import check_hinglish  # noqa: E402
import choose_threshold  # noqa: E402
import common  # noqa: E402
import evaluate  # noqa: E402
import judge  # noqa: E402
import label  # noqa: E402
from app import search  # noqa: E402
from app.schemas import Freelancer  # noqa: E402

SETTINGS = {
    "k": 60, "threshold": None, "gate_affects_ranking": False, "use_reranker": False, "precision_target_met": None,
    "measured_precision": None, "pairs_at_or_above_threshold": None, "frozen": False,
}
CHOSEN = {"threshold": 0.1, "precision_target_met": True, "measured_precision": 0.85,
          "pairs_at_or_above_threshold": 40}
WORDS = "logo menu poster reel shop blog card flyer".split()


def fake_embed(texts):
    vectors = np.array([[0.2 + t.lower().split().count(w) for w in WORDS] for t in texts], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def fake_index():
    people, ids, owners, texts, sentences = {}, [], [], [], {}
    for n in range(12):
        person = f"fake{n:02}"
        text = f"FAKE {WORDS[n % 8]} work. FAKE {WORDS[(n * 3 + 1) % 8]} work."
        people[person] = Freelancer(
            id=person, name=f"Fake Person {n}", primary_category="graphic_design", secondary_category=None,
            city="Nowhere", communication_languages=["English"], skills=["logo-design"] if n % 2 else [],
            min_project_inr=1, origin="synthetic", items=[])
        ids.append(f"{person}-1")
        owners.append(person)
        texts.append(text)
        sentences[ids[-1]] = (parts := search.split_sentences(text), fake_embed(parts))
    return search.Index(people, ids, owners, texts, fake_embed(texts), sentences)


def fake_brief(id, split, *wants, language="english"):
    return {
        "id": id, "split": split, "language": language, "original_text": f"FAKE brief {id}", "is_brief": True,
        "category": "graphic_design", "budget_total_inr": None, "communication_languages": [],
        "output_languages": [], "deadline_days": None, "deliverables": [], "missing": [],
        "requirements": [{"text_en": w, "source_text": None, "kind": "must", "skill_tags": ["logo-design"]}
                         for w in wants],
    }


BRIEFS = [fake_brief(f"fake-{split[0]}{n}", split, WORDS[n % 8], f"{WORDS[n * 3 % 8]} {WORDS[n % 5]}")
          for split, count in (("dev", 10), ("test", 20)) for n in range(1, count + 1)]


@pytest.fixture
def data(tmp_path, monkeypatch):
    (tmp_path / "labels").mkdir()
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "load_index", fake_index)
    monkeypatch.setattr(common, "RUN_LOG", tmp_path / "test_runs.md")
    monkeypatch.setattr(search, "embed", fake_embed)
    write(tmp_path / "settings.json", SETTINGS)
    write(tmp_path / "briefs.json", BRIEFS)
    write(tmp_path / "decoys.json", ["fake00", "fake03"])
    return tmp_path


def write(path, value):
    path.write_text(json.dumps(value))


def write_csv(path, fields, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def pools(split):
    index, tuning = fake_index(), common.load_tuning()
    return {b.id: common.pool(b, index, tuning) for b in common.load_briefs(split)}


def grade_all(data, split, grade=lambda n: n % 4, name="grades.csv", skip=0, briefs=None):
    briefs = briefs or common.load_briefs(split)
    people = label.pick_people(briefs, common.load_index(), common.load_tuning())
    write_csv(data / "labels" / name, common.GRADES,
              [(*p.values(), grade(n)) for n, p in enumerate(people)][skip:])
    return people


def label_pairs(data, right=lambda similarity: similarity >= 0.7):
    pairs = label.current_pairs(common.load_briefs("dev"), common.load_index())
    write_csv(data / "labels" / "pairs.csv", common.PAIRS,
              [(*p.values(), int(right(p["similarity"]))) for p in pairs])
    return pairs


def change_settings(data, **changes):
    path = data / "settings.json"
    write(path, json.loads(path.read_text()) | changes)


@pytest.fixture
def frozen(data, capsys):
    """Everything Ali does before the first test run."""
    label_pairs(data)
    choose_threshold.main()
    change_settings(data, frozen=True)
    capsys.readouterr()
    return data


def log(data):
    return (data / "test_runs.md").read_text()


def answers(monkeypatch, *typed):
    """Type these, then stop like Ctrl-D."""
    left = iter(typed)

    def fake_input(prompt=""):
        try:
            return next(left)
        except StopIteration:
            raise EOFError
    monkeypatch.setattr("builtins.input", fake_input)


# --- metrics ---

def test_ndcg_by_hand():
    # gains 7, 0, 3 at places 1, 2, 3; the best order of the pool is 3, 2, 1, 0
    got = 7 / 1 + 0 + 3 / 2
    ideal = 7 / 1 + 3 / math.log2(3) + 1 / 2
    assert evaluate.ndcg([3, 0, 2], [0, 1, 2, 3]) == pytest.approx(got / ideal)
    assert evaluate.ndcg([3, 0, 2], [0, 1, 2, 3]) == pytest.approx(0.90495, abs=1e-5)


def test_ndcg_counts_only_five_places():
    assert evaluate.ndcg([0, 0, 0, 0, 0, 3], [3, 0, 0, 0, 0, 0]) == 0
    assert evaluate.ndcg([1] * 5, [1] * 9) == 1


def test_ndcg_of_an_all_zero_pool_is_zero():
    assert evaluate.ndcg([0, 0], [0, 0, 0]) == 0


def test_precision_at_3():
    assert evaluate.precision_at_3([3, 1, 2, 3, 3]) == pytest.approx(2 / 3)
    assert evaluate.precision_at_3([2]) == pytest.approx(1 / 3)


def test_compare_counts_and_repeats():
    c = evaluate.compare([0.9, 0.5, 0.4, 0.4], [0.5, 0.5, 0.5, 0.2])
    assert (c["won"], c["lost"], c["tied"]) == (2, 1, 1)
    assert c["difference"] == pytest.approx(0.125)
    low, high = c["interval_95"]
    assert low < 0.125 < high
    assert c == evaluate.compare([0.9, 0.5, 0.4, 0.4], [0.5, 0.5, 0.5, 0.2])


def test_bootstrap_is_paired():
    # The briefs differ a lot from each other, but the difference is always 0.1.
    assert evaluate.compare([1.0, 0.5, 0.1], [0.9, 0.4, 0.0])["interval_95"] == pytest.approx([0.1, 0.1])


def test_second_grader_agreement():
    first = {("b", "p1"): 3, ("b", "p2"): 2, ("b", "p3"): 0, ("old", "p"): 1}
    second = {("b", "p1"): 3, ("b", "p2"): 1, ("b", "p3"): 2}
    a = evaluate.agreement(first, second, 0)
    assert (a["people"], a["briefs"]) == (3, 1)
    assert a["same_grade"] == pytest.approx(1 / 3)
    assert a["within_one"] == pytest.approx(2 / 3)
    assert evaluate.agreement(first, second, 1) is None and evaluate.agreement(first, {}, 0) is None


def test_a_partial_second_grading_has_no_agreement_figure(frozen, capsys):
    grade_all(frozen, "test")
    second = label.pick_second(common.load_briefs("test"))
    people = grade_all(frozen, "test", name="second_grader.csv", briefs=second, skip=1)
    evaluate.main(["--split", "test"])
    r = json.loads((frozen / "results.json").read_text())
    assert r["second_grader"] is None
    assert r["second_grader_progress"] == {"graded": len(people) - 1, "needed": len(people)}
    assert f"not finished, {len(people) - 1} of {len(people)} people graded" in capsys.readouterr().out
    grade_all(frozen, "test", name="second_grader.csv", briefs=second)
    evaluate.main(["--split", "test"])
    assert json.loads((frozen / "results.json").read_text())["second_grader"]["people"] == len(people)


# --- threshold ---

def spaced(labels, top=0.9):
    """One pair per label, similarity falling by 0.01."""
    return [(round(top - n / 100, 2), v) for n, v in enumerate(labels)]


def test_threshold_is_the_lowest_that_reaches_the_target():
    # 16 of 20 is exactly 80%; the 21st, a yes, still passes; then four noes pull it below.
    pairs = spaced([1] * 16 + [0] * 4 + [1] + [0] * 4)
    assert choose_threshold.choose(pairs) == (0.7, pytest.approx(17 / 21), 21, True)


def test_exactly_80_percent_is_enough():
    assert choose_threshold.choose(spaced([1] * 16 + [0] * 9)) == (0.71, 0.8, 20, True)


def test_threshold_may_sit_below_a_value_that_failed():
    pairs = spaced([0] * 5 + [1] * 15 + [1] * 10)
    assert choose_threshold.choose(pairs)[0] == 0.61


def test_threshold_ignores_a_precise_top_with_too_few_pairs():
    # The first 19 are all right, but a threshold needs 20 pairs; every larger set is below 80%.
    pairs = [(0.9, 1)] * 15 + spaced([0] * 25, top=0.5)
    assert choose_threshold.choose(pairs) == (0.46, 0.75, 20, False)


def test_missed_target_prefers_finding_good_quotes_over_precision():
    # Top 20: 10 of 16 good ones, F2 = 50/84. Top 26: all 16, F2 = 80/90, although the precision is only a little higher.
    pairs = spaced([1, 0] * 10 + [1] * 6 + [0] * 4 + [0] * 40)
    threshold, precision, count, met = choose_threshold.choose(pairs)
    assert (threshold, precision, count, met) == (0.65, pytest.approx(16 / 26), 26, False)


def test_threshold_counts_equal_similarities_together():
    pairs = [(0.9, 1)] * 16 + [(0.8, 0)] * 10
    assert choose_threshold.choose(pairs) == (0.8, pytest.approx(16 / 26), 26, False)


def test_no_threshold_with_fewer_than_20_pairs():
    assert choose_threshold.choose([(0.9, 1)] * 19) is None


def test_leave_one_out_never_scores_the_briefs_it_chose_on():
    good, bad = [(0.9, 1)] * 20, [(0.9, 0)] * 5
    # Without "bad": 20 of 20, and all 5 of bad are wrong. Without "good": only 5 pairs, no threshold.
    assert choose_threshold.leave_one_out({"good": good, "bad": bad}) == (0, 5)


def test_choose_threshold_saves_only_its_four_settings(data, capsys):
    pairs = label_pairs(data)
    choose_threshold.main()
    threshold, precision, count, met = choose_threshold.choose(
        [(p["similarity"], int(p["similarity"] >= 0.7)) for p in pairs])
    assert met
    assert json.loads((data / "settings.json").read_text()) == SETTINGS | {
        "threshold": threshold, "precision_target_met": True, "measured_precision": precision,
        "pairs_at_or_above_threshold": count}
    assert "not the precision of the quotes people will see" in capsys.readouterr().out


def test_choose_threshold_reports_a_missed_target(data, capsys):
    label_pairs(data, right=lambda s: False)
    choose_threshold.main()
    assert json.loads((data / "settings.json").read_text())["precision_target_met"] is False
    assert "Evidence precision target of 80% was not achieved. Measured: 0%" in capsys.readouterr().out


@pytest.mark.parametrize("brief", ["fake-t1", "unknown"])
def test_choose_threshold_refuses_anything_but_dev_briefs(data, brief):
    label_pairs(data)
    with (data / "labels" / "pairs.csv").open("a") as file:
        file.write(f"{brief},r1,x,FAKE,0.5,1\n")
    with pytest.raises(SystemExit, match="not dev briefs"):
        choose_threshold.main()
    assert json.loads((data / "settings.json").read_text()) == SETTINGS


def test_choose_threshold_refuses_when_unfinished_or_frozen(data):
    label_pairs(data)
    path = data / "labels" / "pairs.csv"
    path.write_text("".join(path.read_text().splitlines(True)[:-1]))
    with pytest.raises(SystemExit, match="149 of 150"):
        choose_threshold.main()
    change_settings(data, frozen=True)
    with pytest.raises(SystemExit, match="frozen"):
        choose_threshold.main()


def test_choose_threshold_refuses_pairs_from_an_older_profile(data, monkeypatch):
    label_pairs(data)
    edited = fake_index()
    sentences, vectors = edited.sentences["fake00-1"]
    edited.sentences["fake00-1"] = ([s + " Edited." for s in sentences], vectors)
    monkeypatch.setattr(common, "load_index", lambda: edited)
    with pytest.raises(SystemExit, match="no longer match"):
        choose_threshold.main()


# --- pools and results ---

def test_pool_holds_each_person_once_and_covers_every_method(data):
    index, tuning = fake_index(), common.load_tuning()
    for b in common.load_briefs("test"):
        tops = [common.top_five(b.brief, m, index, tuning) for m in common.METHODS]
        pool = common.pool(b, index, tuning)
        assert set(pool) == {p for top in tops for p in top}
        assert len(pool) == len(set(pool)) < sum(map(len, tops))


def test_dev_pool_covers_the_settings_being_compared(data, monkeypatch):
    tuning = common.load_tuning()
    assert [(v.k, v.gate_affects_ranking) for v in common.dev_variants(tuning)] == [(60, False), (10, False)]
    missed = tuning.model_copy(update={"threshold": 0.5, "precision_target_met": False})
    assert not any(v.gate_affects_ranking for v in common.dev_variants(missed))
    ready = tuning.model_copy(update={"threshold": 0.5, "precision_target_met": True})
    assert len(common.dev_variants(ready)) == 4
    monkeypatch.setattr(common, "top_five", lambda brief, method, index, v: [f"{v.k}{v.gate_affects_ranking}"])
    pool = common.pool(common.load_briefs("dev")[0], None, ready)
    assert pool == ["10False", "10True", "60False", "60True"]
    assert common.pool(common.load_briefs("test")[0], None, ready) == ["60False"]


@pytest.mark.parametrize("split", ["dev", "test"])
def test_no_results_while_a_grade_is_missing(frozen, capsys, split):
    data = frozen
    total = len(grade_all(data, split, skip=1))
    with pytest.raises(SystemExit) as stopped:
        evaluate.main(["--split", split])
    assert f"1 of {total} pooled people have no current grade" in str(stopped.value)
    assert capsys.readouterr().out == ""
    assert not (data / "results.json").exists()
    if split == "test":
        assert "run 1 started" in log(data) and "finished:" not in log(data)


def test_dev_report_leaves_settings_alone(data, capsys):
    grade_all(data, "dev")
    evaluate.main(["--split", "dev"])
    out = capsys.readouterr().out
    assert all(m in out for m in common.METHODS)
    assert "k=10, gate off" in out and "gate on: not tried" in out
    assert json.loads((data / "settings.json").read_text()) == SETTINGS
    assert not (data / "results.json").exists()


def test_dev_choices_keep_60_on_a_tie_and_the_gate_unless_it_hurts(data):
    write(data / "settings.json", SETTINGS | CHOSEN)
    tuning, index, briefs = common.load_tuning(), fake_index(), common.load_briefs("dev")
    people = pools("dev")
    grades = {(b, p): 1 for b, pool in people.items() for p in pool}
    choice = evaluate.dev_choices(briefs, index, tuning, people, grades)
    assert (choice["k"], choice["gate_affects_ranking"]) == (60, True)


def test_dev_choices_follow_the_scores(data, monkeypatch):
    write(data / "settings.json", SETTINGS | CHOSEN)
    good = {(10, False)}  # the only setting that finds the good person
    monkeypatch.setattr(common, "top_five", lambda brief, method, index, v:
                        ["good"] if (v.k, v.gate_affects_ranking) in good else ["bad"])
    briefs = common.load_briefs("dev")
    people = {b.id: ["good", "bad"] for b in briefs}
    grades = {(b, p): 3 * (p == "good") for b in people for p in people[b]}
    choice = evaluate.dev_choices(briefs, None, common.load_tuning(), people, grades)
    assert (choice["k"], choice["gate_affects_ranking"]) == (10, False)


class FakeSettings:
    llm_model = "fake-model"


@pytest.mark.parametrize("changes", [{}, CHOSEN, {"frozen": True}])
@pytest.mark.parametrize("command", [
    lambda: evaluate.main(["--split", "test"]), lambda: evaluate.main(["--split", "test", "--reader"]),
    lambda: label.main(["grades", "--split", "test"]), lambda: label.main(["claims"]), lambda: label.main(["second"]),
])
def test_the_test_split_is_closed_until_frozen(data, changes, command, monkeypatch):
    monkeypatch.setattr(common, "reader_settings", FakeSettings)
    write(data / "settings.json", SETTINGS | changes)
    with pytest.raises(SystemExit, match="test split is closed"):
        command()
    assert not (data / "test_lock.json").exists() and not (data / "test_runs.md").exists()


def test_test_run_writes_results_and_a_log(frozen, capsys):
    data, first = frozen, len(pools("test")["fake-t1"])
    grade_all(data, "test", lambda n: 0 if n < first else 1 + n % 3)
    evaluate.main(["--split", "test"])
    out = capsys.readouterr().out
    r = json.loads((data / "results.json").read_text())

    assert (r["split"], r["n"], r["wording"], r["precision_target_met"]) == ("test", 20, "in this small test", True)
    assert r["run_number"] == 1 and r["date"]
    assert r["all_zero_briefs"] == ["fake-t1"] and r["no_eligible_briefs"] == []
    assert all(v == 0 for v in r["briefs"][0]["ndcg_at_5"].values())
    best = max(r["methods"][m]["ndcg_at_5"] for m in common.BASELINES)
    assert r["methods"][r["strongest_baseline"]]["ndcg_at_5"] == best
    decoys = [len({"fake00", "fake03"} & set(b["top_five"]["bm25"])) for b in r["briefs"]]
    assert r["methods"]["bm25"]["decoys_in_top_5"] == sum(decoys) / 20
    assert r["claims"]["precision"] is None and r["claims"]["sampled"] > 0
    assert "in this small test" in out and "not measured yet" in out
    text = (out + json.dumps(r) + log(data)).lower()
    assert "significantly" not in text and "proven" not in text

    write(data / "results.json", r | {"reader": "kept"})
    change_settings(data, live_label_downgraded=True)  # the one setting the plan lets change after the test
    evaluate.main(["--split", "test"])
    r = json.loads((data / "results.json").read_text())
    assert (r["run_number"], r["reader"]) == (2, "kept")
    assert log(data).count("started: evaluate.py") == log(data).count("finished: ") == 2


def test_claims_count_only_when_all_are_judged_and_current(frozen):
    briefs, index, tuning = common.load_briefs("test"), fake_index(), common.load_tuning()
    path = frozen / "labels" / "claims.csv"
    rows = [[*c.values(), n % 2] for n, c in enumerate(label.pick_claims(briefs, index, tuning))]
    write_csv(path, common.CLAIMS, rows[1:])
    assert evaluate.judged_claims(briefs, index, tuning)["precision"] is None
    write_csv(path, common.CLAIMS, rows)
    assert evaluate.judged_claims(briefs, index, tuning)["precision"] == sum(r[-1] for r in rows) / len(rows)
    write_csv(path, common.CLAIMS, [["fake-t1", "fake00", "r1", "gone", "FAKE", 1]])
    with pytest.raises(SystemExit, match="no longer match"):
        evaluate.judged_claims(briefs, index, tuning)


def test_a_brief_nobody_fits_has_its_own_list(frozen, monkeypatch):
    briefs = json.loads(json.dumps(BRIEFS))
    briefs[-1]["communication_languages"] = ["Tamil"]
    write(frozen / "briefs.json", briefs)
    grade_all(frozen, "test")
    evaluate.main(["--split", "test"])
    r = json.loads((frozen / "results.json").read_text())
    assert r["no_eligible_briefs"] == ["fake-t20"] and r["all_zero_briefs"] == []


# --- the test lock ---

def test_the_cheat_unfreeze_change_refreeze_rerun_is_refused(frozen):
    grade_all(frozen, "test")
    evaluate.main(["--split", "test"])
    before = (frozen / "results.json").read_text()
    change_settings(frozen, frozen=False)
    with pytest.raises(SystemExit, match="test split has been used"):
        choose_threshold.main()
    with pytest.raises(SystemExit, match="test split has been used"):
        label.main(["pairs"])
    change_settings(frozen, k=10, threshold=0.5, frozen=True)
    with pytest.raises(SystemExit, match="settings changed .*docs/decisions.md"):
        evaluate.main(["--split", "test"])
    assert (frozen / "results.json").read_text() == before


def swap_splits(data, monkeypatch):
    briefs = json.loads(json.dumps(BRIEFS))
    briefs[0]["split"], briefs[-1]["split"] = "test", "dev"
    write(data / "briefs.json", briefs)


def edit_brief(data, monkeypatch):
    write(data / "briefs.json", [*BRIEFS[:-1], BRIEFS[-1] | {"budget_total_inr": 5}])


def edit_prompt(data, monkeypatch):
    monkeypatch.setattr(common, "SYSTEM_PROMPT", "FAKE new prompt")


def edit_profile(data, monkeypatch):
    index = fake_index()
    index.item_texts[0] += " Edited."
    monkeypatch.setattr(common, "load_index", lambda: index)


@pytest.mark.parametrize("change, named", [
    (swap_splits, "briefs"), (edit_brief, "briefs"), (edit_prompt, "reader prompt"), (edit_profile, "profiles")])
def test_the_lock_covers_everything_a_result_depends_on(frozen, monkeypatch, change, named):
    answers(monkeypatch)
    label.main(["grades", "--split", "test"])  # merely looking at the test split locks it
    change(frozen, monkeypatch)
    for command in (["grades", "--split", "test"], ["claims"], ["second"]):
        with pytest.raises(SystemExit, match=f"Refused: {named} changed"):
            label.main(command)
    with pytest.raises(SystemExit, match=f"Refused: {named} changed"):
        evaluate.main(["--split", "test"])


@pytest.mark.parametrize("gone", ["test_lock.json", "test_runs.md"])
def test_deleting_the_lock_or_the_log_does_not_reopen_the_test(frozen, monkeypatch, gone):
    answers(monkeypatch)
    label.main(["second"])
    (frozen / gone).unlink()
    with pytest.raises(SystemExit, match="restore it from Git"):
        label.main(["second"])


@pytest.mark.parametrize("dev, test, opens", [(10, 20, True), (10, 10, True), (10, 19, False), (9, 20, False)])
def test_the_test_split_needs_a_full_set_of_briefs(frozen, monkeypatch, dev, test, opens):
    write(frozen / "briefs.json", BRIEFS[:dev] + BRIEFS[10:10 + test])
    answers(monkeypatch)
    if opens:
        label.main(["grades", "--split", "test"])
    else:
        with pytest.raises(SystemExit, match=f"{dev} dev and {test} test briefs"):
            label.main(["grades", "--split", "test"])
    assert (frozen / "test_lock.json").exists() is opens


@pytest.mark.parametrize("typed_in", [
    {"measured_precision": 0.99}, {"threshold": 0.3}, {"pairs_at_or_above_threshold": 150},
    {"precision_target_met": False}])
def test_hand_typed_threshold_figures_are_refused(frozen, typed_in):
    change_settings(frozen, **typed_in)
    with pytest.raises(SystemExit, match="not what data/labels/pairs.csv gives"):
        evaluate.main(["--split", "test"])
    assert not (frozen / "test_lock.json").exists()


def test_a_reader_test_run_is_logged_even_when_stopped(frozen, monkeypatch):
    monkeypatch.setattr(common, "reader_settings", FakeSettings)
    monkeypatch.setattr(common, "read_live", lambda text, settings: common.load_briefs("test")[0].brief)
    command = ["--split", "test", "--reader"]
    answers(monkeypatch, "1")
    with pytest.raises(SystemExit, match="until every requirement is marked"):
        evaluate.main(command)
    assert "run 1 started: evaluate.py --reader, model fake-model, prompt" in log(frozen)
    assert "finished" not in log(frozen).splitlines()[-1]
    answers(monkeypatch, *["1"] * 100)
    evaluate.main(command)
    assert "run 2 finished: english, 20 briefs" in log(frozen)
    saved = json.loads((frozen / "results.json").read_text())
    assert saved["reader_setup"] == {"model": "fake-model", "prompt_version": common.PROMPT_VERSION, "run_number": 2}
    monkeypatch.setattr(FakeSettings, "llm_model", "another-model")
    with pytest.raises(SystemExit, match="LLM_MODEL changed"):
        evaluate.main(command)


# --- labelling ---

def rows_of(data, name):
    with (data / "labels" / name).open(newline="") as file:
        return list(csv.DictReader(file))


def test_labels_are_saved_at_once_and_resumed(data, monkeypatch):
    total = sum(map(len, pools("dev").values()))
    answers(monkeypatch, "3", "nonsense", "", "1")
    label.main(["grades", "--split", "dev"])
    first = rows_of(data, "grades.csv")
    assert [r["grade"] for r in first] == ["3", "1"]
    answers(monkeypatch, *["2"] * total)
    label.main(["grades", "--split", "dev"])
    done = rows_of(data, "grades.csv")
    assert done[:2] == first and len(done) == total
    assert {(r["brief_id"], r["freelancer_id"]) for r in done} == {(b, p) for b, x in pools("dev").items() for p in x}


def test_a_finished_label_changes_only_after_going_back(data, monkeypatch):
    answers(monkeypatch, "3", "b", "", "2", "b", "0")
    label.main(["grades", "--split", "dev"])
    assert [r["grade"] for r in rows_of(data, "grades.csv")] == ["3", "0"]


def test_labelling_hides_method_score_similarity_and_decoys(data, monkeypatch, capsys):
    answers(monkeypatch, *["1"] * 150)
    label.main(["pairs"])
    choose_threshold.main()
    change_settings(data, frozen=True)
    capsys.readouterr()
    for command in (["grades", "--split", "test"], ["claims"], ["second"]):
        answers(monkeypatch, *["1"] * 400)
        label.main(command)
    (data / "labels" / "pairs.csv").unlink()
    briefs, index = common.load_briefs("dev"), fake_index()
    answers(monkeypatch, *["1"] * 150)
    label.label_quotes(label.current_pairs(briefs, index), "pairs.csv", common.PAIRS, briefs, index)
    out = capsys.readouterr().out.lower()
    assert "3 = portfolio supports nearly every must-have" in out
    for secret in ("bm25", "embedding", "proofmatch", "skill_tags", "score", "similarity", "decoy", "rank",
                   "possible", "evidence", "fake00", "0."):
        assert secret not in out, secret


def test_grading_order_is_shuffled_but_fixed(data):
    briefs, index, tuning = common.load_briefs("dev"), fake_index(), common.load_tuning()
    people = label.pick_people(briefs, index, tuning)
    assert people == label.pick_people(briefs, index, tuning)
    first = [r["freelancer_id"] for r in people if r["brief_id"] == "fake-d1"]
    assert first != pools("dev")["fake-d1"] and sorted(first) == pools("dev")["fake-d1"]


def test_pairs_are_spread_out_and_shuffled(data):
    briefs, index = common.load_briefs("dev"), fake_index()
    pairs = label.pick_pairs(briefs, index)
    assert [sum(p["brief_id"] == b.id for p in pairs) for b in briefs] == [15] * 10
    everything = [p["similarity"] for p in label.pick_pairs(briefs, index, count=9999) if p["brief_id"] == "fake-d1"]
    ours = [p["similarity"] for p in pairs if p["brief_id"] == "fake-d1"]
    assert (min(ours), max(ours)) == (min(everything), max(everything))
    assert ours not in (sorted(ours), sorted(ours, reverse=True))
    texts = dict(zip(index.item_ids, index.item_texts))
    assert all(p["quote"] in texts[p["item_id"]] for p in pairs)


def test_a_small_brief_passes_its_share_of_pairs_on(data):
    briefs = json.loads(json.dumps(BRIEFS))
    briefs[0]["requirements"] = briefs[0]["requirements"][:1]  # 12 quotes, fewer than its share of 15
    write(data / "briefs.json", briefs)
    pairs = label.current_pairs(common.load_briefs("dev"), fake_index())
    counts = [sum(p["brief_id"] == b["id"] for p in pairs) for b in briefs[:10]]
    assert counts[0] == 12 and sum(counts) == 150 and set(counts[1:]) == {15, 16}


def test_too_few_quotes_for_150_pairs_says_what_to_do(data):
    write(data / "briefs.json", BRIEFS[:3])
    with pytest.raises(SystemExit, match="only 72 different quotes .* Ali must widen"):
        label.main(["pairs"])


def test_claims_are_a_random_sample(frozen):
    briefs, index, tuning = common.load_briefs("test"), fake_index(), common.load_tuning()
    everything = label.pick_claims(briefs, index, tuning, count=9999)
    claims = label.pick_claims(briefs, index, tuning, count=20)
    order = {b.id: n for n, b in enumerate(briefs)}
    assert len(claims) == 20 < len(everything)
    assert max(order[c["brief_id"]] for c in claims) > 10  # not simply the first 20
    assert claims == label.pick_claims(briefs, index, tuning, count=20)


def test_claims_wait_for_every_test_grade(frozen, monkeypatch):
    grade_all(frozen, "test", skip=1)
    with pytest.raises(SystemExit, match="Claims come after grading: 1 people"):
        label.main(["claims"])


def test_pairs_cannot_change_once_frozen(frozen):
    with pytest.raises(SystemExit, match="frozen"):
        label.main(["pairs"])


def test_a_profile_or_brief_edit_makes_old_grades_missing(data, monkeypatch):
    briefs, index = common.load_briefs("dev"), fake_index()
    grade_all(data, "dev")
    assert common.current_grades("grades.csv", briefs, pools("dev"), index)[1] == 0
    index.item_texts[0] += " Edited."
    affected = sum("fake00" in pool for pool in pools("dev").values())
    assert common.current_grades("grades.csv", briefs, pools("dev"), index)[1] == affected > 0
    briefs[0].brief.requirements[0].text_en = "Edited"
    assert common.current_grades("grades.csv", briefs[:1], pools("dev"), fake_index()) == (
        {}, len(pools("dev")["fake-d1"]))


@pytest.mark.parametrize("grade", ["12", "4", "x"])
def test_invalid_grades_stop(data, grade):
    write_csv(data / "labels" / "grades.csv", common.GRADES, [("b", "p", "h", grade)])
    with pytest.raises(SystemExit, match="grade must be one of 0, 1, 2, 3"):
        common.read_labels("grades.csv", common.GRADES, "0123", common.GRADES[:-1])


@pytest.mark.parametrize("second", [1, 2])
def test_repeated_rows_stop_even_when_identical(data, second):
    write_csv(data / "labels" / "grades.csv", common.GRADES, [("b", "p", "h", 1), ("b", "p", "h", second)])
    with pytest.raises(SystemExit, match="two rows for b, p, h"):
        common.read_labels("grades.csv", common.GRADES, "0123", common.GRADES[:-1])


def test_stale_quote_labels_stop_the_tool(data):
    write_csv(data / "labels" / "pairs.csv", common.PAIRS, [("fake-d1", "r1", "gone", "FAKE", 0.5, 1)])
    with pytest.raises(SystemExit, match="1 labels .* no longer match"):
        label.main(["pairs"])


# --- missing files ---

@pytest.mark.parametrize("missing, command, says", [
    ("briefs.json", lambda: label.main(["pairs"]), "Ali must write the briefs"),
    ("briefs.json", lambda: evaluate.main(["--split", "dev"]), "Ali must write the briefs"),
    ("settings.json", lambda: evaluate.main(["--split", "dev"]), "restore it from git"),
    ("decoys.json", lambda: evaluate.main(["--split", "dev"]), "Missing data/decoys.json"),
    ("labels/pairs.csv", choose_threshold.main, "Ali must label the dev pairs"),
    ("hinglish_validation.json", check_hinglish.main, "Ali must write at least 20"),
])
def test_a_missing_file_stops_with_one_clear_line(data, missing, command, says):
    (data / missing).unlink(missing_ok=True)
    with pytest.raises(SystemExit) as stopped:
        command()
    assert says in str(stopped.value) and "\n" not in str(stopped.value)


def test_a_missing_index_names_the_command(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_PATH", str(tmp_path / "none.sqlite3"))
    with pytest.raises(SystemExit, match="scripts/build_index.py"):
        common.load_index()


def test_an_index_older_than_the_profiles_is_refused(tmp_path, monkeypatch):
    index = fake_index()
    profiles = [f.model_dump() for f in index.freelancers.values()]
    (tmp_path / "index").touch()
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setenv("INDEX_PATH", str(tmp_path / "index"))
    monkeypatch.setattr(search, "load_index", lambda path: index)
    write(tmp_path / "profiles.json", profiles)
    assert common.load_index() is index
    profiles[0]["city"] = "Elsewhere"
    write(tmp_path / "profiles.json", profiles)
    with pytest.raises(SystemExit, match="scripts/build_index.py"):
        common.load_index()


def test_gate_advice_stays_off_when_the_target_was_missed(data):
    change_settings(data, threshold=0.5, precision_target_met=False)
    grade_all(data, "dev")
    assert evaluate.run("dev")["choices"]["gate_affects_ranking"] is False


@pytest.mark.parametrize("precision, told", [(0.79, True), (0.8, False)])
def test_claims_below_the_goal_ask_for_the_downgrade(data, precision, told):
    change_settings(data, **CHOSEN)
    grade_all(data, "dev")
    result = evaluate.run("dev") | {"claims": {"judged": 100, "sampled": 100, "precision": precision}}
    assert ("live_label_downgraded" in evaluate.report(result)) is told


def test_a_bad_brief_is_named(data):
    write(data / "briefs.json", [fake_brief("fake-d9", "dev", "logo") | {"budget_total_inr": -5}])
    with pytest.raises(SystemExit, match="fake-d9, field budget_total_inr"):
        common.load_briefs("dev")


def test_a_repeated_brief_text_is_refused(data):
    again = {"original_text": "  fake  BRIEF fake-d1 "}
    write(data / "briefs.json", [*BRIEFS[:-1], BRIEFS[-1] | again])
    with pytest.raises(SystemExit, match="fake-d1 in data/briefs.json and fake-t20 in data/briefs.json"):
        common.load_briefs("dev")
    write(data / "briefs.json", BRIEFS)
    write(data / "hinglish_validation.json", [example(0, "negation") | {"text": again["original_text"]}])
    with pytest.raises(SystemExit, match="and fake0 in data/hinglish_validation.json"):
        common.load_briefs("dev")


# --- Hinglish check ---

def example(n, type, **expected):
    return {"id": f"fake{n}", "type": type, "text": f"FAKE {n}", "expected": {
        "meaning": "FAKE", "kind": None, "amount": None, "count": None, "languages": [], "missing": []} | expected}


def twenty():
    return [example(n, check_hinglish.TYPES[n % 5]) for n in range(20)]


def test_hinglish_check_needs_a_key(data, monkeypatch):
    write(data / "hinglish_validation.json", twenty())
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(common, "Settings", lambda: common.search.Settings(_env_file=None))
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        check_hinglish.main()


def test_hinglish_fixture_must_be_complete(data):
    write(data / "hinglish_validation.json", twenty()[:19])
    with pytest.raises(SystemExit, match="at least 20 examples and 4 of each type"):
        check_hinglish.load_examples()


def test_hinglish_automatic_checks():
    def brief(**changes):
        fields = {k: v for k, v in fake_brief("x", "dev", "Three logos").items() if k not in ("id", "split", "language")}
        return common.build_brief(common.ParsedBrief(**{k: v for k, v in (fields | changes).items()
                                                        if k != "original_text"}), "FAKE")

    def problems(brief, **expected):
        return check_hinglish.automatic_problems(check_hinglish.Expected(
            **{"meaning": "", "kind": None, "amount": None, "count": None, "languages": [], "missing": []} | expected),
            brief)

    assert problems(brief(budget_total_inr=6000), amount=6000, count=3, kind="must") == []
    assert problems(brief(budget_total_inr=6000)) == ["amount: expected None, got 6000"]
    assert problems(brief(), amount=6000) == ["amount: expected 6000, got None"]
    assert problems(brief(), count=8) == ["count: expected 8, not found"]
    assert problems(brief(output_languages=["Hindi"]), languages=["hindi"]) == []
    assert len(problems(brief(), languages=["Hindi"], kind="nice")) == 2
    assert problems(brief(requirements=[]), kind="must") == ["kind: expected must, not found"]


@pytest.mark.parametrize("wrong, mark, met", [(2, "0", True), (3, "0", False), (1, "r", False)])
def test_hinglish_condition(wrong, mark, met):
    examples = [check_hinglish.Example(**e) for e in twenty()]
    marks = {e.id: mark if n < wrong else "1" for n, e in enumerate(examples)}
    text = check_hinglish.summary(examples, marks, {e.id: [] for e in examples})
    assert ("Condition met" in text) is met
    failed = check_hinglish.summary(examples, marks, {e.id: ["FAKE problem"] for e in examples})
    assert ("But 20 examples failed the automatic checks" in failed) is met


def test_hinglish_check_runs_through(data, monkeypatch, capsys):
    write(data / "hinglish_validation.json", twenty())
    brief = common.load_briefs("dev")[0].brief
    monkeypatch.setattr(common, "reader_settings", lambda: None)
    monkeypatch.setattr(common, "read_live", lambda text, settings: brief)
    answers(monkeypatch, "1")
    with pytest.raises(SystemExit, match="No result until every example is marked"):
        check_hinglish.main()
    assert "Right meaning" not in capsys.readouterr().out
    answers(monkeypatch, *["1"] * 19)
    check_hinglish.main()
    assert "Right meaning: 20 of 20" in capsys.readouterr().out


def test_reader_accuracy_is_split_by_language(data, monkeypatch):
    write(data / "briefs.json", [fake_brief("fake-d1", "dev", "logo") | {"budget_total_inr": 100},
                                 fake_brief("fake-d2", "dev", "menu", "card", language="hinglish")])
    monkeypatch.setattr(common, "reader_settings", lambda: None)
    read = common.load_briefs("dev")[1].brief  # the fake reader never sees a budget
    monkeypatch.setattr(common, "read_live", lambda text, settings: read)
    answers(monkeypatch, "1", "1", "0")
    result = evaluate.reader_accuracy(common.load_briefs("dev"), None)
    assert (result["english"]["budget"], result["hinglish"]["budget"]) == (0, 1)
    assert result["english"]["requirements_found"] == 1
    assert result["hinglish"]["requirements_found"] == 0.5


def test_benchmark_has_48_reranks_and_never_calls_a_local_run_render(monkeypatch, capsys):
    assert benchmark.REQUIREMENTS * benchmark.ITEMS == 48
    assert all(len(b.requirements) == benchmark.REQUIREMENTS for b in benchmark.timing_briefs())
    monkeypatch.setattr(sys, "argv", ["benchmark.py"])
    monkeypatch.setattr(common, "load_index", lambda: None)
    done = type("Done", (), {"returncode": 1, "stderr": "FAKE failure", "stdout": ""})
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: done)
    monkeypatch.delenv("RENDER", raising=False)
    benchmark.main()
    assert "LOCALLY, so these are not Render figures" in capsys.readouterr().out
    monkeypatch.setenv("RENDER", "true")
    benchmark.main()
    assert "Ran on Render" in capsys.readouterr().out


# --- judge.py ---

def judged(data, *command, answer=lambda n: str(n % 4)):
    asked, answers = data / "questions.json", data / "answers.json"
    judge.main(["export", str(asked), *command])
    questions = json.loads(asked.read_text())
    write(answers, {str(q["number"]): answer(q["number"]) for q in questions})
    return questions, lambda: judge.main(["import", str(asked), str(answers), *command])


def test_judged_answers_are_saved_as_if_typed(data):
    questions, save = judged(data, "grades", "--split", "dev")
    assert not (data / "labels" / "grades.csv").exists()  # exporting answers nothing
    save()
    people = label.pick_people(common.load_briefs("dev"), common.load_index(), common.load_tuning())
    saved = {(r["brief_id"], r["freelancer_id"]): r["grade"]
             for r in csv.DictReader((data / "labels" / "grades.csv").open())}
    assert saved == {(p["brief_id"], p["freelancer_id"]): str(n % 4) for n, p in enumerate(people, 1)}
    assert "fake0" not in json.dumps(questions) and "decoy" not in json.dumps(questions).lower()
    evaluate.run("dev")


def test_judge_refuses_changed_questions_and_bad_answers(data, monkeypatch):
    _, save = judged(data, "pairs", answer=lambda n: "2")
    with pytest.raises(SystemExit, match="exactly one of 0, 1"):
        save()
    questions, save = judged(data, "pairs", answer=lambda n: "1")
    write(data / "answers.json", {"1": "1"})
    with pytest.raises(SystemExit, match="exactly one of 0, 1"):
        save()
    write(data / "answers.json", {str(q["number"]): "1" for q in questions})
    questions[0]["question"] += "!"
    write(data / "questions.json", questions)
    with pytest.raises(SystemExit, match="changed since the export"):
        save()
    assert not (data / "labels" / "pairs.csv").exists()

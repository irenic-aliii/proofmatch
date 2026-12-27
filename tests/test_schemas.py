import pytest

from app.schemas import ParsedBrief, ParsedRequirement, build_brief, english_problem


@pytest.mark.parametrize("languages", [["Hindi", "English"], ["Hindi (Roman)"]])
def test_output_requirement_is_added_once(languages):
    parsed = ParsedBrief(
        is_brief=True, category="video_editing", budget_total_inr=None, communication_languages=[],
        output_languages=languages, deadline_days=None, deliverables=[], missing=[],
        requirements=[ParsedRequirement(text_en="Edit reels", source_text=None, kind="must", skill_tags=[])],
    )
    once = build_brief(parsed, "Edit my reels")
    assert [r.text_en for r in once.requirements] == ["Edit reels", "Deliver in " + " and ".join(languages)]
    again = ParsedBrief(
        **once.model_dump(exclude={"original_text", "requirements"}),
        requirements=[r.model_dump(exclude={"id"}) for r in once.requirements],
    )
    assert build_brief(again, "Edit my reels") == once


@pytest.mark.parametrize("text, problem", [
    ("8 reels chahiye", "hinglish"), ("साफ style", "devanagari"), ("Menu design with chow mein photos", None), ("Clean style, not too flashy", None),
])
def test_english_problem(text, problem):
    assert english_problem(text) == problem

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Category = Literal["video_editing", "graphic_design", "web_development", "content_writing", "other"]

# One fixed list shared by requirement skill_tags and, from phase 2, freelancer skills.
SkillTag = Literal[
    # video editing
    "short-form-video", "long-form-video", "video-editing", "motion-graphics", "color-grading",
    "sound-design", "subtitles", "event-video", "product-video", "youtube",
    # graphic design
    "logo-design", "branding", "social-media-design", "poster-design", "packaging-design",
    "illustration", "ui-design", "print-design", "menu-design", "presentation-design",
    # web development
    "html-css", "javascript", "react", "wordpress", "shopify", "ecommerce", "landing-page",
    "backend-api", "responsive-design", "payment-integration",
    # content writing
    "blog-writing", "copywriting", "seo", "social-media-captions", "product-descriptions",
    "scriptwriting", "email-marketing", "technical-writing", "translation", "proofreading",
]


class ParsedRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text_en: str
    source_text: str | None
    kind: Literal["must", "nice"]
    skill_tags: list[SkillTag]

    @field_validator("text_en")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not re.search(r"\w", value):
            raise ValueError("requirement has no words")
        return value.strip()


class BriefFields(BaseModel):
    """Everything except the requirements. No defaults: strict mode needs every field required.

    Range rules are validators, not Field() limits, so they stay out of the JSON schema sent to Groq.
    """

    model_config = ConfigDict(extra="forbid")

    is_brief: bool
    category: Category
    budget_total_inr: int | None
    communication_languages: list[str]
    output_languages: list[str]
    deadline_days: int | None
    deliverables: list[str]
    missing: list[str]

    @field_validator("budget_total_inr", "deadline_days")
    @classmethod
    def positive(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("must be more than zero")
        return value

    @field_validator("communication_languages", "output_languages")
    @classmethod
    def tidy_languages(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(v.strip().title() for v in value if v.strip()))

    @field_validator("missing")
    @classmethod
    def at_most_three(cls, value: list[str]) -> list[str]:
        return value[:3]


class ParsedBrief(BriefFields):
    """What the LLM returns, and what the cache holds."""

    requirements: list[ParsedRequirement]


class Requirement(ParsedRequirement):
    id: str


class Brief(BriefFields):
    """What the app uses. original_text and requirement ids are attached by our code."""

    original_text: str
    requirements: list[Requirement]


BriefText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=2000)]


class ParseRequest(BaseModel):
    text: BriefText


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    reader_configured: bool
    peak_memory_mb: float = Field(ge=0)


def build_brief(parsed: ParsedBrief, original_text: str) -> Brief:
    """Attach the original text and ids, and turn unmentioned output languages into a requirement."""
    requirements = []
    for number, req in enumerate(parsed.requirements, 1):
        source = req.source_text if req.source_text and req.source_text in original_text else None
        requirements.append(
            Requirement(**req.model_dump(exclude={"source_text"}), source_text=source, id=f"r{number}")
        )

    all_text = " ".join(r.text_en for r in requirements).lower()
    unmentioned = [
        lang for lang in parsed.output_languages
        if not re.search(rf"(?<!\w){re.escape(lang.lower())}(?!\w)", all_text)
    ]
    if unmentioned:
        requirements.append(Requirement(
            id=f"r{len(requirements) + 1}", text_en="Deliver in " + " and ".join(unmentioned),
            source_text=None, kind="must", skill_tags=[],
        ))
    return Brief(
        **parsed.model_dump(exclude={"requirements"}), original_text=original_text, requirements=requirements
    )


# Words that are common in Hinglish and are not English words.
# shortcut: a fixed word list misses rarer Hinglish, extend it when the phase 2 validation check finds gaps.
_HINGLISH = re.compile(
    r"\b(chahiye|chahie|chaiye|nahi|nahin|hai|hain|mujhe|mera|meri|mere|apna|apne|apni|aur|zyada|jyada|"
    r"karna|karke|karo|kiya|kaam|wala|wali|wale|thoda|accha|acha|achha|sirf|bhi|jaldi|kya|hona|"
    r"hoga|honi|kuch|jaise|liye|dono|matlab|bilkul|hamara|hamare|humein|banao|banwana|bana|tak)\b",
    re.IGNORECASE,
)


def english_problem(text: str) -> Literal["devanagari", "hinglish"] | None:
    if re.search(r"[\u0900-\u097F]", text):
        return "devanagari"
    if _HINGLISH.search(text):
        return "hinglish"
    return None


# --- Phase 2: freelancers and matches ---

Method = Literal["skill_tags", "bm25", "embeddings", "proofmatch"]
FreelancerCategory = Literal["video_editing", "graphic_design", "web_development", "content_writing"]
EvidenceStatus = Literal["portfolio_evidence_found", "possible_evidence", "no_evidence_found"]


class WorkItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    description: str


class Freelancer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    primary_category: FreelancerCategory
    secondary_category: FreelancerCategory | None
    city: str
    communication_languages: list[str]
    skills: list[SkillTag]
    min_project_inr: int = Field(gt=0)
    origin: Literal["synthetic", "real"]
    items: list[WorkItem]


class Evidence(BaseModel):
    requirement_id: str
    status: EvidenceStatus
    item_id: str | None = None
    quote: str | None = None


class Match(BaseModel):
    freelancer: Freelancer
    score: float
    evidence_count: int
    possible_count: int
    total: int
    evidence: list[Evidence]


class MatchRequest(BaseModel):
    brief: Brief
    method: Method


class MatchResponse(BaseModel):
    method: Method
    matches: list[Match]
    excluded_counts: dict[Literal["category", "budget", "language"], int]
    notice: str | None = None

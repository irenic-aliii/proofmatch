import re
import resource
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, get_args

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError
from starlette.datastructures import FormData

from app import pages, rank, search
from app.brief_reader import ReaderUnavailable, read_brief
from app.config import Settings
from app.schemas import (
    Brief, Freelancer, Health, MatchRequest, MatchResponse, Method, ParsedBrief, ParseRequest, SkillTag,
    build_brief, english_problem,
)

HERE = Path(__file__).parent
SAMPLE = (
    "Mujhe apne cafe ke Instagram ke liye 8 reels chahiye, 30 sec each. Clean style, zyada flashy nahi. "
    "Captions Hindi aur English dono. Budget 6000 total, 2 weeks mein chahiye. "
    "Food ka kaam kiya ho toh best."
)
CATEGORIES = {
    "video_editing": "Video editing",
    "graphic_design": "Graphic design",
    "web_development": "Web development",
    "content_writing": "Content writing",
    "other": "Something else",
}
UNAVAILABLE = {
    "not_configured": "Automatic reading is not set up right now.",
    "provider_limit": "The AI provider has reached its limit for now.",
    "visitor_limit": "You have reached the hourly limit for automatic reading.",
    "provider_error": "The AI provider did not respond.",
    "bad_output": "We could not read your brief automatically.",
}
ERRORS = {
    "category": "Choose a category.",
    "budget_total_inr": "Enter a whole number of rupees, such as 6000, or leave this empty.",
    "deadline_days": "Enter a whole number of days, such as 14, or leave this empty.",
}
LANGUAGE_FIELDS = ("communication_languages", "output_languages")
EMPTY_ROW = {"text_en": "", "source_text": "", "kind": "must", "skill_tags": []}

MAX_REQUIREMENTS = 20
MAX_REQUIREMENT_LENGTH = 500

settings = Settings()


@lru_cache
def engine() -> tuple[search.Index, rank.Tuning]:
    return search.load_index(settings.index_path), rank.load_tuning()


@asynccontextmanager
async def warm_up(app: FastAPI):
    # Load the index and model before the first visitor, not during their request.
    engine()
    search.embed(["warm up"])
    # A broken file should stop the deploy, not break a page.
    pages.load_samples()
    pages.load_failures()
    pages.read_data("results.json")
    yield


app = FastAPI(title="ProofMatch", lifespan=warm_up, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(HERE / "templates")
templates.env.globals.update(categories=CATEGORIES, skill_tags=get_args(SkillTag), methods=pages.METHODS)
templates.env.filters.update(rupees=pages.rupees, signed=pages.signed)


@app.exception_handler(RequestValidationError)
def bad_input(request: Request, error: RequestValidationError) -> JSONResponse:
    # FastAPI's own reply repeats the input, which crashes on text that JSON cannot encode.
    return JSONResponse({"detail": [{k: e[k] for k in ("type", "loc", "msg")} for e in error.errors()]}, 422)


def visitor_address(request: Request) -> str:
    # Cloudflare, in front of Render, sets this header and refuses requests that try to fake it.
    # X-Forwarded-For can be faked there. Without Cloudflare, use the connection's own address.
    return request.headers.get("cf-connecting-ip") or request.client.host


@app.post("/api/briefs/parse")
def parse(body: ParseRequest, request: Request) -> Brief:
    try:
        return read_brief(body.text, visitor_address(request), settings)
    except ReaderUnavailable as error:
        status = 429 if error.reason in ("provider_limit", "visitor_limit") else 503
        raise HTTPException(status, UNAVAILABLE[error.reason])


def find_matches(brief: Brief, method: Method) -> MatchResponse:
    return rank.rank(brief, method, *engine())


@app.post("/api/match")
def match(body: MatchRequest) -> MatchResponse:
    try:
        body.brief.model_dump_json()  # fails on text that is not valid Unicode, which JSON input can contain
    except PydanticSerializationError:
        raise HTTPException(422, "The brief contains invalid text.")
    problem = matching_problem(body.brief)
    if problem:
        raise HTTPException(422, problem)
    return find_matches(body.brief, body.method)


@app.get("/api/freelancers/{freelancer_id}")
def freelancer(freelancer_id: str) -> Freelancer:
    person = engine()[0].freelancers.get(freelancer_id)
    if person is None:
        raise HTTPException(404, "No such freelancer.")
    return person


def matching_problem(brief: Brief) -> str | None:
    """Why this brief can't be matched. The page finds most of these earlier, field by field."""
    if not brief.is_brief:
        return "This does not look like a project brief."
    if brief.category == "other":
        return "We only cover four categories. Choose one of them to continue."
    if not brief.requirements:
        return "Add at least one requirement."
    if len(brief.requirements) > MAX_REQUIREMENTS + 1:  # our code may have added the output-language one
        return f"Use at most {MAX_REQUIREMENTS} requirements."
    if any(len(r.text_en) > MAX_REQUIREMENT_LENGTH for r in brief.requirements):
        return f"Keep each requirement under {MAX_REQUIREMENT_LENGTH} characters."
    if any(english_problem(r.text_en) == "devanagari" for r in brief.requirements):
        return "Write every requirement in English."
    return None


@app.get("/api/health")
def health() -> Health:
    # ru_maxrss is bytes on macOS and kilobytes on Linux
    unit = 1024**2 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit
    return Health(reader_configured=settings.reader_configured, peak_memory_mb=round(peak, 1))


async def read_form(request: Request) -> FormData:
    # Browsers send line breaks as \r\n; undo that so the client's text and phrases stay as typed.
    form = await request.form()
    return FormData([(k, v.replace("\r\n", "\n")) for k, v in form.multi_items() if isinstance(v, str)])


Form = Annotated[FormData, Depends(read_form)]


def home_page(request: Request, text: str = "", message: str = "") -> HTMLResponse:
    context = {"text": text, "message": message, "samples": pages.load_samples()}
    return templates.TemplateResponse(request, "home.html", context)


def form_page(request: Request, fields: dict, focus: str = "title", **context) -> HTMLResponse:
    """`focus` names the element that gets keyboard focus on the new page."""
    context = {"errors": standing_errors(fields), "brief": None, "notice": "", "sample": "", **context}
    warnings = [english_problem(r["text_en"]) == "hinglish" for r in fields["requirements"]]
    return templates.TemplateResponse(
        request, "review.html", {"fields": fields, "warnings": warnings, "focus": focus, **context}
    )


def read_page(request: Request, brief: Brief, **context) -> HTMLResponse:
    """The form filled in by the reader."""
    fields = fields_from_brief(brief)
    fields["requirements"] = fields["requirements"] or [EMPTY_ROW]
    return form_page(request, fields, **context)


def shortlist_page(request: Request, brief: Brief, method: Method, focus: str) -> HTMLResponse:
    index, tuning = engine()
    result = find_matches(brief, method)
    return form_page(
        request, fields_from_brief(brief) | {"method": method}, focus=focus, brief=brief,
        cards=pages.cards(result, brief, index),
        left_out=pages.left_out(result.excluded_counts, brief),
        # The page explains the filters itself, so drop the notice's own short count.
        match_notice=re.sub(r"Removed by filter: [^.]*\.\s*", "", result.notice or "").strip(),
        labels_evaluated=tuning.threshold is not None,
    )


def valid_text(text: str) -> tuple[str, str]:
    """The trimmed text and, if it can't be used, a message."""
    try:
        return ParseRequest(text=text).text, ""
    except ValidationError as error:
        if error.errors()[0]["type"] == "string_too_long":
            return text, "That is too long. Please shorten it to 2,000 characters."
        return text, "Please write a little more: what you need, your budget and your deadline."


def fields_from_brief(brief: Brief) -> dict:
    fields = brief.model_dump()
    for name in LANGUAGE_FIELDS:
        fields[name] = ", ".join(fields[name])
    fields["deliverables"] = "\n".join(fields["deliverables"])
    fields["previous_output_languages"] = fields["output_languages"]
    return fields


def fields_from_form(form: FormData) -> dict:
    # A method button sends "method"; every other button keeps the current one.
    method = form.get("method") or form.get("current_method")
    names = ("original_text", *ERRORS, *LANGUAGE_FIELDS, "previous_output_languages", "deliverables")
    return {
        **{name: form.get(name, "") for name in names},
        "method": method if method in pages.METHODS else "proofmatch",
        "missing": form.getlist("missing"),
        "requirements": [
            {
                "text_en": form.get(f"text_en-{row}", ""),
                "source_text": form.get(f"source_text-{row}", ""),
                "kind": form.get(f"kind-{row}", ""),
                "skill_tags": form.getlist(f"skill_tags-{row}"),
            }
            for row in form.getlist("row")
            if form.get("action") != f"remove-{row}"
        ],
    }


def split_languages(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[,;/&+\n]|\b(?:and|aur)\b", text, flags=re.IGNORECASE) if part.strip()]


def drop_stale_output_requirement(fields: dict) -> None:
    """If the output languages changed, remove the requirement our code added for the old ones."""
    old = {lang.title() for lang in split_languages(fields["previous_output_languages"])}
    if old == {lang.title() for lang in split_languages(fields["output_languages"])}:
        return
    fields["requirements"] = [
        r for r in fields["requirements"]
        if r["source_text"]
        or not r["text_en"].startswith("Deliver in ")
        or not set(r["text_en"].removeprefix("Deliver in ").split(" and ")) <= old
    ]


def standing_errors(fields: dict) -> dict[str, str]:
    """Problems worth showing before the client presses the button."""
    errors = {}
    if fields["category"] == "other":
        errors["category"] = "We only cover four categories. Choose one of them to continue."
    for i, requirement in enumerate(fields["requirements"]):
        if english_problem(requirement["text_en"]) == "devanagari":
            errors[f"requirement-{i}"] = "Please write this requirement in English."
    # Output languages become requirement text, and communication languages are compared by English name.
    for name in LANGUAGE_FIELDS:
        if english_problem(fields[name]) == "devanagari":
            errors[name] = "Please write language names in English, such as Hindi."
    return errors


def whole_number(text: str) -> str | None:
    """Digits only, once ₹, commas and spaces are gone. "6.000" must be an error, not 6."""
    text = re.sub(r"[₹,\s]", "", text)
    return text if re.fullmatch(r"[0-9]*", text) else "not a number"


def check(fields: dict) -> tuple[ParsedBrief | None, dict[str, str]]:
    errors = standing_errors(fields)
    if not fields["requirements"]:
        errors["requirements"] = "Add at least one requirement."
    parsed = None
    try:
        parsed = ParsedBrief(
            is_brief=True,
            category=fields["category"],
            requirements=fields["requirements"],
            **{n: whole_number(fields[n]) or None for n in ("budget_total_inr", "deadline_days")},
            **{n: split_languages(fields[n]) for n in LANGUAGE_FIELDS},
            deliverables=[line.strip() for line in fields["deliverables"].splitlines() if line.strip()],
            missing=fields["missing"],
        )
    except ValidationError as error:
        for loc in (e["loc"] for e in error.errors()):
            if loc[0] != "requirements":
                errors.setdefault(loc[0], ERRORS[loc[0]])
            elif loc[2] == "text_en":
                errors[f"requirement-{loc[1]}"] = "Write this requirement, or remove it."
            else:
                errors.setdefault(
                    f"requirement-{loc[1]}", "Choose must-have or nice-to-have, and only tags from the list."
                )
    return parsed, errors


@app.get("/")
@app.get("/brief")
@app.get("/brief/check")
def home(request: Request, sample: str = "") -> HTMLResponse:
    samples = {str(n): s for n, s in enumerate(pages.load_samples(), 1)}
    if saved := samples.get(sample):
        return read_page(request, build_brief(saved.parsed, saved.text), sample=saved.label)
    return home_page(request, SAMPLE if sample == "1" else "")


@app.post("/brief")
def submit_brief(request: Request, form: Form) -> HTMLResponse:
    text, message = valid_text(form.get("text", ""))
    if message:
        return home_page(request, text, message)
    try:
        brief = read_brief(text, visitor_address(request), settings)
    except ReaderUnavailable as error:
        # An empty form still goes through fields_from_form, so both have the same shape.
        fields = fields_from_form(FormData(original_text=text)) | {"requirements": [EMPTY_ROW]}
        return form_page(request, fields, notice=UNAVAILABLE[error.reason])
    if not brief.is_brief:
        return home_page(request, text, "This does not look like a project brief. Edit it, or try the sample.")
    return read_page(request, brief)


@app.post("/brief/check")
def submit_form(request: Request, form: Form) -> HTMLResponse:
    fields = fields_from_form(form)
    text, message = valid_text(fields["original_text"])
    if message:
        return home_page(request, text, message)

    action = form.get("action", "")
    if action == "add":
        fields["requirements"].append(EMPTY_ROW)
        return form_page(request, fields, focus=f"requirement-{len(fields['requirements']) - 1}")
    if action.startswith("remove-"):
        return form_page(request, fields, focus="requirements")

    drop_stale_output_requirement(fields)
    parsed, errors = check(fields)
    if errors:
        return form_page(request, fields, focus="problems", errors=errors)
    brief = build_brief(parsed, text)
    problem = matching_problem(brief)
    if problem:
        return form_page(request, fields, focus="problems", errors={"requirements": problem})
    return shortlist_page(request, brief, fields["method"], focus="shortlist" if form.get("method") else "title")


@app.get("/freelancers/{freelancer_id}")
def freelancer_page(
    request: Request, freelancer_id: str, s: Annotated[list[str], Query()] = [],
) -> HTMLResponse:
    """`s` holds references to matched sentences, written "<item id>.<sentence number>"."""
    index, _ = engine()
    person = index.freelancers.get(freelancer_id)
    if person is None:
        return templates.TemplateResponse(request, "not_found.html", status_code=404)
    context = {"person": person, "items": pages.highlighted(person, s, index)}
    return templates.TemplateResponse(request, "freelancer.html", context)


@app.get("/results")
def results_page(request: Request) -> HTMLResponse:
    context = {"r": pages.read_data("results.json") or {}, "failures": pages.load_failures()}
    return templates.TemplateResponse(request, "results.html", context)

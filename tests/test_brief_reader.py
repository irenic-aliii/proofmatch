"""The LLM is faked here. These tests check how we handle replies, not how well a model reads briefs."""

import json
import sqlite3
from types import SimpleNamespace
from typing import get_args

import httpx
import pytest

from app import brief_reader
from app.brief_reader import ReaderUnavailable, read_brief
from app.config import Settings
from app.schemas import SkillTag

TEXT = "Need a logo for my bakery, budget 15k, in 3 weeks"
KEY = "test-key-not-real"


def req(text_en, source_text=None, kind="must", skill_tags=()):
    return {"text_en": text_en, "source_text": source_text, "kind": kind, "skill_tags": list(skill_tags)}


def parsed(**changes):
    return {
        "is_brief": True, "category": "graphic_design", "budget_total_inr": 15000, "communication_languages": [],
        "output_languages": [], "deadline_days": 21, "deliverables": ["Logo"], "missing": [],
        "requirements": [req("Logo for a bakery", "logo for my bakery", skill_tags=["logo-design"])],
    } | changes


def reply(content=None, status=200, headers=None, tokens=100):
    if status != 200:
        return httpx.Response(status, headers=headers, json={"error": {"message": "fake"}})
    content = content if isinstance(content, str) else json.dumps(content or parsed())
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content}}], "usage": {"total_tokens": tokens},
    })


HINGLISH = parsed(requirements=[req("Logo chahiye")])


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0, slept=[])
    monkeypatch.setattr(brief_reader, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=clock.slept.append))
    brief_reader.reset_limits()
    yield clock
    brief_reader.reset_limits()


@pytest.fixture
def groq(monkeypatch, clock):
    """Replies are used in order; an exception in the list is raised. An unexpected call fails the test."""
    fake = SimpleNamespace(replies=[], payloads=[])

    def post(payload, settings):
        fake.payloads.append(payload)
        assert fake.replies, "unexpected provider call"
        answer = fake.replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(brief_reader, "_post", post)
    return fake


@pytest.fixture
def make_settings(tmp_path):
    def make(**changes):
        # Every limit is given, so variables in the developer's shell cannot change a test.
        values = {
            "groq_api_key": KEY, "llm_model": "openai/gpt-oss-20b", "llm_rpm": None, "llm_rpd": None,
            "llm_tpm": None, "llm_max_output_tokens": 3000, "visitor_per_hour": 20,
            "cache_path": str(tmp_path / "cache.sqlite3"),
        }
        return Settings(_env_file=None, **values | changes)
    return make


@pytest.fixture
def settings(make_settings):
    return make_settings()


def reason_of(text, settings, visitor="v"):
    with pytest.raises(ReaderUnavailable) as caught:
        read_brief(text, visitor, settings)
    return caught.value.reason


def test_valid_reply(groq, settings):
    groq.replies = [reply()]
    brief = read_brief(TEXT, "v", settings)
    assert (brief.budget_total_inr, brief.deadline_days, brief.category) == (15000, 21, "graphic_design")
    assert brief.original_text == TEXT
    assert brief.requirements[0].id == "r1"
    assert brief.requirements[0].source_text == "logo for my bakery"


@pytest.mark.parametrize("bad", [
    reply("not json"), reply(parsed(category="cooking")), reply(parsed(extra=1)), reply(status=400),
    httpx.Response(200, json=[]), httpx.Response(200, json={"choices": []}), httpx.Response(200, text="<html>"),
])
def test_invalid_then_valid(groq, settings, bad):
    groq.replies = [bad, reply()]
    assert read_brief(TEXT, "v", settings).is_brief
    assert len(groq.payloads) == 2


def test_retry_after_bad_output_varies_and_the_prompt_lists_every_tag(groq, settings):
    sent = []
    groq.replies = [reply(status=400), reply()]
    real = brief_reader._post
    brief_reader._post = lambda payload, s: sent.append(payload["temperature"]) or real(payload, s)
    try:
        read_brief(TEXT, "v", settings)
    finally:
        brief_reader._post = real
    assert sent == [0, 0.5]
    prompt = groq.payloads[0]["messages"][0]["content"]
    assert all(tag in prompt for tag in get_args(SkillTag))


def test_invalid_twice(groq, settings):
    groq.replies = [reply("not json"), reply("{}")]
    assert reason_of(TEXT, settings) == "bad_output"


def test_not_a_brief_is_returned(groq, settings):
    groq.replies = [reply(parsed(is_brief=False, category="other", requirements=[]))]
    assert read_brief("asdf qwer zxcv", "v", settings).is_brief is False


def test_cached_reply_costs_nothing(groq, make_settings):
    settings = make_settings(visitor_per_hour=1, llm_rpd=1)
    groq.replies = [reply()]
    first = read_brief(TEXT, "v", settings)
    assert read_brief(TEXT, "v", settings) == first
    assert len(groq.payloads) == 1


def test_cache_is_per_model(groq, make_settings):
    groq.replies = [reply(), reply()]
    read_brief(TEXT, "v", make_settings())
    read_brief(TEXT, "v", make_settings(llm_model="other-model"))
    assert len(groq.payloads) == 2


@pytest.mark.parametrize("value", ["not json", '{"is_brief": true}'])
def test_corrupt_cache_entry_is_a_miss(groq, settings, value):
    groq.replies = [reply(), reply()]
    read_brief(TEXT, "v", settings)
    with sqlite3.connect(settings.cache_path) as db:
        db.execute("UPDATE parsed SET value = ?", (value,))
    db.close()
    assert read_brief(TEXT, "v", settings).budget_total_inr == 15000
    assert len(groq.payloads) == 2
    read_brief(TEXT, "v", settings)  # the entry was repaired, so no third call


def test_broken_cache_does_not_break_reading(groq, make_settings, tmp_path):
    not_a_database = tmp_path / "broken.sqlite3"
    not_a_database.write_text("this is not a database" * 100)
    groq.replies = [reply(), reply()]
    assert read_brief(TEXT, "v", make_settings(cache_path=str(not_a_database))).is_brief
    assert read_brief(TEXT, "v", make_settings(cache_path=str(tmp_path / "missing" / "c.sqlite3"))).is_brief


def test_brief_and_key_are_not_stored_or_logged(groq, settings, caplog):
    one_line = "8 reels chahiye"
    groq.replies = [
        reply("not json"), reply(), reply(parsed(requirements=[req("8 reels", one_line)])),
        httpx.ConnectError(f"failed {TEXT} {KEY}"), reply(status=500),
    ]
    with caplog.at_level("DEBUG"):
        read_brief(TEXT, "v", settings)
        read_brief(one_line, "v", settings)
        reason_of(TEXT + "!", settings)
    with open(settings.cache_path, "rb") as file:
        stored = file.read()
    assert b"Logo for a bakery" in stored
    for secret in (TEXT, KEY, one_line):
        assert secret.encode() not in stored
        assert secret not in caplog.text


def test_strict_payload(groq, settings):
    groq.replies = [reply()]
    read_brief(TEXT, "v", settings)
    payload = groq.payloads[0]
    shape = payload["response_format"]
    assert shape["type"] == "json_schema"
    assert shape["json_schema"]["strict"] is True
    assert shape["json_schema"]["schema"] == brief_reader.ParsedBrief.model_json_schema()
    assert payload["max_completion_tokens"] == 3000
    assert (payload["reasoning_effort"], payload["include_reasoning"], payload["temperature"]) == ("medium", False, 0)
    assert payload["messages"][1] == {"role": "user", "content": TEXT}
    assert TEXT not in payload["messages"][0]["content"]


def test_plain_json_payload(groq, make_settings):
    groq.replies = [reply()]
    read_brief(TEXT, "v", make_settings(llm_model="some/other-model"))
    payload = groq.payloads[0]
    assert payload["response_format"] == {"type": "json_object"}
    system = payload["messages"][0]["content"]
    assert "JSON" in system and '"budget_total_inr"' in system
    assert "reasoning_effort" not in payload and "include_reasoning" not in payload


def test_post_sends_key_url_and_timeout(monkeypatch, make_settings):
    sent = {}
    monkeypatch.setattr(brief_reader.httpx, "post", lambda url, **rest: sent.update(url=url, **rest))
    brief_reader._post({"model": "m"}, make_settings(llm_timeout_s=7))
    assert sent == {
        "url": "https://api.groq.com/openai/v1/chat/completions", "json": {"model": "m"},
        "headers": {"Authorization": f"Bearer {KEY}"}, "timeout": 7,
    }


def test_short_429_waits_and_retries(groq, settings, clock):
    groq.replies = [reply(status=429, headers={"retry-after": "3"}), reply()]
    assert read_brief(TEXT, "v", settings).is_brief
    assert clock.slept == [3]


def test_429_just_over_the_wait_limit_is_not_waited_for(groq, settings, clock):
    groq.replies = [reply(status=429, headers={"retry-after": "4"})]
    assert reason_of(TEXT, settings) == "provider_limit"
    assert clock.slept == []


def test_short_429_after_the_retry_is_used(groq, settings, clock):
    groq.replies = [reply(status=500), reply(status=429, headers={"retry-after": "2"})]
    assert reason_of(TEXT, settings) == "provider_limit"
    assert clock.slept == []


@pytest.mark.parametrize("headers, pause", [
    ({"retry-after": "120"}, 120), ({}, 60), ({"retry-after": "soon"}, 60), ({"retry-after": "nan"}, 60),
])
def test_long_429_pauses_every_call(groq, settings, clock, headers, pause):
    groq.replies = [reply(status=429, headers=headers)]
    assert reason_of(TEXT, settings) == "provider_limit"
    clock.now += pause - 1
    assert reason_of("Another brief entirely", settings, visitor="w") == "provider_limit"
    assert len(groq.payloads) == 1 and clock.slept == []
    clock.now += 2
    groq.replies = [reply()]
    assert read_brief(TEXT, "v", settings).is_brief


@pytest.mark.parametrize("failure", [httpx.ReadTimeout("slow"), httpx.ConnectError("down"), reply(status=503)])
def test_provider_failure_is_retried_once(groq, settings, failure):
    groq.replies = [failure, reply()]
    assert read_brief(TEXT, "v", settings).is_brief
    groq.replies = [failure, failure]
    assert reason_of(TEXT + "!", settings) == "provider_error"
    assert len(groq.payloads) == 4


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key_is_not_retried(groq, settings, status):
    groq.replies = [reply(status=status)]
    assert reason_of(TEXT, settings) == "provider_error"


@pytest.mark.parametrize("missing", [{"groq_api_key": None}, {"llm_model": None}])
def test_not_configured(groq, make_settings, missing):
    assert reason_of(TEXT, make_settings(**missing)) == "not_configured"
    assert groq.payloads == []


def test_visitor_limit(groq, make_settings, clock):
    settings = make_settings(visitor_per_hour=2)
    groq.replies = [reply(), reply(), reply(), reply()]
    read_brief("brief number one", "v", settings)
    read_brief("brief number two", "v", settings)
    assert reason_of("brief number three", settings) == "visitor_limit"
    read_brief("brief number three", "someone else", settings)
    clock.now += 3601
    read_brief("brief number four", "v", settings)
    assert list(brief_reader._visitors) == ["v"]  # idle visitors are forgotten


def test_pause_does_not_use_up_the_visitor_allowance(groq, make_settings, clock):
    settings = make_settings(visitor_per_hour=2)
    groq.replies = [reply(status=429, headers={"retry-after": "120"})]
    assert [reason_of(TEXT, settings) for _ in range(4)] == ["provider_limit"] * 4
    clock.now += 121
    groq.replies = [reply()]
    assert read_brief(TEXT, "v", settings).is_brief


@pytest.mark.parametrize("text_en, source_text", [
    ("Need a logo for my bakery", None), ("Bakery logo", "Need a logo for my bakery"),
])
def test_a_brief_repeated_as_a_requirement_is_not_cached(groq, settings, text_en, source_text):
    groq.replies = [reply(parsed(requirements=[req(text_en, source_text)])), reply()]
    read_brief("Need a logo for my bakery.", "v", settings)
    read_brief("Need a logo for my bakery.", "v", settings)
    assert len(groq.payloads) == 2


@pytest.mark.parametrize("cap, wait", [
    ({"llm_rpm": 1}, 61),
    ({"llm_rpd": 1}, 86401),
    ({"llm_tpm": 9000}, 61),  # 5000 used, so the next call's estimate of over 3000 plus the prompt does not fit
])
def test_provider_caps(groq, make_settings, clock, cap, wait):
    settings = make_settings(**cap)
    groq.replies = [reply(tokens=5000), reply()]
    read_brief("brief number one", "v", settings)
    assert reason_of("brief number two", settings) == "provider_limit"
    assert len(groq.payloads) == 1
    clock.now += wait
    read_brief("brief number two", "v", settings)


def test_retry_counts_towards_caps(groq, make_settings):
    groq.replies = [reply(status=500)]
    assert reason_of(TEXT, make_settings(llm_rpm=1)) == "provider_limit"
    assert len(groq.payloads) == 1


@pytest.mark.parametrize("first, second, reason", [
    (httpx.ReadTimeout("slow"), reply("not json"), "bad_output"),
    (reply("not json"), reply(status=500), "provider_error"),
    (reply(status=429, headers={"retry-after": "1"}), httpx.ReadTimeout("slow"), "provider_error"),
])
def test_one_retry_in_total_across_causes(groq, settings, first, second, reason):
    groq.replies = [first, second]
    assert reason_of(TEXT, settings) == reason
    assert len(groq.payloads) == 2


def test_hinglish_requirement_is_retried(groq, settings):
    groq.replies = [reply(HINGLISH), reply()]
    assert read_brief(TEXT, "v", settings).requirements[0].text_en == "Logo for a bakery"
    assert len(groq.payloads) == 2


@pytest.mark.parametrize("second", [reply(HINGLISH), reply("not json"), httpx.ReadTimeout("slow")])
def test_still_hinglish_is_returned_but_not_cached(groq, settings, second):
    groq.replies = [reply(HINGLISH), second]
    assert read_brief(TEXT, "v", settings).requirements[0].text_en == "Logo chahiye"
    groq.replies = [reply()]
    assert read_brief(TEXT, "v", settings).requirements[0].text_en == "Logo for a bakery"


def test_still_hinglish_is_returned_when_a_limit_blocks_the_retry(groq, make_settings):
    groq.replies = [reply(HINGLISH)]
    assert read_brief(TEXT, "v", make_settings(llm_rpm=1)).requirements[0].text_en == "Logo chahiye"
    brief_reader.reset_limits()
    groq.replies = [reply(HINGLISH), reply(status=429, headers={"retry-after": "30"})]
    assert read_brief(TEXT, "v", make_settings()).requirements[0].text_en == "Logo chahiye"
    assert reason_of("Another brief entirely", make_settings()) == "provider_limit"


def test_code_switched_brief_keeps_negation_and_original(groq, settings):
    text = "8 reels chahiye, clean style, zyada flashy nahi"
    groq.replies = [reply(parsed(category="video_editing", requirements=[
        req("8 reels", "8 reels chahiye"), req("Clean style", "clean style"),
        req("Not too flashy", "zyada flashy nahi"),
    ]))]
    brief = read_brief(text, "v", settings)
    assert brief.original_text == text
    assert [(r.text_en, r.source_text) for r in brief.requirements][2] == ("Not too flashy", "zyada flashy nahi")
    assert len(groq.payloads) == 1  # the client's Hinglish in source_text is not a reason to retry


def test_mixed_scripts_and_short_amount(groq, settings):
    text = "मुझे poster चाहिए, budget 6k"
    groq.replies = [reply(parsed(budget_total_inr=6000, requirements=[req("A poster", "मुझे poster चाहिए")]))]
    for _ in range(2):  # the second read comes from the cache
        brief = read_brief(text, "v", settings)
        assert (brief.original_text, brief.budget_total_inr) == (text, 6000)
        assert brief.requirements[0].source_text == "मुझे poster चाहिए"


def test_invented_source_text_is_cleared(groq, settings):
    groq.replies = [reply(parsed(requirements=[req("Logo for a bakery", "words the client never wrote")]))]
    assert read_brief(TEXT, "v", settings).requirements[0].source_text is None


def test_languages_stay_apart_and_output_becomes_a_requirement(groq, settings):
    groq.replies = [reply(parsed(communication_languages=["Marathi"], output_languages=["Hindi", "English"]))]
    brief = read_brief(TEXT, "v", settings)
    assert brief.communication_languages == ["Marathi"]
    assert brief.output_languages == ["Hindi", "English"]
    assert brief.requirements[-1].text_en == "Deliver in Hindi and English"

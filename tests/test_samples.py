"""Every brief here is made up, lives in tmp_path and is never evaluation data. The reader is faked."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import common  # noqa: E402
import save_samples  # noqa: E402
from app import pages  # noqa: E402
from app.config import Settings  # noqa: E402
from app.schemas import ParsedBrief, build_brief  # noqa: E402

FIELDS = {
    "is_brief": True, "category": "graphic_design", "budget_total_inr": 5, "communication_languages": [],
    "output_languages": ["Hindi"], "deadline_days": None, "deliverables": [], "missing": [],
    "requirements": [{"text_en": "FAKE hand-written", "source_text": None, "kind": "must", "skill_tags": []}],
}
READ = FIELDS | {"requirements": [
    {"text_en": "FAKE from the reader", "source_text": "FAKE brief", "kind": "nice", "skill_tags": ["branding"]}]}


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(pages, "DATA", tmp_path)
    monkeypatch.setattr(common, "reader_settings", lambda: None)
    monkeypatch.setattr(common, "read_live", lambda text, settings: build_brief(ParsedBrief(**READ), text))
    briefs = [{"id": f"fake-{split[0]}{n}", "split": split, "language": "hinglish",
               "original_text": f"FAKE brief {split} {n}", **FIELDS} for split in ("dev", "test") for n in range(4)]
    (tmp_path / "briefs.json").write_text(json.dumps(briefs))
    return tmp_path


def test_saves_what_the_reader_said_in_the_form_the_app_loads(data):
    save_samples.main(["fake-d2", "fake-d0"])
    first, second = pages.load_samples()
    assert (first.text, second.text) == ("FAKE brief dev 2", "FAKE brief dev 0")
    assert first.label == "Graphic design, in Hinglish"
    assert build_brief(first.parsed, first.text) == common.read_live(first.text, None)


@pytest.mark.parametrize("ids, message", [
    (["fake-d0", "fake-t1"], "fake-t1 is not a dev brief"), (["nobody"], "nobody is not a dev brief"),
    (["fake-d0", "fake-d1", "fake-d2", "fake-d3"], "one to three"), (["fake-d0", "fake-d0"], "one to three"),
])
def test_refuses_test_briefs_and_wrong_numbers(data, monkeypatch, ids, message):
    monkeypatch.setattr(common, "read_live", lambda *args: pytest.fail("nothing may be read"))
    with pytest.raises(SystemExit, match=message):
        save_samples.main(ids)
    assert not (data / "samples.json").exists()


def test_stops_when_the_reader_sees_no_brief(data, monkeypatch):
    monkeypatch.setattr(common, "read_live", lambda t, s: build_brief(ParsedBrief(**READ | {"is_brief": False}), t))
    with pytest.raises(SystemExit, match="Nothing was saved"):
        save_samples.main(["fake-d0"])
    assert not (data / "samples.json").exists()


def test_missing_briefs_or_key_is_one_clear_line(data, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(common, "DATA", data)
    monkeypatch.setattr(common, "Settings", lambda: Settings(_env_file=None, groq_api_key=None, llm_model=None))
    with pytest.raises(SystemExit) as error:
        save_samples.main(["fake-d0"])
    assert "GROQ_API_KEY" in str(error.value) and "\n" not in str(error.value)
    (data / "briefs.json").unlink()
    with pytest.raises(SystemExit) as error:
        save_samples.main(["fake-d0"])
    assert "Missing data/briefs.json" in str(error.value) and "\n" not in str(error.value)

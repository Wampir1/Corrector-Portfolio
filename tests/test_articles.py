"""Full article regressions: real NLP, source fidelity, and planted mistakes."""
import pytest
from fastapi.testclient import TestClient

from article_cases import ai_errors, article, with_errors, word_count
from app.ai import AIResult, Finding, locate_findings
from app.auth import hash_password
from app.config import Settings
from app.main import create_app
from app.rules import Highlight, check_text


@pytest.mark.parametrize("name", ["plain", "formatted", "english"])
def test_thousand_word_article_without_formal_errors(name):
    text = article(name)
    assert word_count(text) == (940 if name == "english" else 1000)
    findings = check_text(text)
    assert not [h for h in findings if h.rule_id != "repetition"]
    # Natural repetition remains eligible even across layout boundaries.
    assert findings
    assert all(0 <= h.start < h.end <= len(text) for h in findings)


@pytest.mark.parametrize("name", ["plain", "formatted", "english"])
def test_thousand_word_article_with_planted_formal_errors(name):
    text = with_errors(article(name), name)
    findings = check_text(text)
    for kind, expected in {
        "number": ["1200,98", "1000", "3 000"],
        "currency": ["USD", "USD", "USD", "$"],
        "dash": ["—"],
    }.items():
        assert [text[h.start:h.end] for h in findings if h.rule_id == kind] == expected
    assert not any(text[h.start:h.end] in {"13.10.2026", "120098", "2026"} for h in findings if h.rule_id == "number")


@pytest.mark.parametrize("line_ending", ["\n", "\r\n"])
@pytest.mark.parametrize("name", ["formatted", "english"])
def test_formatted_article_preserved_through_both_stages(tmp_path, line_ending, name):
    source = with_errors(article(name), name).replace("\n", line_ending)
    source = '🙂\t  ' + source + line_ending + '  «<b>Обычный текст</b>»\u00a0  '
    settings = Settings(username="test-owner", password_hash=hash_password("public-test-password"), database_path=str(tmp_path / "article.sqlite"))
    application = create_app(settings)

    async def known_ai(text, config):
        findings = []
        for quote, kind in ai_errors(name).values():
            index = text.index(quote)
            findings.append(Finding(kind=kind, quote=quote, before=text[max(0, index - 30):index], after=text[index + len(quote):index + len(quote) + 30]))
        return AIResult(locate_findings(text, findings), "complete")

    application.state.ai_checker = known_ai
    with TestClient(application) as client:
        session = client.post("/api/login", json={"username": "test-owner", "password": "public-test-password"}).json()
        response = client.post("/api/check", headers={"X-CSRF-Token": session["csrf"]}, json={"text": source})
    assert response.status_code == 200
    result = response.json()
    assert result["text"] == source
    assert result["ai_status"] == "complete"
    assert {item["rule_id"] for item in result["highlights"]} == {"repetition", "number", "currency", "dash", "agreement", "typo"}
    cursor, pieces = 0, []
    for item in result["highlights"]:
        assert cursor <= item["start"] < item["end"] <= len(source)
        pieces.extend((source[cursor:item["start"]], source[item["start"]:item["end"]]))
        cursor = item["end"]
    pieces.append(source[cursor:])
    assert "".join(pieces) == source
    markers = ["# ", "## ", "### ", "- a description", "1. Check", "• the task", "*practical observation", '"A useful explanation'] if name == "english" else ["# ", "## ", "### ", "- описание", "1. Проверить", "• проверить", "*практическая проверка", "«Объяснение"]
    for marker in markers:
        assert marker in result["text"]

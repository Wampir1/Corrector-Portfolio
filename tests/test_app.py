from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.ai import AIResult, Finding, locate_findings
from app.auth import hash_password
from app.config import Settings
from app.main import create_app
from app.rules import Highlight


@pytest.fixture
def client(tmp_path):
    settings = Settings(username="owner", password_hash=hash_password("test-password-123"), database_path=str(tmp_path / "test.sqlite"), max_text_length=1000)
    app = create_app(settings)
    app.state.python_checker = lambda text: [Highlight(text.index("—"), text.index("—") + 1, "dash")] if "—" in text else []
    with TestClient(app) as client:
        yield client


def login(client):
    result = client.post("/api/login", json={"username": "owner", "password": "test-password-123"})
    assert result.status_code == 200
    return {"X-CSRF-Token": result.json()["csrf"]}


def test_unauthenticated_requests_are_rejected(client):
    assert client.get("/api/session").status_code == 401
    assert client.post("/api/check", json={"text": "hello"}).status_code == 401


def test_login_logout_and_cookie_security(client):
    headers = login(client)
    assert client.get("/api/session").status_code == 200
    assert client.post("/api/logout", headers=headers, json={}).status_code == 200
    assert client.get("/api/session").status_code == 401
    assert client.post("/api/login", json={"username": "owner", "password": "wrong"}).status_code == 401


def test_multiple_sessions_remain_independent(client):
    headers = login(client)
    first_token = client.cookies.get("corrector_session")
    login(client)
    assert client.cookies.get("corrector_session") != first_token
    client.post("/api/logout", json={}, headers={"X-CSRF-Token": client.get("/api/session").json()["csrf"]})
    client.cookies.set("corrector_session", first_token)
    assert client.get("/api/session").json()["csrf"] == headers["X-CSRF-Token"]


def test_csrf_and_cross_origin_are_rejected(client):
    headers = login(client)
    assert client.post("/api/check", json={"text": "abc"}).status_code == 403
    assert client.post("/api/check", json={"text": "abc"}, headers={"X-CSRF-Token": "invalid"}).status_code == 403
    assert client.post("/api/check", json={"text": "abc"}, headers={**headers, "Origin": "https://other.example"}).status_code == 403


def test_result_preserves_unicode_whitespace_and_html_as_text(client):
    headers = login(client)
    source = '🙂 <script>alert(1)</script>\n\n  Текст\t— конец.  '
    response = client.post("/api/check", json={"text": source}, headers=headers)
    assert response.status_code == 200
    result = response.json()
    assert result["text"] == source
    assert result["highlights"][0]["start"] == source.index("—")
    assert result["ai_status"] == "unavailable"
    assert result["notice"]


def test_ai_overlap_wins_without_changing_source(client):
    headers = login(client)
    source = "ошибка —"
    async def fake_ai(text, config):
        return AIResult([Highlight(0, len(text), "agreement"), Highlight(0, 6, "typo")], "complete")
    client.app.state.ai_checker = fake_ai
    result = client.post("/api/check", json={"text": source}, headers=headers).json()
    assert result["text"] == source
    assert [item["rule_id"] for item in result["highlights"]] == ["typo", "agreement"]
    assert result["notice"] == ""


def test_request_limits_do_not_echo_sensitive_input(client):
    headers = login(client)
    assert client.post("/api/check", json={"text": "a" * 1001}, headers=headers).status_code == 413
    response = client.post("/api/login", json={"username": "owner", "password": "secret" * 200})
    assert response.status_code == 422
    assert "secret" not in response.text
    assert client.post("/api/check", json={"text": " "}, headers=headers).status_code == 422


def test_styles_generated_from_rule_registry(client):
    response = client.get("/rules.css")
    assert response.status_code == 200
    assert "rule-agreement" in response.text
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]


def test_ai_anchor_rejects_rewrites_substrings_and_ambiguity():
    source = "🙂 Компнаия и Компнаия. agreement."
    findings = [
        Finding(kind="typo", quote="Компания", before="", after=""),
        Finding(kind="typo", quote="Компнаия", before="", after=""),
        Finding(kind="typo", quote="agreemnet", before="", after=""),
        Finding(kind="typo", quote="наия", before="", after=""),
        Finding(kind="typo", quote="Компнаия", before="и ", after="."),
    ]
    result = locate_findings(source, findings)
    assert result == [Highlight(source.rindex("Компнаия"), source.rindex("Компнаия") + 8, "typo")]


def test_unique_ai_quote_does_not_depend_on_inaccurate_context():
    text = "Компания растет. Новая договор подписан."
    finding = Finding(kind="agreement", quote="Новая договор", before="incorrect context", after="also incorrect")
    start = text.index("Новая договор")
    assert locate_findings(text, [finding]) == [Highlight(start, start + len(finding.quote), "agreement")]


def test_daily_ai_limit_is_enforced(client):
    store = client.app.state.auth
    store.settings = replace(store.settings, max_ai_requests_per_day=1)
    assert store.claim_ai_request()
    assert not store.claim_ai_request()


def test_raw_docker_environment_preserves_password_hash_dollars(monkeypatch):
    encoded = hash_password("example-password-123")
    monkeypatch.setenv("APP_PASSWORD_HASH", '"' + encoded + '"')
    monkeypatch.setenv("OPENAI_API_KEY", '"sk-example-test-only"')
    settings = Settings.load()
    assert settings.password_hash == encoded
    assert settings.openai_key == "sk-example-test-only"

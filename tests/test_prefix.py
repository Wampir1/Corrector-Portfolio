import pytest
from fastapi.testclient import TestClient

from app.ai import AIResult
from app.auth import hash_password, COOKIE_NAME
from app.config import Settings
from app.main import create_app
from app.rules import Highlight


@pytest.mark.parametrize("prefix", ["/corrector", "/tools/corrector"])
def test_prefixed_login_assets_api_cookie_and_logout(tmp_path, prefix):
    settings = Settings(username="prefix-owner", password_hash=hash_password("public-test-password"), database_path=str(tmp_path / "prefix.sqlite"), base_path=prefix, cookie_secure=True)
    application = create_app(settings)
    application.state.python_checker = lambda text: [Highlight(text.index("—"), text.index("—") + 1, "dash")]

    async def known_ai(text, config):
        start = text.index("Teh")
        return AIResult([Highlight(start, start + 3, "typo")], "complete")

    application.state.ai_checker = known_ai
    with TestClient(application, base_url="https://testserver") as client:
        client.cookies.set(COOKIE_NAME, "old-root-token", domain="testserver.local", path="/")
        redirect = client.get(prefix, follow_redirects=False)
        assert redirect.status_code == 307 and redirect.headers["Location"].endswith(prefix + "/")
        page = client.get(prefix + "/")
        assert page.status_code == 200
        assert './static/style.css' in page.text and './static/app.js' in page.text and './rules.css' in page.text
        assert not list(client.cookies.jar)
        for path in ("/static/style.css", "/static/app.js", "/rules.css", "/health"):
            assert client.get(prefix + path).status_code == 200
        for path in ("/", "/api/session", "/static/app.js", "/other-service/", prefix + "-other/"):
            assert client.get(path).status_code == 404
        assert client.get(prefix + "/api/session").status_code == 401
        response = client.post(prefix + "/api/login", json={"username": "prefix-owner", "password": "public-test-password"})
        assert response.status_code == 200
        cookies = list(client.cookies.jar)
        assert len(cookies) == 1 and cookies[0].path == prefix and cookies[0].secure
        assert "HttpOnly" in response.headers.get_list("set-cookie")[-1]
        assert COOKIE_NAME not in client.build_request("GET", "/other-service/").headers.get("Cookie", "")
        headers = {"X-CSRF-Token": response.json()["csrf"], "Origin": "https://testserver"}
        source = "🙂\n\n  Teh report — исходный текст.  "
        assert client.post(prefix + "/api/check", json={"text": source}).status_code == 403
        assert client.post(prefix + "/api/check", json={"text": source}, headers={**headers, "Origin": "https://other.example"}).status_code == 403
        result = client.post(prefix + "/api/check", json={"text": source}, headers=headers)
        assert result.status_code == 200 and result.json()["text"] == source
        assert {h["rule_id"] for h in result.json()["highlights"]} == {"typo", "dash"}
        assert client.post(prefix + "/api/logout", json={}, headers=headers).status_code == 200
        assert not list(client.cookies.jar)
        assert client.get(prefix + "/api/session").status_code == 401


@pytest.mark.parametrize("prefix", ["corrector", "/corrector/", "/../corrector", "/corrector?x", "/corrector//other"])
def test_invalid_base_path_is_rejected(prefix):
    with pytest.raises(ValueError):
        Settings(base_path=prefix)

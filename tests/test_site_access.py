import hashlib
import json
import sqlite3
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app import auth
from app.auth import AuthStore, COOKIE_NAME, hash_password, token_hash
from app.config import Settings
from app.main import create_app
from app.site_access import SiteAccessError, load_site_access

LEGACY_PASSWORD = "legacy-test-password"
SHARED_PASSWORD = "common-test-password"
LEGACY_HASH = hash_password(LEGACY_PASSWORD)
SALT = "0123456789abcdef0123456789abcdef"
SHARED_HASH = "scrypt$16384$8$1$" + SALT + "$" + hashlib.scrypt(
    SHARED_PASSWORD.encode(), salt=bytes.fromhex(SALT), n=16384, r=8, p=1).hex()
ACTIVE = {"version": "a" * 32, "password_hash": SHARED_HASH}
INACTIVE = {"version": "", "password_hash": ""}


def publish(path, data):
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(data), encoding="utf-8")
    pending.replace(path)


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "credentials.json"
    publish(path, INACTIVE)
    settings = Settings(username="owner", password_hash=LEGACY_HASH,
                        database_path=str(tmp_path / "auth.sqlite"), site_access_file=str(path))
    return AuthStore(settings), path


def test_old_schema_migrates_without_deleting_rows(tmp_path):
    database = tmp_path / "legacy.sqlite"
    token = "old-session-token"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE account(id INTEGER PRIMARY KEY, username TEXT NOT NULL, password_hash TEXT NOT NULL);
            CREATE TABLE sessions(token_hash TEXT PRIMARY KEY, csrf TEXT NOT NULL, expires REAL NOT NULL);
            CREATE TABLE usage(day TEXT PRIMARY KEY,count INTEGER NOT NULL);
        """)
        db.execute("INSERT INTO account VALUES(1,?,?)", ("owner", LEGACY_HASH))
        db.execute("INSERT INTO sessions VALUES(?,?,?)", (token_hash(token), "old-csrf", time.time()+1000))
        db.execute("INSERT INTO usage VALUES('2026-11-19',7)")
    store = AuthStore(Settings(username="owner", password_hash=LEGACY_HASH, database_path=str(database)))
    assert store.session(token) == "old-csrf"
    with store.connect() as db:
        assert db.execute("SELECT access_version FROM sessions").fetchall() == [("",)]
        assert db.execute("SELECT count FROM usage").fetchall() == [(7,)]
        assert db.execute("SELECT username,password_hash FROM account").fetchall() == [("owner", LEGACY_HASH)]


def test_inactive_and_unset_keep_legacy_access(store):
    store, path = store
    token, csrf = store.login("owner", LEGACY_PASSWORD, "test")
    assert store.session(token) == csrf
    store.settings = replace(store.settings, site_access_file="")
    path.write_text("broken", encoding="utf-8")
    assert store.session(token) == csrf
    assert store.login("owner", LEGACY_PASSWORD, "test")


def test_activation_replaces_password_and_invalidates_sessions_without_deletion(store):
    store, path = store
    old_token, _ = store.login("owner", LEGACY_PASSWORD, "test")
    publish(path, ACTIVE)
    assert store.session(old_token) is None
    assert store.login("owner", LEGACY_PASSWORD, "test") is None
    assert store.login("another-owner", SHARED_PASSWORD, "test") is None
    token, csrf = store.login("owner", SHARED_PASSWORD, "test")
    assert store.session(token) == csrf
    with store.connect() as db:
        assert db.execute("SELECT access_version FROM sessions WHERE token_hash=?", (token_hash(token),)).fetchone() == (ACTIVE["version"],)
        assert db.execute("SELECT 1 FROM sessions WHERE token_hash=?", (token_hash(old_token),)).fetchone()
        assert db.execute("SELECT password_hash FROM account").fetchone() == (LEGACY_HASH,)


def test_rotation_is_observed_without_restart_and_preserves_legacy_sessions(store):
    store, path = store
    legacy_token, legacy_csrf = store.login("owner", LEGACY_PASSWORD, "test")
    publish(path, ACTIVE)
    first_token, _ = store.login("owner", SHARED_PASSWORD, "test")
    publish(path, ACTIVE | {"version": "b" * 32})
    assert store.session(first_token) is None
    new_token, csrf = store.login("owner", SHARED_PASSWORD, "test")
    assert store.session(new_token) == csrf
    publish(path, INACTIVE)
    assert store.session(legacy_token) == legacy_csrf
    assert store.session(new_token) is None


@pytest.mark.parametrize("raw", [
    None, "{", "[]", "{}", "null", '{"version":"","version":"","password_hash":""}',
    json.dumps(INACTIVE | {"unexpected": "field"}),
    json.dumps(INACTIVE | {"version": "a" * 32}),
    json.dumps(INACTIVE | {"password_hash": SHARED_HASH}),
    json.dumps(ACTIVE | {"version": "A" * 32}),
    json.dumps(ACTIVE | {"password_hash": SHARED_HASH.replace("16384", "32768")}),
    json.dumps(ACTIVE | {"password_hash": "scrypt:invalid"}),
    json.dumps(ACTIVE | {"password_hash": True}),
    " " * 4097,
])
def test_configured_missing_or_malformed_file_fails_closed(store, raw, monkeypatch):
    store, path = store
    token, _ = store.login("owner", LEGACY_PASSWORD, "test")
    if raw is None:
        path.unlink()
    else:
        path.write_text(raw, encoding="utf-8")

    def legacy_must_not_run(*args):
        pytest.fail("Broken shared configuration must not fall back to legacy")

    monkeypatch.setattr(auth, "verify_password", legacy_must_not_run)
    with pytest.raises(SiteAccessError):
        load_site_access(str(path))
    assert store.login("owner", LEGACY_PASSWORD, "test") is None
    assert store.login("owner", SHARED_PASSWORD, "test") is None
    assert store.session(token) is None


def test_rotation_during_password_verification_does_not_issue_session(store, monkeypatch):
    store, path = store
    publish(path, ACTIVE)
    original = auth.password_matches

    def rotate(password, encoded):
        accepted = original(password, encoded)
        publish(path, ACTIVE | {"version": "b" * 32})
        return accepted

    monkeypatch.setattr(auth, "password_matches", rotate)
    assert store.login("owner", SHARED_PASSWORD, "test") is None
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone() == (0,)


def test_rotation_during_session_lookup_is_rejected(store, monkeypatch):
    store, path = store
    publish(path, ACTIVE)
    token, _ = store.login("owner", SHARED_PASSWORD, "test")
    original = auth.load_site_access
    reads = 0

    def rotate_after_first_read(filename):
        nonlocal reads
        snapshot = original(filename)
        reads += 1
        if reads == 1:
            publish(path, ACTIVE | {"version": "b" * 32})
        return snapshot

    monkeypatch.setattr(auth, "load_site_access", rotate_after_first_read)
    assert store.session(token) is None


def test_rotation_during_session_creation_rolls_back(store, monkeypatch):
    store, path = store
    publish(path, ACTIVE)
    original = auth.load_site_access
    reads = 0

    def rotate_before_commit(filename):
        nonlocal reads
        reads += 1
        if reads == 3:
            publish(path, ACTIVE | {"version": "b" * 32})
        return original(filename)

    monkeypatch.setattr(auth, "load_site_access", rotate_before_commit)
    assert store.login("owner", SHARED_PASSWORD, "test") is None
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone() == (0,)


def test_http_login_session_csrf_and_rotation(store):
    store, path = store
    app = create_app(store.settings)
    app.state.python_checker = lambda text: []
    with TestClient(app) as client:
        legacy = client.post("/api/login", json={"username": "owner", "password": LEGACY_PASSWORD})
        assert legacy.status_code == 200
        publish(path, ACTIVE)
        assert client.get("/api/session").status_code == 401
        assert client.post("/api/login", json={"username": "owner", "password": LEGACY_PASSWORD}).status_code == 401
        response = client.post("/api/login", json={"username": "owner", "password": SHARED_PASSWORD})
        assert response.status_code == 200
        assert client.cookies.get(COOKIE_NAME)
        csrf = response.json()["csrf"]
        assert client.get("/api/session").status_code == 200
        assert client.post("/api/check", json={"text": "test"}).status_code == 403
        assert client.post("/api/check", headers={"X-CSRF-Token": csrf}, json={"text": "test"}).status_code == 200
        path.write_text("broken", encoding="utf-8")
        assert client.get("/api/session").status_code == 401
        assert client.post("/api/check", headers={"X-CSRF-Token": csrf}, json={"text": "test"}).status_code == 401


def test_site_access_env_is_optional_and_preserved(monkeypatch):
    monkeypatch.delenv("SITE_ACCESS_FILE", raising=False)
    assert Settings.load().site_access_file == ""
    monkeypatch.setenv("SITE_ACCESS_FILE", '"/run/site-access/credentials.json"')
    assert Settings.load().site_access_file == "/run/site-access/credentials.json"

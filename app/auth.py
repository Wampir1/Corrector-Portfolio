from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .site_access import SiteAccessError, load_site_access, password_matches

COOKIE_NAME = "corrector_session"


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    rounds = 600_000
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, rounds)
    return "$".join(("pbkdf2_sha256", str(rounds), base64.b64encode(salt).decode(), base64.b64encode(digest).decode()))


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, rounds, salt, expected = encoded.split("$")
        iterations = int(rounds)
        if algorithm != "pbkdf2_sha256" or not 100_000 <= iterations <= 2_000_000:
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt, validate=True), iterations)
        return hmac.compare_digest(digest, base64.b64decode(expected, validate=True))
    except (ValueError, TypeError):
        return False


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class AuthStore:
    """Only account hashes, sessions and counters are stored, never text."""

    def __init__(self, settings: Settings):
        self.settings = settings
        Path(settings.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS account (id INTEGER PRIMARY KEY CHECK(id=1), username TEXT NOT NULL, password_hash TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, csrf TEXT NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS login_attempts (client TEXT NOT NULL, timestamp REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS attempt_time ON login_attempts(timestamp);
                CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, count INTEGER NOT NULL);
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {column[1] for column in db.execute("PRAGMA table_info(sessions)")}
            if "access_version" not in columns:
                db.execute("ALTER TABLE sessions ADD COLUMN access_version TEXT NOT NULL DEFAULT ''")
            row = db.execute("SELECT username,password_hash FROM account WHERE id=1").fetchone()
            if settings.password_hash and row != (settings.username, settings.password_hash):
                db.execute("INSERT OR REPLACE INTO account VALUES (1,?,?)", (settings.username, settings.password_hash))
                db.execute("DELETE FROM sessions")

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.settings.database_path, timeout=10)

    def is_configured(self) -> bool:
        with self.connect() as db:
            return db.execute("SELECT 1 FROM account WHERE id=1").fetchone() is not None

    def login(self, username: str, password: str, client: str) -> tuple[str, str] | None:
        now = time.time()
        with self.connect() as db:
            db.execute("DELETE FROM login_attempts WHERE timestamp<?", (now - 900,))
            # Global limit protects against changing the client identifier.
            local = db.execute("SELECT COUNT(*) FROM login_attempts WHERE client=?", (client,)).fetchone()[0]
            total = db.execute("SELECT COUNT(*) FROM login_attempts").fetchone()[0]
            if local >= 10 or total >= 50:
                raise PermissionError("Слишком много попыток входа. Попробуйте через 15 минут.")
            db.execute("INSERT INTO login_attempts VALUES (?,?)", (client, now))
            account = db.execute("SELECT username,password_hash FROM account WHERE id=1").fetchone()
        if not account:
            return None
        try:
            access = load_site_access(self.settings.site_access_file)
        except SiteAccessError:
            return None
        # Hash verification runs even for an incorrect username. An active
        # shared password replaces, rather than supplements, the legacy one.
        password_ok = password_matches(password, access.password_hash) if access.version else verify_password(password, account[1])
        if not (hmac.compare_digest(username.encode(), account[0].encode()) and password_ok):
            return None
        try:
            if load_site_access(self.settings.site_access_file) != access:
                return None
        except SiteAccessError:
            return None
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        with self.connect() as db:
            db.execute("DELETE FROM login_attempts WHERE client=?", (client,))
            db.execute("DELETE FROM sessions WHERE expires<?", (now,))
            db.execute("INSERT INTO sessions (token_hash,csrf,expires,access_version) VALUES (?,?,?,?)", (token_hash(token), csrf, now + self.settings.session_hours * 3600, access.version))
            try:
                if load_site_access(self.settings.site_access_file) != access:
                    db.rollback()
                    return None
            except SiteAccessError:
                db.rollback()
                return None
        return token, csrf

    def session(self, token: str) -> str | None:
        if not token or len(token) > 128:
            return None
        try:
            access = load_site_access(self.settings.site_access_file)
        except SiteAccessError:
            return None
        with self.connect() as db:
            row = db.execute("SELECT csrf,access_version FROM sessions WHERE token_hash=? AND expires>?", (token_hash(token), time.time())).fetchone()
        if not row or row[1] != access.version:
            return None
        try:
            if load_site_access(self.settings.site_access_file) != access:
                return None
        except SiteAccessError:
            return None
        return row[0]

    def logout(self, token: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash(token),))

    def claim_ai_request(self) -> bool:
        day = datetime.now(timezone.utc).date().isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM usage WHERE day<?", (day,))
            count = db.execute("SELECT count FROM usage WHERE day=?", (day,)).fetchone()
            if count and count[0] >= self.settings.max_ai_requests_per_day:
                return False
            db.execute("INSERT INTO usage VALUES (?,1) ON CONFLICT(day) DO UPDATE SET count=count+1", (day,))
        return True

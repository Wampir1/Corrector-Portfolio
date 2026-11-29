from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values
from io import StringIO


@dataclass(frozen=True)
class Settings:
    username: str = "corrector"
    password_hash: str = ""
    openai_key: str = ""
    openai_model: str = "gpt-6.2-sol"
    ai_timeout: float = 45
    max_text_length: int = 20_000
    session_hours: int = 24
    cookie_secure: bool = False
    database_path: str = "data/corrector.sqlite3"
    max_ai_requests_per_day: int = 100
    base_path: str = ""
    site_access_file: str = ""

    def __post_init__(self):
        if self.base_path and not re.fullmatch(r"/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", self.base_path):
            raise ValueError("APP_BASE_PATH должен быть адресом вида /corrector без завершающего слеша.")

    @classmethod
    def load(cls) -> "Settings":
        # Do not expand $ inside API keys or password hashes.
        values = dotenv_values(Path(__file__).resolve().parents[1] / ".env", interpolate=False)

        def value(name: str, default: str) -> str:
            if name not in os.environ:
                return values.get(name) or default
            raw = os.environ[name]
            # Compose format:raw keeps literal outer quotes and $ signs.
            # Decode those quotes without expanding dollar signs in secrets.
            if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"'", '"'}:
                return dotenv_values(stream=StringIO("VALUE=" + raw), interpolate=False).get("VALUE") or default
            return raw or default

        return cls(
            username=value("APP_USERNAME", "corrector"),
            password_hash=value("APP_PASSWORD_HASH", ""),
            openai_key=value("OPENAI_API_KEY", ""),
            openai_model=value("OPENAI_MODEL", "gpt-6.2-sol"),
            ai_timeout=float(value("OPENAI_TIMEOUT_SECONDS", "45")),
            max_text_length=int(value("MAX_TEXT_LENGTH", "20000")),
            session_hours=int(value("SESSION_HOURS", "24")),
            cookie_secure=value("COOKIE_SECURE", "false").lower() == "true",
            database_path=value("DATABASE_PATH", "data/corrector.sqlite3"),
            max_ai_requests_per_day=int(value("MAX_AI_REQUESTS_PER_DAY", "100")),
            base_path=value("APP_BASE_PATH", "").rstrip("/"),
            site_access_file=value("SITE_ACCESS_FILE", ""),
        )

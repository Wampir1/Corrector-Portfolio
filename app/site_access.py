"""Read the owner's shared credential atomically published by Mexico Agents."""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from pathlib import Path


class SiteAccessError(Exception):
    """Configured credentials are unavailable; legacy access must not apply."""


@dataclass(frozen=True)
class SiteAccess:
    version: str = ""
    password_hash: str = ""


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate credential field")
        value[key] = item
    return value


def load_site_access(path: str) -> SiteAccess:
    if not path:
        return SiteAccess()
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError
        data = json.loads(raw, object_pairs_hook=_unique_object)
        if not isinstance(data, dict) or set(data) != {"version", "password_hash"}:
            raise ValueError
        version, encoded = data["version"], data["password_hash"]
        if not isinstance(version, str) or not isinstance(encoded, str):
            raise ValueError
        if version == encoded == "":
            return SiteAccess()
        if not re.fullmatch(r"[0-9a-f]{32}", version):
            raise ValueError
        if not re.fullmatch(r"scrypt\$16384\$8\$1\$[0-9a-f]{32}\$[0-9a-f]{128}", encoded):
            raise ValueError
        return SiteAccess(version, encoded)
    except (OSError, ValueError, TypeError, UnicodeError):
        raise SiteAccessError("Shared credentials are unavailable") from None


def password_matches(password: str, encoded: str) -> bool:
    # load_site_access has already validated the fixed Mexico scrypt format.
    try:
        algorithm, n, r, p, salt, expected = encoded.split("$")
        if (algorithm, n, r, p) != ("scrypt", "16384", "8", "1"):
            return False
        digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1)
        return hmac.compare_digest(digest.hex(), expected)
    except (ValueError, TypeError):
        return False

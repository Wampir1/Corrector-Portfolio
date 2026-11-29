"""Change only the non-secret model setting; keep every other byte intact."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / ".env"
    original = path.read_bytes()
    pattern = rb"(?m)^OPENAI_MODEL=[^\r\n]*"
    if len(re.findall(pattern, original)) != 1:
        raise RuntimeError("Expected one model setting; settings have not changed.")
    updated = re.sub(pattern, b"OPENAI_MODEL=gpt-6.2-sol", original)
    assert re.sub(pattern, b"OPENAI_MODEL=", updated) == re.sub(pattern, b"OPENAI_MODEL=", original)
    path.write_bytes(updated)
    print("Model updated to gpt-6.2-sol; all other settings unchanged.")


if __name__ == "__main__":
    main()

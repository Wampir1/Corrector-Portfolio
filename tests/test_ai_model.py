import asyncio
from types import SimpleNamespace

import pytest

from app import ai
from app.config import Settings
from scripts import select_model


def test_default_model_and_existing_environment_override(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert Settings().openai_model == Settings.load().openai_model == "gpt-6.2-sol"
    monkeypatch.setenv("OPENAI_MODEL", '"custom-deployment-model"')
    assert Settings.load().openai_model == "custom-deployment-model"


@pytest.mark.parametrize("model,reasoning", [
    ("gpt-6.2-sol", {"effort": "low"}),
    ("gpt-5.4-mini", {"effort": "low"}),
    ("gpt-4.1-mini", None),
])
def test_responses_request_preserves_contract(monkeypatch, model, reasoning):
    requests = []
    connections = []

    class Client:
        def __init__(self, **kwargs):
            connections.append(kwargs)
            self.responses = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def parse(self, **kwargs):
            requests.append(kwargs)
            return SimpleNamespace(status="completed", output_parsed=ai.Findings(findings=[]))

    monkeypatch.setattr(ai, "AsyncOpenAI", Client)
    source = "Original русский and English text."
    result = asyncio.run(ai.check_ai(source, Settings(openai_key="test-only", openai_model=model)))
    assert result.status == "complete"
    request, = requests
    assert request["model"] == model
    assert request["input"] == [{"role": "user", "content": source}]
    assert request["instructions"] == ai.INSTRUCTIONS
    assert request["store"] is False
    assert request["text_format"] is ai.Findings
    assert request["max_output_tokens"] == 5000
    assert request.get("reasoning") == reasoning
    assert request.get("temperature") == (0 if model.startswith("gpt-4.1") else None)
    assert connections[0]["max_retries"] == 0


def test_model_selection_changes_only_model_bytes(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    original = (b'OPENAI_API_KEY="test-only-$unchanged"\r\n'
                b'OPENAI_MODEL=gpt-5.4-mini\r\n'
                b'APP_PASSWORD_HASH="$unchanged-test-hash"\r\n')
    path.write_bytes(original)
    monkeypatch.setattr(select_model, "ROOT", tmp_path)
    select_model.main()
    assert path.read_bytes() == original.replace(b'OPENAI_MODEL=gpt-5.4-mini', b'OPENAI_MODEL=gpt-6.2-sol')


def test_model_selection_rejects_ambiguous_config(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    original = b"OPENAI_MODEL=one\nOPENAI_MODEL=two\n"
    path.write_bytes(original)
    monkeypatch.setattr(select_model, "ROOT", tmp_path)
    with pytest.raises(RuntimeError):
        select_model.main()
    assert path.read_bytes() == original

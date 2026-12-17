from unittest.mock import Mock, patch

import pytest

from mem0.configs.llms.base import BaseLlmConfig
from mem0.llms.sarvam import SarvamLLM


@pytest.fixture
def sarvam_llm():
    config = BaseLlmConfig(model="sarvam-105b", temperature=0.7, max_tokens=100, top_p=1.0, api_key="test-api-key")
    return SarvamLLM(config)


def _mock_post(content="Hello there!"):
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {"choices": [{"message": {"content": content}}]}
    return mock_response


def test_generate_response_returns_content(sarvam_llm):
    with patch("mem0.llms.sarvam.requests.post", return_value=_mock_post("Hi!")) as mock_post:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
        ]
        response = sarvam_llm.generate_response(messages)

    assert response == "Hi!"
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == "sarvam-105b"
    assert sent_payload["messages"] == messages
    assert sent_payload["temperature"] == 0.7


def test_generate_response_forwards_extra_kwargs(sarvam_llm):
    """Per the LLMBase contract, extra provider-specific kwargs must be accepted and
    forwarded into the Sarvam request payload."""
    with patch("mem0.llms.sarvam.requests.post", return_value=_mock_post("Hi!")) as mock_post:
        messages = [{"role": "user", "content": "Hello"}]
        response = sarvam_llm.generate_response(messages, frequency_penalty=0.5)

    assert response == "Hi!"
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["frequency_penalty"] == 0.5


def test_defaults_to_sarvam_105b_on_v2(monkeypatch):
    """Sarvam-M is retired and /v1 is legacy: the defaults must reach a model the API serves."""
    monkeypatch.delenv("SARVAM_API_BASE", raising=False)
    llm = SarvamLLM(BaseLlmConfig(api_key="test-api-key"))
    with patch("mem0.llms.sarvam.requests.post", return_value=_mock_post()) as mock_post:
        llm.generate_response([{"role": "user", "content": "Hello"}])

    assert mock_post.call_args.args[0] == "https://api.sarvam.ai/v2/chat/completions"
    assert mock_post.call_args.kwargs["json"]["model"] == "sarvam-105b"


def test_model_dict_without_name_defaults_to_sarvam_105b():
    llm = SarvamLLM(BaseLlmConfig(model={"reasoning_effort": "high"}, api_key="test-api-key"))
    with patch("mem0.llms.sarvam.requests.post", return_value=_mock_post()) as mock_post:
        llm.generate_response([{"role": "user", "content": "Hello"}])

    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == "sarvam-105b"
    assert sent_payload["reasoning_effort"] == "high"


def test_generate_response_forwards_response_format(sarvam_llm):
    """Memory.add asks for JSON mode; the request must carry it."""
    with patch("mem0.llms.sarvam.requests.post", return_value=_mock_post('{"memory": []}')) as mock_post:
        sarvam_llm.generate_response([{"role": "user", "content": "Hello"}], response_format={"type": "json_object"})

    assert mock_post.call_args.kwargs["json"]["response_format"] == {"type": "json_object"}


def test_generate_response_forwards_configured_reasoning_effort():
    llm = SarvamLLM(BaseLlmConfig(model="sarvam-105b", reasoning_effort="none", api_key="test-api-key"))
    with patch("mem0.llms.sarvam.requests.post", return_value=_mock_post()) as mock_post:
        llm.generate_response([{"role": "user", "content": "Hello"}])

    assert mock_post.call_args.kwargs["json"]["reasoning_effort"] == "none"


def test_factory_accepts_documented_sarvam_base_url(monkeypatch):
    """`sarvam_base_url` is a documented config key; the factory must accept it."""
    from mem0.utils.factory import LlmFactory

    monkeypatch.delenv("SARVAM_API_BASE", raising=False)
    llm = LlmFactory.create(
        "sarvam",
        {"api_key": "test-api-key", "sarvam_base_url": "https://proxy.example.com/v2", "reasoning_effort": "low"},
    )
    with patch("mem0.llms.sarvam.requests.post", return_value=_mock_post()) as mock_post:
        llm.generate_response([{"role": "user", "content": "Hello"}])

    assert mock_post.call_args.args[0] == "https://proxy.example.com/v2/chat/completions"
    assert mock_post.call_args.kwargs["json"]["reasoning_effort"] == "low"

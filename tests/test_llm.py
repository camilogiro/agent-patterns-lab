"""The wrapper turns every kind of unusable reply into an LLMError."""

import asyncio
import json

import httpx2
import pytest
from anthropic import AsyncAnthropic

from parallelization.models import TopicGradeReply
from shared.llm import MAX_SIMULTANEOUS_CALLS, AnthropicLLM, LLMError

GOOD = json.dumps({"evidence": [], "reason": "r", "score": 3})


def llm_replying(monkeypatch, handler) -> AnthropicLLM:
    """The real wrapper and SDK, with the network replaced by `handler`."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    llm = AnthropicLLM()
    llm._client = AsyncAnthropic(
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return llm


def message(text: str, stop_reason: str = "end_turn") -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": text}] if text else [],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


def ask(llm: AnthropicLLM) -> TopicGradeReply:
    return asyncio.run(llm.ask("system", "user", TopicGradeReply))


def test_returns_the_parsed_reply_and_sends_the_schema(monkeypatch):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return message(GOOD)

    assert ask(llm_replying(monkeypatch, handler)).score == 3
    assert sent[0]["output_config"]["format"]["type"] == "json_schema"
    assert sent[0]["thinking"] == {"type": "between_tools"}


@pytest.mark.parametrize(
    "response",
    [
        message("", stop_reason="refusal"),
        message(GOOD, stop_reason="max_tokens"),
        message('{"evidence": ['),
        httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "no"}}),
        httpx2.Response(500, json={}),
    ],
    ids=["refusal", "max_tokens", "cut-off json", "bad key", "server error"],
)
def test_unusable_replies_become_llm_errors(monkeypatch, response):
    with pytest.raises(LLMError):
        ask(llm_replying(monkeypatch, lambda request: response))


def test_limits_simultaneous_calls(monkeypatch):
    running = most_running = 0

    async def handler(request):
        nonlocal running, most_running
        running += 1
        most_running = max(most_running, running)
        await asyncio.sleep(0.01)
        running -= 1
        return message(GOOD)

    llm = llm_replying(monkeypatch, handler)

    async def ask_many():
        await asyncio.gather(*(llm.ask("s", "u", TopicGradeReply) for _ in range(12)))

    asyncio.run(ask_many())
    assert most_running == MAX_SIMULTANEOUS_CALLS

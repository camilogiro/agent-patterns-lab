"""The only file that talks to the LLM provider."""

import asyncio
import os
from typing import Protocol

import anthropic
from anthropic import AsyncAnthropic
from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_SIMULTANEOUS_CALLS = 5
MAX_TOKENS = 16_000


class LLMError(Exception):
    """The call failed, or its reply can't be used."""


class LLM(Protocol):
    """What the patterns need from an LLM.

    A Protocol is an interface that is matched by shape: a class satisfies it by
    having these members, without writing `implements LLM`. The tests' fake does.
    """

    model: str

    async def ask[T: BaseModel](self, system: str, user: str, reply_type: type[T]) -> T:
        """Send one prompt and return the reply as a `reply_type` object."""
        ...


class AnthropicLLM:
    def __init__(self) -> None:
        self.model = os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODEL
        # Finds the credentials itself: ANTHROPIC_API_KEY, or an `ant auth login`.
        self._client = AsyncAnthropic()
        # Lets this many calls through at once; the rest wait their turn.
        self._slots = asyncio.Semaphore(MAX_SIMULTANEOUS_CALLS)

    async def ask[T: BaseModel](self, system: str, user: str, reply_type: type[T]) -> T:
        try:
            async with self._slots:
                # The SDK already retries rate limits and network errors twice.
                response = await self._client.messages.parse(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_format=reply_type,
                    **_model_settings(self.model),
                )
        except anthropic.AnthropicError as error:
            raise LLMError(f"{type(error).__name__}: {error}") from error
        except ValidationError as error:
            raise LLMError(f"the reply didn't match {reply_type.__name__}: {error}") from error

        # No fallback model on a refusal: a grade from another model would
        # quietly spoil the comparison, so it counts as a failure.
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise LLMError(f"no usable reply (stop_reason: {response.stop_reason})")
        return response.parsed_output


def _model_settings(model: str) -> dict:
    """Grade the way Tudomy does: Sonnet 5.5 with thinking off.

    Other models reject this setting, so they run with their defaults.
    """
    if model == "claude-sonnet-5-5":
        return {"thinking": {"type": "between_tools"}}
    return {}

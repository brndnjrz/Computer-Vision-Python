"""The chat model behind the companion, and the one interface the rest of the app uses to reach it.

`OllamaBrain` talks to a local Ollama server (https://ollama.com). Nothing leaves the machine.
Another model or provider only needs a class with the same two methods.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel

logger = logging.getLogger("companion.chat")

Role = Literal["system", "user", "assistant"]

CONNECT_TIMEOUT_S = 3.0
# A cold start loads the model into memory first, which can take a while on the first message.
READ_TIMEOUT_S = 120.0


class ChatMessage(BaseModel):
    role: Role
    content: str
    # Base64 JPEGs for a model that can read images (a close look through the camera). Never kept
    # in the history: only the message they came with carries them.
    images: list[str] | None = None


BrainState = Literal["ready", "unavailable", "model_missing"]


class BrainStatus(BaseModel):
    state: BrainState
    model: str
    detail: str | None = None


class BrainError(Exception):
    """The model could not produce a reply. The message is written for the person using the app."""


class ChatBrain(Protocol):
    """What the chat needs from a model. Tests swap in a fake."""

    async def check(self) -> BrainStatus: ...

    def stream_reply(self, messages: list[ChatMessage]) -> AsyncIterator[str]: ...


async def can_see(brain: ChatBrain) -> bool:
    """Can this model read images? Brains without a way to tell are assumed not to."""
    check = getattr(brain, "can_see", None)
    if check is None:
        return False
    try:
        return bool(await check())
    except Exception as exc:  # a failed check just means no close look this time
        logger.info("Couldn't tell whether %s can read images: %s", getattr(brain, "model", "the model"), exc)
        return False


def _not_running(base_url: str) -> str:
    return f"Ollama isn't running at {base_url}. Open the Ollama app, or run `ollama serve` in a terminal."


def _not_downloaded(model: str) -> str:
    return f"The model {model} isn't downloaded. Run `ollama pull {model}` in a terminal."


def _same_model(wanted: str, available: str) -> bool:
    """`llama3.2` matches `llama3.2:latest`; an explicit tag must match exactly."""
    if ":" in wanted:
        return wanted == available
    return available.split(":", 1)[0] == wanted


class OllamaBrain:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        temperature: float = 0.8,
        max_tokens: int = 220,
        think: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        # Models like Qwen 3.5 can reason privately before answering. That takes seconds, so it is off
        # for conversation. Ollama accepts `think: false` for models that can't think at all, too.
        self.think = think
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(READ_TIMEOUT_S, connect=CONNECT_TIMEOUT_S)
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=self._transport)

    async def check(self) -> BrainStatus:
        """Is Ollama running, and is the model downloaded?"""
        try:
            async with self._client() as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
                names = [m.get("name", "") for m in response.json().get("models", [])]
        except httpx.HTTPError as exc:
            logger.info("Ollama check failed: %s", exc)
            return BrainStatus(state="unavailable", model=self.model, detail=_not_running(self.base_url))
        if not any(_same_model(self.model, name) for name in names):
            return BrainStatus(state="model_missing", model=self.model, detail=_not_downloaded(self.model))
        return BrainStatus(state="ready", model=self.model)

    async def can_see(self) -> bool:
        """True if the model reads images (Ollama lists "vision" among its capabilities)."""
        try:
            async with self._client() as client:
                response = await client.post("/api/show", json={"model": self.model})
                response.raise_for_status()
                return "vision" in (response.json().get("capabilities") or [])
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("Ollama show failed for %s: %s", self.model, exc)
            return False

    async def stream_reply(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Yields the reply a few characters at a time, as the model writes it."""
        body = {
            "model": self.model,
            "messages": [m.model_dump(exclude_none=True) for m in messages],
            "stream": True,
            "think": self.think,
            # Keep the model loaded between messages, so replies after the first start quickly.
            "keep_alive": "30m",
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        try:
            async with self._client() as client, client.stream("POST", "/api/chat", json=body) as response:
                if response.status_code == 404:
                    raise BrainError(_not_downloaded(self.model))
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise BrainError(f"Ollama reported an error: {chunk['error']}")
                    # With thinking on, the reasoning arrives separately as "thinking" and is never spoken.
                    text = chunk.get("message", {}).get("content", "")
                    if text:
                        yield text
                    if chunk.get("done"):
                        return
        except httpx.ConnectError as exc:
            raise BrainError(_not_running(self.base_url)) from exc
        except httpx.TimeoutException as exc:
            raise BrainError("The model took too long to answer. Try again, or try a smaller model.") from exc
        except httpx.HTTPStatusError as exc:
            raise BrainError(f"Ollama returned an error (HTTP {exc.response.status_code}).") from exc
        except json.JSONDecodeError as exc:
            raise BrainError("Ollama sent a reply this app could not read.") from exc

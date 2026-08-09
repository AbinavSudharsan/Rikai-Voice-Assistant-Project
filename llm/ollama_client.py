"""Streaming chat against a local Ollama server.

Replies stream token-by-token rather than arriving all at once. That matters
less for printing than it will for Stage 3: once TTS is wired in, we can start
speaking the first sentence while the model is still writing the rest, which is
the difference between a snappy assistant and a laggy one.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Iterator

import httpx

import config


class OllamaError(RuntimeError):
    """Ollama is unreachable, or the requested model isn't there."""


@dataclass
class ReplyStats:
    text: str
    time_to_first_token: float
    total_seconds: float
    eval_count: int

    @property
    def tokens_per_second(self) -> float:
        # Generation time excludes the wait for the first token, which is
        # prompt processing rather than generation.
        gen = self.total_seconds - self.time_to_first_token
        if gen <= 0 or self.eval_count <= 0:
            return 0.0
        return self.eval_count / gen


class OllamaClient:
    def __init__(
        self,
        model: str = config.OLLAMA_MODEL,
        host: str = config.OLLAMA_HOST,
        system_prompt: str = config.SYSTEM_PROMPT,
        keep_alive: str = config.KEEP_ALIVE,
        max_history_turns: int = config.MAX_HISTORY_TURNS,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.keep_alive = keep_alive
        self.max_history_turns = max_history_turns
        self.history: list[dict[str, str]] = []
        self.last_stats: ReplyStats | None = None

        # Generous read timeout: the first token can take several seconds if
        # Ollama has to pull the model into VRAM first.
        self._client = httpx.Client(
            base_url=host, timeout=httpx.Timeout(connect=5.0, read=180.0, write=30.0, pool=5.0)
        )

    # --- setup ------------------------------------------------------------

    def ensure_available(self) -> None:
        """Fail early with a useful message rather than mid-conversation."""
        try:
            response = self._client.get("/api/tags")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self._client.base_url}. Is it running? ({exc})"
            ) from exc

        names = {m["name"] for m in response.json().get("models", [])}
        # Ollama reports "llama3.1:latest"; config usually says "llama3.1".
        if self.model not in names and f"{self.model}:latest" not in names:
            raise OllamaError(
                f"Model {self.model!r} not found. Available: {', '.join(sorted(names)) or 'none'}\n"
                f"Pull it with:  ollama pull {self.model}"
            )

    # --- conversation -----------------------------------------------------

    def reset(self) -> None:
        self.history.clear()

    def warmup(self) -> float:
        """Absorb the first-request cost without touching conversation history.

        Ollama re-warms when another process claims VRAM, so the first request
        *after* Whisper and Kokoro load costs ~2.5 s where later ones cost ~0.3 s.
        Calling this once at startup, after the other models are resident, keeps
        that off the user's first real question.
        """
        start = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": config.NUM_CTX, "num_predict": 1},
        }
        try:
            self._client.post("/api/chat", json=payload).raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama warmup failed: {exc}") from exc
        return time.perf_counter() - start

    def _messages(self, user_text: str) -> list[dict[str, str]]:
        # Trim oldest exchanges first so long sessions can't grow the prompt
        # past NUM_CTX and start evicting the system prompt.
        keep = self.max_history_turns * 2
        return [
            {"role": "system", "content": self.system_prompt},
            *self.history[-keep:],
            {"role": "user", "content": user_text},
        ]

    def chat_stream(self, user_text: str) -> Iterator[str]:
        """Yield reply text as it is generated.

        History is only updated once the stream completes, so an interrupted
        reply doesn't leave a half-finished assistant turn in the context.
        `last_stats` is populated when the generator is exhausted.
        """
        payload = {
            "model": self.model,
            "messages": self._messages(user_text),
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": config.NUM_CTX,
                "num_predict": config.MAX_TOKENS,
                "temperature": config.TEMPERATURE,
            },
        }

        parts: list[str] = []
        start = time.perf_counter()
        first_token_at: float | None = None
        eval_count = 0

        try:
            with self._client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise OllamaError(chunk["error"])

                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        parts.append(piece)
                        yield piece

                    if chunk.get("done"):
                        eval_count = chunk.get("eval_count", 0)
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc

        total = time.perf_counter() - start
        text = "".join(parts).strip()

        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": text})
        self.last_stats = ReplyStats(
            text=text,
            time_to_first_token=(first_token_at - start) if first_token_at else total,
            total_seconds=total,
            eval_count=eval_count,
        )

    def chat(self, user_text: str) -> ReplyStats:
        """Non-streaming convenience wrapper."""
        for _ in self.chat_stream(user_text):
            pass
        assert self.last_stats is not None
        return self.last_stats

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

"""Turning a stream of LLM tokens into speakable sentences.

Kept separate from the speaker so the chunking rules can be tested without a
network round trip.
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator

import config

# Markdown that would otherwise be read out literally ("asterisk asterisk").
# The system prompt already discourages it; this is the safety net for when the
# model ignores it anyway.
_MARKDOWN = [
    (re.compile(r"```[\s\S]*?```"), " "),          # fenced code blocks
    (re.compile(r"`([^`]*)`"), r"\1"),              # inline code
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),        # bold
    (re.compile(r"(?<!\w)\*([^*\n]+)\*(?!\w)"), r"\1"),  # italics
    (re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)"), r"\1"),    # underscore italics
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),   # headers
    (re.compile(r"^\s*[-*+•]\s+", re.M), ""),       # bullet markers
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),  # links -> label only
]

# A sentence ends at .!? followed by whitespace or end of string -- but not when
# the period belongs to a decimal ("3.5") or a single-letter initial ("J. Smith").
_SENTENCE_END = re.compile(r"(?<![A-Z0-9])[.!?]+[\"')\]]*(?=\s|$)")


def clean_for_speech(text: str) -> str:
    for pattern, replacement in _MARKDOWN:
        text = pattern.sub(replacement, text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _split_ready(buffer: str) -> tuple[str | None, str]:
    """Pull one speakable sentence off the front of `buffer`, if there is one.

    Returns (sentence_or_None, remaining_buffer).
    """
    for match in _SENTENCE_END.finditer(buffer):
        end = match.end()
        # Too short to be worth its own network round trip -- keep growing and
        # let this sentence ride along with the next one.
        if end < config.MIN_SENTENCE_CHARS:
            continue
        return buffer[:end].strip(), buffer[end:].lstrip()

    # No usable sentence break, but the buffer is getting long. Break at the
    # last comma or space so we say something rather than stalling.
    if len(buffer) >= config.MAX_SENTENCE_CHARS:
        cut = max(buffer.rfind(", "), buffer.rfind(" "))
        if cut > config.MIN_SENTENCE_CHARS:
            return buffer[:cut].strip(), buffer[cut:].lstrip()

    return None, buffer


class SentenceBuffer:
    """Incremental sentence splitter for a push-style token stream.

    Push-based rather than a generator, so the caller can keep printing tokens
    the instant they arrive instead of blocking until a sentence completes.
    """

    def __init__(self) -> None:
        self._buffer = ""

    def push(self, chunk: str) -> list[str]:
        """Add a chunk; return any sentences that just became complete."""
        self._buffer += chunk
        ready: list[str] = []
        while True:
            sentence, self._buffer = _split_ready(self._buffer)
            if sentence is None:
                break
            spoken = clean_for_speech(sentence)
            if spoken:
                ready.append(spoken)
        return ready

    def flush(self) -> str | None:
        """Return whatever is left over at the end of the stream."""
        tail = clean_for_speech(self._buffer)
        self._buffer = ""
        return tail or None


def iter_sentences(chunks: Iterable[str]) -> Iterator[str]:
    """Generator form of SentenceBuffer, convenient for tests."""
    buffer = SentenceBuffer()
    for chunk in chunks:
        yield from buffer.push(chunk)
    tail = buffer.flush()
    if tail:
        yield tail

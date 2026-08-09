"""Speech output via Kokoro-82M, running locally.

This closes the last hole in the pipeline: nothing leaves the machine. Whisper,
llama3.1 and now the voice all run here.

Two consequences of dropping gTTS, both good:

* No network round trip. gTTS cost ~0.9 s per call whatever the text; Kokoro's
  cost scales with how much audio it produces and needs no connection at all.
* No per-sentence rate limiting to worry about.

The sentence pipeline in SpeechSession below is kept regardless. Kokoro is fast
but not instant, and generating sentence two while sentence one plays is still
what keeps the assistant feeling responsive on longer replies.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

import config

# Kokoro pulls its weights through huggingface_hub, which otherwise caches into
# ~/.cache. Point it at the project's models/ dir like every other model here.
# Must happen before kokoro is imported.
os.environ.setdefault("HF_HOME", str(config.MODEL_CACHE_DIR))

# Even with everything cached, huggingface_hub revalidates against the CDN on
# load -- measured as 12 outbound connections per startup. The loop still works
# without a network (it falls back to the cache), but it is not *silent*. Once
# the weights are on disk, switch the hub to offline so it genuinely never
# reaches out. Left online for the first run so the download can happen.
_KOKORO_CACHE = config.MODEL_CACHE_DIR / "hub" / "models--hexgrad--Kokoro-82M"
if config.FORCE_OFFLINE or (config.HF_OFFLINE_WHEN_CACHED and _KOKORO_CACHE.is_dir()):
    os.environ["HF_HUB_OFFLINE"] = "1"

from kokoro import KPipeline  # noqa: E402  (must follow the HF_HOME setup)

from tts.text import SentenceBuffer, clean_for_speech  # noqa: E402

_SENTINEL = object()

# Kokoro always produces 24 kHz mono.
KOKORO_SAMPLE_RATE = 24000

# The voice name's first letter selects the pipeline's language pack:
# 'a' American English, 'b' British English.
_LANG_CODE_BY_PREFIX = {"a": "a", "b": "b"}


class SpeechError(RuntimeError):
    """Synthesis failed."""


@dataclass
class SpeechStats:
    text: str
    sentences: int
    time_to_first_audio: float
    total_seconds: float


class Speaker:
    def __init__(
        self,
        voice: str = config.TTS_VOICE,
        speed: float = config.TTS_SPEED,
        tts_device: str = config.TTS_DEVICE,
        device: int | None = config.OUTPUT_DEVICE,
    ) -> None:
        self.voice = voice
        self.speed = speed
        self.tts_device = tts_device
        self.device = device
        self._stop = threading.Event()
        self.last_stats: SpeechStats | None = None

        lang_code = _LANG_CODE_BY_PREFIX.get(voice[:1], "a")
        # Loading costs a few seconds and downloads ~330 MB the first time, so
        # it happens once here rather than per utterance.
        self._pipeline = KPipeline(lang_code=lang_code, device=tts_device)

    # --- primitives -------------------------------------------------------

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Generate speech locally. Returns float32 mono at 24 kHz."""
        try:
            parts = []
            for result in self._pipeline(text, voice=self.voice, speed=self.speed):
                # Kokoro 0.9 yields a Result object; older builds yield a
                # (graphemes, phonemes, audio) tuple.
                audio = getattr(result, "audio", None)
                if audio is None and isinstance(result, (tuple, list)):
                    audio = result[-1]
                if audio is None:
                    continue
                if hasattr(audio, "detach"):  # torch tensor
                    audio = audio.detach().cpu().numpy()
                parts.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        except Exception as exc:  # noqa: BLE001 - surface whatever kokoro raised
            raise SpeechError(f"Kokoro synthesis failed: {exc}") from exc

        if not parts:
            raise SpeechError(f"Kokoro produced no audio for {text!r}")
        return np.concatenate(parts), KOKORO_SAMPLE_RATE

    def warmup(self) -> float:
        """Absorb the first-call cost so it doesn't land on the first reply."""
        start = time.perf_counter()
        try:
            self.synthesize("Ready.")
        except SpeechError:
            pass
        return time.perf_counter() - start

    def play(self, audio: np.ndarray, sample_rate: int) -> None:
        if self._stop.is_set():
            return
        sd.play(audio, sample_rate, device=self.device)
        sd.wait()

    def speak(self, text: str) -> None:
        """Synthesize and play one block of text, blocking until done."""
        cleaned = clean_for_speech(text)
        if not cleaned:
            return
        audio, sample_rate = self.synthesize(cleaned)
        self.play(audio, sample_rate)

    def stop(self) -> None:
        """Cut playback short (used on Ctrl-C)."""
        self._stop.set()
        sd.stop()

    # --- pipelined streaming ---------------------------------------------

    def stream(self) -> "SpeechSession":
        """Open a session that speaks sentences as they are fed in.

        Usage keeps token printing immediate:

            with speaker.stream() as session:
                for chunk in llm.chat_stream(text):
                    print(chunk, end="", flush=True)
                    session.feed(chunk)
        """
        return SpeechSession(self)


class SpeechSession:
    """One spoken reply, assembled and played while it is still being written.

    Two workers run behind the caller: one fetches audio for each completed
    sentence, the other plays them in order. Fetch and playback overlap, so
    only the first sentence pays the full network round trip.
    """

    def __init__(self, speaker: Speaker) -> None:
        self._speaker = speaker
        self._buffer = SentenceBuffer()
        self._sentence_q: queue.Queue = queue.Queue()
        # Bounded so a fast model can't queue up minutes of unplayed audio.
        self._audio_q: queue.Queue = queue.Queue(maxsize=4)
        self.errors: list[Exception] = []
        self.sentences: list[str] = []
        self._first_audio: float | None = None
        self._start = time.perf_counter()

        speaker._stop.clear()
        self._synth = threading.Thread(target=self._synth_worker, daemon=True)
        self._play = threading.Thread(target=self._play_worker, daemon=True)
        self._synth.start()
        self._play.start()

    def _synth_worker(self) -> None:
        while True:
            item = self._sentence_q.get()
            if item is _SENTINEL:
                self._audio_q.put(_SENTINEL)
                return
            if self._speaker._stop.is_set():
                continue  # drain without hitting the network
            try:
                self._audio_q.put(self._speaker.synthesize(item))
            except SpeechError as exc:
                self.errors.append(exc)

    def _play_worker(self) -> None:
        while True:
            item = self._audio_q.get()
            if item is _SENTINEL:
                return
            if self._speaker._stop.is_set():
                continue
            if self._first_audio is None:
                self._first_audio = time.perf_counter() - self._start
            audio, sample_rate = item
            self._speaker.play(audio, sample_rate)

    def feed(self, chunk: str) -> None:
        """Add streamed text; complete sentences are queued for speech."""
        for sentence in self._buffer.push(chunk):
            self.sentences.append(sentence)
            self._sentence_q.put(sentence)

    def close(self) -> SpeechStats:
        """Flush the tail, then wait for everything queued to finish playing."""
        tail = self._buffer.flush()
        if tail:
            self.sentences.append(tail)
            self._sentence_q.put(tail)
        self._sentence_q.put(_SENTINEL)
        self._synth.join()
        self._play.join()

        stats = SpeechStats(
            text=" ".join(self.sentences),
            sentences=len(self.sentences),
            time_to_first_audio=self._first_audio or 0.0,
            total_seconds=time.perf_counter() - self._start,
        )
        self._speaker.last_stats = stats
        return stats

    def __enter__(self) -> "SpeechSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

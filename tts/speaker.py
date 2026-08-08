"""Speech output via gTTS.

WARNING: gTTS is not local. Every reply is POSTed to Google's translate endpoint,
which returns MP3. It is here because it is trivial to set up and useful for
testing the end-to-end loop; swapping in Kokoro makes the pipeline fully offline
without changing this module's interface.

A gTTS call costs roughly 0.9 s of network round trip almost regardless of text
length, so `speak_stream` overlaps three things: the model still generating,
one sentence being fetched, and the previous sentence playing.
"""

from __future__ import annotations

import io
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import soundfile as sf
from gtts import gTTS
from gtts.tts import gTTSError

import config
from tts.text import SentenceBuffer, clean_for_speech

_SENTINEL = object()


class SpeechError(RuntimeError):
    """Synthesis failed -- almost always no network, or Google rate-limiting."""


@dataclass
class SpeechStats:
    text: str
    sentences: int
    time_to_first_audio: float
    total_seconds: float


class Speaker:
    def __init__(
        self,
        lang: str = config.TTS_LANG,
        tld: str = config.TTS_TLD,
        slow: bool = config.TTS_SLOW,
        device: int | None = config.OUTPUT_DEVICE,
    ) -> None:
        self.lang = lang
        self.tld = tld
        self.slow = slow
        self.device = device
        self._stop = threading.Event()
        self.last_stats: SpeechStats | None = None

    # --- primitives -------------------------------------------------------

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Fetch MP3 from Google and decode it to float32 samples."""
        buffer = io.BytesIO()
        try:
            gTTS(text=text, lang=self.lang, tld=self.tld, slow=self.slow).write_to_fp(buffer)
        except (gTTSError, OSError) as exc:
            raise SpeechError(f"gTTS synthesis failed: {exc}") from exc
        buffer.seek(0)
        # libsndfile decodes MP3 directly, so no ffmpeg or extra codec needed.
        audio, sample_rate = sf.read(buffer, dtype="float32")
        return audio, sample_rate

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

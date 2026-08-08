"""Push-to-talk microphone capture.

Hold the configured key to record; release to emit the utterance. The audio
stream stays open for the lifetime of the recorder and the callback simply gates
on a flag -- opening a PortAudio stream costs 100-300 ms, which would clip the
first syllable off every single utterance if we did it per key-press.

Output is float32 mono at 16 kHz, which is exactly what faster-whisper wants, so
the array goes straight to the model with no WAV file and no resampling.
"""

from __future__ import annotations

import queue
import threading
from typing import Iterator

import numpy as np
import sounddevice as sd
from pynput import keyboard

import config


def _resolve_key(name: str):
    """Turn a config key name into something we can compare against pynput events.

    Special keys ("space", "f9", "ctrl_r") map onto `keyboard.Key` members;
    anything else is treated as a literal character.
    """
    special = getattr(keyboard.Key, name, None)
    if special is not None:
        return special
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(
        f"PTT_KEY {name!r} is neither a pynput Key name nor a single character"
    )


class PushToTalkRecorder:
    """Yields one float32 mono array per press-and-hold of the PTT key."""

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        channels: int = config.CHANNELS,
        device: int | None = config.INPUT_DEVICE,
        ptt_key: str = config.PTT_KEY,
        min_seconds: float = config.MIN_RECORD_SECONDS,
        block_size: int = config.BLOCK_SIZE,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.device = device
        self.min_seconds = min_seconds
        self.block_size = block_size
        self._key = _resolve_key(ptt_key)
        self.key_name = ptt_key

        self._recording = False
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._utterances: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: sd.InputStream | None = None
        self._listener: keyboard.Listener | None = None

    # --- audio thread ----------------------------------------------------

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            # Overflows mean we dropped samples; worth seeing rather than hiding.
            print(f"[audio] {status}")
        with self._lock:
            if self._recording:
                # indata is a view over a reused PortAudio buffer -- it must be
                # copied or every chunk ends up holding the same final block.
                self._chunks.append(indata.copy())

    # --- keyboard thread -------------------------------------------------

    def _matches(self, key) -> bool:
        if isinstance(self._key, keyboard.KeyCode):
            return isinstance(key, keyboard.KeyCode) and key.char == self._key.char
        return key == self._key

    def _on_press(self, key) -> None:
        if not self._matches(key):
            return
        with self._lock:
            # Windows fires auto-repeat press events for a held key; only the
            # first one should start a recording.
            if self._recording:
                return
            self._chunks = []
            self._recording = True
        print("  recording... (release to transcribe)")

    def _on_release(self, key) -> None:
        if not self._matches(key):
            return
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            chunks, self._chunks = self._chunks, []

        if not chunks:
            return
        audio = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32)
        duration = len(audio) / self.sample_rate
        if duration < self.min_seconds:
            print(f"  too short ({duration:.2f}s), ignored")
            return
        self._utterances.put(audio)

    # --- lifecycle -------------------------------------------------------

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.block_size,
            device=self.device,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def utterances(self) -> Iterator[np.ndarray]:
        """Block until the next completed utterance is available, forever."""
        while True:
            yield self._utterances.get()

    def __enter__(self) -> "PushToTalkRecorder":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

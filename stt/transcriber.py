"""faster-whisper wrapper.

The CUDA DLL shim has to run before ctranslate2 is pulled in, so `cuda_dlls` is
imported first and deliberately kept above the faster_whisper import.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

import cuda_dlls

cuda_dlls.register()

from faster_whisper import WhisperModel  # noqa: E402  (must follow register())

import config  # noqa: E402


@dataclass
class Transcript:
    text: str
    language: str
    audio_seconds: float
    elapsed_seconds: float

    @property
    def realtime_factor(self) -> float:
        """Audio seconds processed per wall-clock second. Higher is better."""
        if self.elapsed_seconds <= 0:
            return float("inf")
        return self.audio_seconds / self.elapsed_seconds


class Transcriber:
    def __init__(
        self,
        model_name: str = config.WHISPER_MODEL,
        device: str = config.DEVICE,
        compute_type: str = config.COMPUTE_TYPE,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type

        config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Loading takes seconds, so it happens once at startup rather than per
        # utterance.
        self.model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            download_root=str(config.MODEL_CACHE_DIR),
        )

    def warmup(self) -> float:
        """Run one throwaway inference to absorb the first-call cost.

        Measured on this box: the first transcription costs ~9 s while CUDA
        autotunes kernels, then settles to ~0.35 s. Without this, that 9 s lands
        on the user's first real utterance and reads as a broken assistant.
        """
        start = time.perf_counter()
        silence = np.zeros(config.SAMPLE_RATE, dtype=np.float32)
        segments, _ = self.model.transcribe(
            silence, beam_size=config.BEAM_SIZE, language=config.LANGUAGE
        )
        # VAD is off here on purpose -- it would skip decoding on pure silence
        # and leave the kernels uncompiled, defeating the point.
        list(segments)
        return time.perf_counter() - start

    def transcribe(self, audio: np.ndarray) -> Transcript:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        audio_seconds = len(audio) / config.SAMPLE_RATE

        start = time.perf_counter()
        segments, info = self.model.transcribe(
            audio,
            beam_size=config.BEAM_SIZE,
            language=config.LANGUAGE,
            vad_filter=config.VAD_FILTER,
        )
        # `segments` is a lazy generator -- no decoding happens until it is
        # consumed, so it must be drained before the clock is stopped.
        text = "".join(segment.text for segment in segments).strip()
        elapsed = time.perf_counter() - start

        return Transcript(
            text=text,
            language=info.language,
            audio_seconds=audio_seconds,
            elapsed_seconds=elapsed,
        )

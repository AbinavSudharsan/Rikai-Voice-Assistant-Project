"""OpenAI's reference Whisper implementation (the `openai-whisper` package).

This is the stock PyTorch model rather than the CTranslate2 reimplementation.
Differences that actually matter here:

* No CUDA DLL shim needed -- torch ships and loads its own CUDA runtime, so the
  `cuda_dlls` dance that faster-whisper required is gone.
* No ffmpeg needed either, but only because we hand `transcribe()` a numpy array
  directly. `whisper.load_audio()` on a file path *does* shell out to ffmpeg.
* No distil models. Those are published in Hugging Face format and stock Whisper
  only loads its own `.pt` checkpoints, so the model choice changes -- see
  WHISPER_MODEL in config.py.
* No built-in VAD, which is why SILENCE_RMS_THRESHOLD exists below: stock Whisper
  is notorious for inventing text ("Thank you.", "Thanks for watching!") when fed
  near-silence.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import whisper

import config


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
        self.fp16 = compute_type == "float16" and device == "cuda"

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "config.DEVICE is 'cuda' but torch reports no CUDA device. "
                "Check nvidia-smi and that the CUDA build of torch is installed:\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cu130"
            )

        config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Loading takes seconds, so it happens once at startup rather than per
        # utterance.
        self.model = whisper.load_model(
            model_name, device=device, download_root=str(config.MODEL_CACHE_DIR)
        )

    def _decode_options(self) -> dict:
        return {
            "language": config.LANGUAGE,
            "fp16": self.fp16,
            # Greedy when beam_size is None; a beam is slower but steadier.
            "beam_size": config.BEAM_SIZE,
            # Stops the decoder feeding its own previous output back in, which
            # is what turns one hallucination into a repeating loop.
            "condition_on_previous_text": False,
        }

    def warmup(self) -> float:
        """Run one throwaway inference to absorb the first-call cost.

        The first CUDA inference pays for kernel autotuning and lazy module
        loading. Without this it lands on the user's first real utterance.
        """
        start = time.perf_counter()
        silence = np.zeros(config.SAMPLE_RATE, dtype=np.float32)
        self.model.transcribe(silence, **self._decode_options())
        return time.perf_counter() - start

    def transcribe(self, audio: np.ndarray) -> Transcript:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        audio_seconds = len(audio) / config.SAMPLE_RATE

        start = time.perf_counter()

        # Stock Whisper has no VAD filter, and confidently transcribes silence
        # into plausible-looking sentences. Gate on signal level first.
        rms = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
        if rms < config.SILENCE_RMS_THRESHOLD:
            return Transcript(
                text="",
                language=config.LANGUAGE or "",
                audio_seconds=audio_seconds,
                elapsed_seconds=time.perf_counter() - start,
            )

        result = self.model.transcribe(audio, **self._decode_options())
        elapsed = time.perf_counter() - start

        return Transcript(
            text=result["text"].strip(),
            language=result.get("language", config.LANGUAGE or ""),
            audio_seconds=audio_seconds,
            elapsed_seconds=elapsed,
        )

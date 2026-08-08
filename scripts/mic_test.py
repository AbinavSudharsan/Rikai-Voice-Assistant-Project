"""Record 5 seconds and report the level, to prove the mic works.

Worth running once before blaming the model for a bad transcript -- a muted or
wrong-device microphone looks exactly like a bad model from the transcript side.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
import soundfile as sf  # noqa: E402

import config  # noqa: E402

SECONDS = 5
OUT = Path(__file__).resolve().parent.parent / "mic_test.wav"

device = config.INPUT_DEVICE
name = sd.query_devices(device if device is not None else sd.default.device[0])["name"]
print(f"Recording {SECONDS}s from: {name}")
print("Say something...")

audio = sd.rec(
    int(SECONDS * config.SAMPLE_RATE),
    samplerate=config.SAMPLE_RATE,
    channels=config.CHANNELS,
    dtype="float32",
    device=device,
)
sd.wait()
audio = audio.reshape(-1)

peak = float(np.abs(audio).max())
rms = float(np.sqrt(np.mean(audio**2)))
sf.write(OUT, audio, config.SAMPLE_RATE)

print(f"\npeak {peak:.4f}   rms {rms:.4f}")
if peak < 0.01:
    print("! Essentially silent. Wrong device, muted, or no input permission.")
elif peak > 0.99:
    print("! Clipping. Turn the input gain down.")
else:
    print("Levels look usable.")
print(f"Wrote {OUT} -- play it back to confirm.")

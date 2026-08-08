"""Pre-flight check: run this before downloading any model.

Confirms the GPU path actually works and lists input devices. Exits non-zero if
CUDA is unavailable -- a silent CPU fallback is the failure mode worth catching
here, because it is slow but not obviously broken.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cuda_dlls  # noqa: E402

registered = cuda_dlls.register()

import ctranslate2  # noqa: E402
import sounddevice as sd  # noqa: E402

import config  # noqa: E402

ok = True

print(f"Python           : {sys.version.split()[0]}")
print(f"ctranslate2      : {ctranslate2.__version__}")

major, minor, *_ = (int(p) for p in ctranslate2.__version__.split("."))
if (major, minor) < (4, 6):
    print("  ! need >= 4.6.3 for CUDA 12.8 / Blackwell (sm_120) support")
    ok = False

print("CUDA DLL dirs    :")
for d in registered:
    print(f"  {d}")
if not registered:
    print("  (none found -- nvidia-cublas-cu12 / nvidia-cudnn-cu12 not installed?)")

count = ctranslate2.get_cuda_device_count()
print(f"CUDA devices     : {count}")
if count < 1:
    print("  ! CTranslate2 sees no CUDA device. It would fall back to CPU.")
    print("    Check: nvidia-smi works, and nvidia-cublas-cu12 is installed.")
    ok = False

print(f"Configured model : {config.WHISPER_MODEL} ({config.DEVICE}/{config.COMPUTE_TYPE})")
if config.DEVICE == "cuda" and "int8" in config.COMPUTE_TYPE:
    print("  ! INT8 is disabled on sm_120 (Blackwell). Use float16.")
    ok = False

print("\nInput devices:")
default_in = sd.default.device[0]
for i, dev in enumerate(sd.query_devices()):
    if dev["max_input_channels"] < 1:
        continue
    mark = " <- default" if i == default_in else ""
    print(f"  [{i:2d}] {dev['name']} ({dev['max_input_channels']}ch){mark}")
print(f"\nconfig.INPUT_DEVICE = {config.INPUT_DEVICE} (None = system default)")

print("\n" + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)

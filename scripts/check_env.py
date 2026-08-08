"""Pre-flight check: run this before downloading any model.

Confirms the GPU path actually works and lists input devices. Exits non-zero if
CUDA is unavailable -- a silent CPU fallback is the failure mode worth catching
here, because stock Whisper on CPU is slow enough to look broken.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sounddevice as sd
import torch
import whisper

import config

ok = True

print(f"Python           : {sys.version.split()[0]}")
print(f"torch            : {torch.__version__}")
print(f"whisper          : {whisper.__version__}")
print(f"CUDA available   : {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA build       : {torch.version.cuda}")
    print(f"GPU              : {torch.cuda.get_device_name(0)}")
    major, minor = torch.cuda.get_device_capability(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"compute capability: sm_{major}{minor}   VRAM: {total:.1f} GB")

    # Blackwell is sm_120. A torch built without sm_120 kernels will import
    # fine and then fail or crawl at the first real op, so prove it here.
    arch_list = torch.cuda.get_arch_list()
    print(f"torch arch list  : {' '.join(arch_list)}")
    if f"sm_{major}{minor}" not in arch_list:
        print(f"  ! torch has no sm_{major}{minor} kernels for this GPU.")
        print("    Install the CUDA 12.8+ build:")
        print("      pip install torch --index-url https://download.pytorch.org/whl/cu130")
        ok = False
    else:
        try:
            x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
            torch.matmul(x, x).cpu()
            print("fp16 matmul      : ok")
        except Exception as exc:  # noqa: BLE001 - want the reason, whatever it is
            print(f"  ! fp16 matmul failed: {exc}")
            ok = False
else:
    print("  ! torch reports no CUDA device -- it would run on CPU.")
    print("    Check nvidia-smi, and that torch is the CUDA build (not +cpu).")
    ok = False

print(f"\nConfigured model : {config.WHISPER_MODEL} ({config.DEVICE}/{config.COMPUTE_TYPE})")
if config.WHISPER_MODEL not in whisper.available_models():
    print(f"  ! not a stock Whisper checkpoint. Available:")
    print(f"    {', '.join(whisper.available_models())}")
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

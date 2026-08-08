"""Make the pip-installed CUDA runtime DLLs findable on Windows.

CTranslate2's Windows wheel links dynamically against cuBLAS (and optionally
cuDNN). We install those via the `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`
wheels, which unpack their DLLs into `site-packages/nvidia/<pkg>/bin`. That
directory is not on the DLL search path, so without this shim the import of
`ctranslate2` either dies with an opaque "DLL load failed" or -- worse --
succeeds and silently falls back to CPU.

`register()` must run *before* `ctranslate2` / `faster_whisper` is imported.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_registered = False


def register() -> list[Path]:
    """Add every `site-packages/nvidia/*/bin` to the DLL search path.

    Idempotent, and a no-op off Windows (Linux wheels use RPATH instead).
    Returns the directories that were registered, for diagnostics.
    """
    global _registered
    if _registered or sys.platform != "win32":
        return []

    added: list[Path] = []
    for entry in sys.path:
        nvidia_root = Path(entry) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for bin_dir in sorted(nvidia_root.glob("*/bin")):
            if not bin_dir.is_dir():
                continue
            os.add_dll_directory(str(bin_dir))
            # Some libraries resolve siblings via PATH rather than the
            # add_dll_directory list, so mirror it there too.
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
            added.append(bin_dir)

    _registered = True
    return added


if __name__ == "__main__":
    dirs = register()
    if dirs:
        print("Registered CUDA DLL directories:")
        for d in dirs:
            print(f"  {d}")
    else:
        print("No nvidia/*/bin directories found (or not on Windows).")

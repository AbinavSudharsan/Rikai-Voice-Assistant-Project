# Local Voice Assistant

A fully local voice assistant: **speech → Whisper → llama3.1 (Ollama) → Kokoro → speech**.
Nothing leaves the machine at runtime.

**Stages 1 and 2 are built** — speak, and llama3.1 replies in text. Stage 3 (spoken
output) is not yet wired up.

## Why the setup looks the way it does

Three constraints on this machine shaped the design:

- **Python 3.12, not 3.14.** `kokoro` 0.9.4 declares `requires_python = <3.13`
  (inherited from `misaki`), and `kokoro-onnx` caps at `<3.14`. The system Python
  3.14 install is untouched; the project runs out of its own 3.12 venv so Kokoro
  stays available for Stage 3.
- **float16, never int8.** The RTX 5050 is Blackwell (sm_120), and CTranslate2
  disables INT8 on sm_120. The usual `int8_float16` speed trick will error or
  silently drop to CPU here.
- **8 GB VRAM shared with the LLM.** Measured on this box: llama3.1 at 8192 context
  holds 5634 MiB, `distil-large-v3` float16 adds ~2071 MiB, total **7705 of 8151 MiB**
  with both resident. It fits, with ~450 MiB to spare — see Measured performance.

`gTTS` is deliberately not used — it is a Google cloud endpoint, not local TTS.

## Setup

Already done, but to reproduce from scratch:

```powershell
winget install -e --id Python.Python.3.12
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No system ffmpeg needed — `faster-whisper` pulls PyAV, which bundles its own decoders.

## Usage

```powershell
# Pre-flight: confirms CUDA is really available and lists mic device indices.
.venv\Scripts\python.exe scripts\check_env.py

# Confirm the microphone works and isn't muted.
.venv\Scripts\python.exe scripts\mic_test.py

# Push-to-talk transcription loop.
.venv\Scripts\python.exe main.py
```

In `main.py`, **hold space** to record, release to send. Say **"reset"** to clear
the conversation. Ctrl-C to quit.

The assistant remembers the last 8 exchanges (`MAX_HISTORY_TURNS`), so follow-up
questions with "it" or "there" work.

### Why the system prompt is so insistent about formatting

llama3.1's instinct is to answer "give me three tips" with a markdown bullet list.
Read aloud by a speech synthesizer in Stage 3, that becomes "asterisk asterisk tip
one asterisk asterisk" — unusable. `SYSTEM_PROMPT` in `config.py` forces plain
spoken prose instead. If you swap models, re-check that behaviour; it is the first
thing to break.

The key hook is global, so held keys also reach whatever window has focus — if
that gets annoying, set `PTT_KEY` in `config.py` to something inert like `"f9"`.

## Measured performance

RTX 5050 Laptop, `distil-large-v3` at float16, 7.5 s test utterance:

| | |
|---|---|
| Model load (cached) | ~4 s |
| Warmup | ~1 s |
| Transcription, warm | **0.34 s → 22x realtime** |
| llama3.1 first word, warm | **0.31 s** |
| llama3.1 generation | ~52-62 tok/s |
| VRAM, Whisper alone | 2071 MiB |
| VRAM, llama3.1 @ 4096 ctx | ~5400 MiB (vs ~5800 at the 8192 default) |
| VRAM, both resident | ~7.4 / 8.15 GB |

End to end, a short spoken question gets its first word of reply back in well under
a second once both models are warm.

**Run only one instance at a time.** Two copies of `main.py` means two copies of
Whisper, which overruns the 8 GB card and makes Ollama evict and reload llama3.1 —
first-token latency jumps from 0.3 s to ~3.5 s. `NUM_CTX = 4096` was chosen over
the 8192 default to buy back ~400 MiB of headroom. If you still run out, drop
`WHISPER_MODEL` to `small.en` (~0.6 GB) or set `KEEP_ALIVE = "0"` so Ollama frees
VRAM between turns (at the cost of a reload each turn).

The first transcription in a process costs noticeably more than later ones while
CUDA autotunes kernels — `Transcriber.warmup()` absorbs that at startup so it
doesn't land on your first spoken sentence.

## Layout

| Path | Role |
|---|---|
| `config.py` | every tunable — model, device, mic index, PTT key |
| `cuda_dlls.py` | puts `site-packages/nvidia/*/bin` on the DLL search path |
| `audio/capture.py` | push-to-talk capture → float32 mono @ 16 kHz |
| `stt/transcriber.py` | faster-whisper wrapper, returns text + timings |
| `llm/ollama_client.py` | streaming chat with llama3.1, conversation memory |
| `scripts/check_env.py` | GPU / CTranslate2 / device pre-flight |
| `scripts/mic_test.py` | 5 s recording with level report |
| `main.py` | Stage-1 loop |

Model weights land in `models/` (gitignored) rather than `~/.cache/huggingface`.

## Troubleshooting

**Transcription takes seconds instead of milliseconds** — you're on CPU. Run
`check_env.py`; if CUDA devices is 0, the `nvidia-cublas-cu12` DLLs aren't being
found. Check `nvidia-smi` shows ~1.5 GB held by python during a transcription.

**`DLL load failed` importing ctranslate2** — `cuda_dlls.register()` didn't run
before the import. It must stay above the `faster_whisper` import in
`stt/transcriber.py`.

**Wrong microphone** — `check_env.py` lists indices; pin `INPUT_DEVICE` in
`config.py` rather than trusting the system default.

**Empty or hallucinated transcripts on silence** — expected; `VAD_FILTER = True`
already suppresses most of it.

**"Cannot reach Ollama"** — the Ollama service isn't running. `ollama ps` should
respond; if not, start Ollama and retry.

**First reply of a session takes ~6 s** — that's Ollama loading llama3.1 into VRAM.
Subsequent replies are ~0.3 s while `KEEP_ALIVE` holds it there.

## Next stages

- **Stage 3** — `tts/speaker.py` with Kokoro-82M. It's ~0.3 GB and runs near
  realtime on CPU, so keep it off the GPU and leave VRAM to Whisper + llama.
  Needs torch from the cu128 index (Blackwell), or the CPU build.
  Piper 1.6.0 is the fallback if Kokoro fights back.
- **Later** — swap push-to-talk for Silero VAD; stream LLM output sentence-by-sentence
  into TTS so speech starts before generation finishes.

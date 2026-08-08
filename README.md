# Local Voice Assistant

A fully local voice assistant: **speech → Whisper → llama3.1 (Ollama) → Kokoro → speech**.
Nothing leaves the machine at runtime.

**All three stages are built** — speak, and the assistant answers out loud.

> ⚠️ **On the `gTTS` branch the loop is not fully local.** gTTS sends the assistant's
> reply text to Google's servers to be synthesized. Whisper and llama3.1 still run
> entirely on this machine. This branch exists to test the pipeline end to end;
> Kokoro is the offline replacement and drops into the same `Speaker` interface.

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

# TTS is installed separately -- see below for why.
.venv\Scripts\python.exe -m pip install --no-deps -r requirements-gtts.txt
.venv\Scripts\python.exe -m pip install "requests>=2.27"
```

No system ffmpeg needed — `faster-whisper` pulls PyAV, and gTTS's MP3 output is
decoded by `soundfile` (libsndfile handles MPEG natively).

### Why gTTS needs `--no-deps`

gTTS pins `click<8.2`; huggingface-hub (via faster-whisper) needs `click>=8.4.2`.
Put gTTS in `requirements.txt` and pip refuses to resolve the file at all. The pin
only exists for the `gtts-cli` command-line tool, which this project never uses —
the Python API needs nothing but `requests`. Hence the separate file and
`--no-deps`. **`pip check` will keep reporting this conflict; that is expected.**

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

### Why speech is pipelined

A gTTS call costs a network round trip. Waiting for llama to finish writing, then
synthesizing the whole reply, put first audio at **~8.5 s**. Instead, `tts/text.py`
watches the token stream and emits each sentence the moment it is complete;
`SpeechSession` runs a fetch thread and a playback thread so sentence two is
downloading while sentence one is still being spoken. First audio drops to **~1.8 s**.

`MIN_SENTENCE_CHARS = 25` stops it burning a whole round trip on "Yes." — short
fragments ride along with the next sentence. Set `TTS_STREAM_SENTENCES = False`
in `config.py` to compare against the simple one-shot approach.

The splitter deliberately does *not* break on decimals ("2.1 million") or single-letter
initials ("J. Smith").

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
| **First audio out of the speakers** | **~1.8 s** (pipelined) vs ~8.5 s (naive) |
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
| `tts/text.py` | splits the token stream into speakable sentences, strips markdown |
| `tts/speaker.py` | gTTS synthesis + playback, pipelined across two threads |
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

**No sound, no error** — check the output device. `OUTPUT_DEVICE` in `config.py`
is `None` (system default); `scripts/check_env.py` lists devices.

**"gTTS synthesis failed"** — no internet, or Google is rate-limiting. gTTS is an
unofficial endpoint with no stability guarantee; a burst of short replies can trip
it. Failures are reported per sentence and don't kill the loop.

## Next steps

- **Make it local again** — replace gTTS with Kokoro-82M in `tts/speaker.py`.
  Only `synthesize()` needs to change; the sentence pipeline and playback stay as
  they are. Kokoro is ~0.3 GB and runs near realtime on CPU, so keep it off the GPU
  and leave VRAM to Whisper + llama. Needs torch (cu128 index for Blackwell, or the
  CPU build). Piper 1.6.0 is the fallback.
  Kokoro will also *remove* the per-sentence network latency that pipelining exists
  to hide — expect first audio well under a second.
- **Barge-in** — let a new key-press cut off speech mid-reply. `Speaker.stop()` is
  already there; it just needs wiring to the recorder.
- **Hands-free** — swap push-to-talk for Silero VAD.

## Changing the voice

`TTS_TLD` in `config.py` picks the accent: `com` US, `co.uk` British, `com.au`
Australian, `co.in` Indian. `TTS_SLOW = True` speaks more slowly.

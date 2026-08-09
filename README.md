# Local Voice Assistant

A fully local voice assistant: **speech → Whisper → llama3.1 (Ollama) → Kokoro → speech**.
Nothing leaves the machine at runtime.

**All three stages are built** — speak, and the assistant answers out loud.

**This branch is the finished thing: every stage runs locally.** Verified by
blocking all outbound sockets and running a full turn — Whisper, llama3.1 and
Kokoro all worked, with **zero** connection attempts.

## Branches

| Branch | STT | TTS | Fully local? |
|---|---|---|---|
| `master` | faster-whisper | none | — |
| `gTTS` | faster-whisper | gTTS | no (TTS is cloud) |
| `stock-whisper` | openai-whisper | gTTS | no (TTS is cloud) |
| **`kokoro`** | openai-whisper | **Kokoro-82M** | **yes** |

## Why the setup looks the way it does

- **Python 3.12, not 3.14.** `kokoro` 0.9.4 declares `requires_python = <3.13`
  (inherited from `misaki`), and `kokoro-onnx` caps at `<3.14`. This constraint is
  the reason the project was built on 3.12 from day one, before any TTS existed —
  on 3.14 this branch would have been impossible without starting over. The
  system 3.14 install is untouched.
- **torch from the CUDA index, never PyPI.** The PyPI Windows wheel is CPU-only,
  and this GPU is Blackwell (sm_120) which needs a CUDA 12.8+ build. We use cu130,
  because cu128 stops at torch 2.9.1 for Python 3.12 while cu130 reaches 2.13.0.
- **numpy is pinned below 2.5.** `numba`, a whisper dependency, requires
  `numpy<2.5`. Pinning it in `requirements.txt` makes that explicit instead of
  letting pip silently downgrade it.
- **8 GB VRAM shared with the LLM.** llama3.1 holds ~5.3 GB, leaving under 3 GB
  for Whisper. This is what constrains the model choice — see below.

## Setup

Already done, but to reproduce from scratch:

```powershell
winget install -e --id Python.Python.3.12
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv

# torch FIRST, and from the CUDA index -- see below.
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No system ffmpeg needed. Stock Whisper only shells out to ffmpeg from
`whisper.load_audio()` on a file path, and we hand it numpy arrays straight from
the microphone. No system espeak-ng either — `espeakng-loader` bundles the
binaries as a wheel, which is normally the awkward part of Kokoro on Windows.

The **first run downloads** Whisper `small.en` (~460 MB), Kokoro-82M (~330 MB) and
spaCy's `en_core_web_sm` (~13 MB, fetched at runtime by misaki, which is easy to
miss). After that the loop needs no network at all.

### torch must come from the CUDA index, and must come first

The `torch` wheel on PyPI is **CPU-only on Windows**. If you let it arrive as a
dependency of `openai-whisper`, everything installs cleanly and then runs on the
CPU — slow, but not obviously broken. Install it explicitly from the CUDA index
before anything else.

Use **cu130**, not cu128: this GPU is Blackwell (`sm_120`) so it needs CUDA 12.8+,
and while both qualify, cu128 stops at torch 2.9.1 for Python 3.12 whereas cu130
reaches 2.13.0. Verify with `scripts\check_env.py`, which checks that `sm_120`
appears in `torch.cuda.get_arch_list()` — if it doesn't, torch will fall back to
JIT-compiling from PTX or fail outright.

### Staying offline after the first run

Even with everything cached, `huggingface_hub` revalidates against the CDN at
startup — measured at 12 outbound connections per run. The loop still works
without a network, but it isn't silent about it. `HF_OFFLINE_WHEN_CACHED = True`
in `config.py` flips the hub to offline once Kokoro's weights are on disk, so
normal runs make **zero** outbound connections while the first run can still
download. `FORCE_OFFLINE = True` makes it unconditional — a missing model then
becomes an error rather than a download.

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

### Changing the voice

`TTS_VOICE` in `config.py`. The first letter picks the accent pack:

| Prefix | | Examples |
|---|---|---|
| `af_` / `am_` | American female / male | `af_heart`, `af_bella`, `am_michael`, `am_puck` |
| `bf_` / `bm_` | British female / male | `bf_emma`, `bf_isabella`, `bm_george`, `bm_lewis` |

These are genuinely distinct voices — unlike gTTS, where `co.uk` returned
byte-identical audio to `com` and the British accent was not actually available.

`TTS_SPEED` defaults to 1.0; outside roughly 0.8–1.3 it starts to sound artificial.

### Stock Whisper hallucinates on silence

faster-whisper had `vad_filter=True`, which trimmed silence before decoding. Stock
Whisper has no VAD and will confidently invent text from an empty clip. Measured
here on two seconds of digital silence:

```
without the gate -> 'You'
with the gate    -> ''
```

`SILENCE_RMS_THRESHOLD = 0.005` in `config.py` drops utterances below that signal
level before they ever reach the model. Reference points on this microphone:
silence ≈ 0.0004, room tone ≈ 0.0008, normal speech ≈ 0.02–0.1. If real speech is
being swallowed, lower it; if you get phantom replies, raise it.

`condition_on_previous_text=False` is also set, which stops the decoder feeding its
own output back in — that is what turns a single hallucination into a repeating loop.

### Why speech is pipelined

`tts/text.py` watches the token stream and emits each sentence the moment it is
complete; `SpeechSession` runs a synthesis thread and a playback thread, so
sentence two is being generated while sentence one is still being spoken.

This architecture was built for gTTS, where each call cost a ~0.9 s network round
trip and the payoff was large (first audio 8.5 s → 1.8 s). Kokoro is far faster, so
the win is smaller — but it still matters on long replies, because synthesis time
scales with audio length and playback would otherwise stall between sentences.

`MIN_SENTENCE_CHARS = 25` merges very short fragments into the next sentence; a
one-word utterance gives Kokoro no prosodic context and comes out clipped. Set
`TTS_STREAM_SENTENCES = False` to compare against the simple one-shot approach.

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

RTX 5050 Laptop, `small.en` at float16, same 7.51 s test utterance used on the
other branches — so these numbers are directly comparable:

| | this branch (`small.en`) | `gTTS` branch (`distil-large-v3`) |
|---|---|---|
| Transcription, warm | 0.79 s → **9.5x realtime** | 0.34 s → 22.2x realtime |
| Word error rate | 0.0% | 0.0% |
| VRAM, Whisper alone | **1676 MiB** | 2071 MiB |
| Warmup | 1.7 s | 1.0 s |

**Stock Whisper is ~2.3x slower** for the same clean audio. That is the whole
reason faster-whisper exists — CTranslate2 beats stock PyTorch inference. In
exchange, `small.en` uses ~400 MiB less VRAM.

**Do not read 0.0% WER as "equally accurate."** The test clip is synthesized speech:
clean, unaccented, no background noise. It does not separate these models. On real
microphone audio, `distil-large-v3` is close to `large-v3` while `small.en` is
several tiers below it — expect more errors on names, accents, and noisy rooms.

### Kokoro: CPU vs GPU

| | CPU | CUDA |
|---|---|---|
| Synthesis of a 6.95 s sentence | 2.53 s → 2.7x realtime | **0.17 s → 41.8x realtime** |
| VRAM, standalone | 0 | 735 MiB |
| VRAM, with Whisper already loaded | 0 | **~80-330 MiB** |

`TTS_DEVICE` defaults to `cuda`. The GPU is 15x faster, and the marginal cost is
far below the 735 MiB standalone figure suggests — most of that is the CUDA
context, which Whisper has already paid for. CPU at 2.7x realtime means a ~2.5 s
stall before each sentence, which is clearly audible.

### The whole pipeline

| | |
|---|---|
| Whisper (`small.en`) | 0.6-0.8 s |
| llama3.1 first word | 0.30 s |
| Kokoro first audio | ~0.7 s after llama starts |
| **End of speech → first sound** | **~1.7 s** |
| VRAM, llama3.1 @ 4096 ctx | ~5120 MiB |
| VRAM, + Whisper | 6795 MiB |
| **VRAM, all three resident** | **6875 MiB, peaking ~7123 / 8151** |

For comparison, the same turn on the gTTS branch took ~5.4 s to first sound.
Dropping the network round trip is most of the gain.

**The first turn of a session is slower** (~2.5 s to llama's first word instead of
0.3 s). Ollama re-warms once Whisper and Kokoro claim VRAM. `main.py` absorbs this
by loading Whisper and Kokoro *first*, then calling `llm.warmup()` last — warming
llama before the others load would just be undone.

Run one `main.py` at a time; two copies will not fit on 8 GB.

The first transcription in a process costs more than later ones while CUDA
autotunes kernels — `Transcriber.warmup()` absorbs that at startup.

## Layout

| Path | Role |
|---|---|
| `config.py` | every tunable — model, device, mic index, PTT key |
| `audio/capture.py` | push-to-talk capture → float32 mono @ 16 kHz |
| `stt/transcriber.py` | **openai-whisper** wrapper, returns text + timings |
| `llm/ollama_client.py` | streaming chat with llama3.1, conversation memory |
| `tts/text.py` | splits the token stream into speakable sentences, strips markdown |
| `tts/speaker.py` | **Kokoro** synthesis + playback, pipelined across two threads |
| `scripts/check_env.py` | torch / CUDA / sm_120 / device pre-flight |
| `scripts/mic_test.py` | 5 s recording with level report |
| `main.py` | the full loop |

Both engine swaps stayed local because the interfaces held. Replacing
faster-whisper with openai-whisper touched only `stt/transcriber.py` and
`config.py`; replacing gTTS with Kokoro touched only `Speaker.__init__` and
`Speaker.synthesize()`. `SpeechSession`, the sentence splitter, capture, and the
main loop were never rewritten.

There is no `cuda_dlls.py` here. It existed to put `site-packages/nvidia/*/bin` on
the Windows DLL search path for CTranslate2; torch bundles and loads its own CUDA
runtime, so it is deleted along with the `nvidia-*-cu12` wheels.

Model weights land in `models/` (gitignored).

## Troubleshooting

**Transcription takes many seconds** — you're on CPU, almost certainly because pip
installed the CPU-only PyPI torch wheel. Check:

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

A version with no `+cuXXX` suffix is the CPU build. Reinstall from the CUDA index.
`check_env.py` also verifies `sm_120` is in torch's arch list — a torch without
Blackwell kernels imports fine and then crawls.

**`SHA256 checksum does not match; re-downloading`** — a previous download was
interrupted and left a partial `.pt` in `models/`. Stock Whisper does not resume;
it refetches the whole checkpoint. Let it finish.

**Wrong microphone** — `check_env.py` lists indices; pin `INPUT_DEVICE` in
`config.py` rather than trusting the system default.

**Phantom replies to silence** — raise `SILENCE_RMS_THRESHOLD`. Stock Whisper has
no VAD; see the section above.

**"Cannot reach Ollama"** — the Ollama service isn't running. `ollama ps` should
respond; if not, start Ollama and retry.

**First reply of a session is slow** — Ollama loads llama3.1 into VRAM, then
re-warms after Whisper and Kokoro claim theirs. `main.py` absorbs both by loading
the GPU models first and warming llama last.

**No sound, no error** — check the output device. `OUTPUT_DEVICE` in `config.py`
is `None` (system default); `scripts/check_env.py` lists devices.

**"Kokoro synthesis failed"** — usually a missing `en_core_web_sm`, which misaki
downloads at runtime on first use. If `FORCE_OFFLINE = True` was set before that
first run, it can't fetch it; run once with it off.

**CUDA out of memory** — all three models together peak near 7.1 of 8.15 GB, so
there is little slack. Set `TTS_DEVICE = "cpu"` to free ~330 MiB, or
`WHISPER_MODEL = "base.en"`, or `KEEP_ALIVE = "0"` so Ollama releases llama3.1
between turns.

## Next steps

- **Try a bigger Whisper** — `medium.en` or `turbo` would be more accurate than
  `small.en`, but neither was measured, and headroom is now tighter with Kokoro
  resident. `WHISPER_MODEL` in `config.py` is the only change needed.
- **Barge-in** — let a new key-press cut off speech mid-reply. `Speaker.stop()` is
  already there; it just needs wiring to the recorder.
- **Hands-free** — swap push-to-talk for Silero VAD.

## Changing the voice

`TTS_TLD` in `config.py` picks the accent: `com` US, `co.uk` British, `com.au`
Australian, `co.in` Indian. `TTS_SLOW = True` speaks more slowly.

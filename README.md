# Local Voice Assistant

A fully local voice assistant: **speech → Whisper → llama3.1 (Ollama) → Kokoro → speech**.
Nothing leaves the machine at runtime.

**All three stages are built** — speak, and the assistant answers out loud.

> ⚠️ **This is the `stock-whisper` branch**, which swaps faster-whisper for
> OpenAI's reference `openai-whisper` package. It also inherits gTTS from the
> `gTTS` branch, so **the loop is not fully local**: reply text is sent to Google
> to be synthesized. Whisper and llama3.1 still run entirely on this machine.

## Branches

| Branch | STT | TTS | Fully local? |
|---|---|---|---|
| `master` | faster-whisper | none | — |
| `gTTS` | faster-whisper | gTTS | no (TTS is cloud) |
| `stock-whisper` | **openai-whisper** | gTTS | no (TTS is cloud) |

## Why the setup looks the way it does

- **Python 3.12, not 3.14.** `kokoro` 0.9.4 declares `requires_python = <3.13`
  (inherited from `misaki`), and `kokoro-onnx` caps at `<3.14`. The system Python
  3.14 install is untouched; the project runs out of its own 3.12 venv so Kokoro
  stays available later.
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
.venv\Scripts\python.exe -m pip install -r requirements-gtts.txt
```

No system ffmpeg needed. Stock Whisper only shells out to ffmpeg from
`whisper.load_audio()` on a file path, and we hand it numpy arrays straight from
the microphone. gTTS's MP3 is decoded by `soundfile` (libsndfile handles MPEG).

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

### gTTS installs normally on this branch

On the `gTTS` branch, gTTS had to be installed with `--no-deps` because it pins
`click<8.2` while huggingface-hub required `click>=8.4.2`. Dropping faster-whisper
took huggingface-hub with it, so nothing needs the newer click any more.
`pip check` reports **no broken requirements** here.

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

Full pipeline, both models resident:

| | |
|---|---|
| VRAM, llama3.1 @ 4096 ctx | ~5120 MiB |
| **VRAM, both resident** | **6795 / 8151 MiB** (~1.3 GB spare) |
| llama3.1 generation | ~52-62 tok/s |

The smaller Whisper leaves noticeably more headroom than the faster-whisper branch
(~1.3 GB vs ~450 MiB), so the two-instance thrashing that branch warned about is
less likely here. Still run one `main.py` at a time.

A one-sentence reply gets no benefit from sentence pipelining — there is no second
sentence to overlap with, so first audio is just LLM generation plus one gTTS round
trip (~4-5 s). Multi-sentence replies are where the pipeline pays off.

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
| `tts/speaker.py` | gTTS synthesis + playback, pipelined across two threads |
| `scripts/check_env.py` | torch / CUDA / sm_120 / device pre-flight |
| `scripts/mic_test.py` | 5 s recording with level report |
| `main.py` | the full loop |

`main.py` is unchanged from the `gTTS` branch — `Transcriber`, `warmup()`,
`transcribe()` and the `Transcript` fields all kept the same shape, so swapping the
STT engine touched only `stt/transcriber.py` and `config.py`.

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

**First reply of a session takes ~6 s** — that's Ollama loading llama3.1 into VRAM.
Subsequent replies are ~0.3 s while `KEEP_ALIVE` holds it there.

**No sound, no error** — check the output device. `OUTPUT_DEVICE` in `config.py`
is `None` (system default); `scripts/check_env.py` lists devices.

**"gTTS synthesis failed"** — no internet, or Google is rate-limiting. gTTS is an
unofficial endpoint with no stability guarantee; a burst of short replies can trip
it. Failures are reported per sentence and don't kill the loop.

## Next steps

- **Try a bigger Whisper** — `medium.en` or `turbo` would be more accurate than
  `small.en`, but neither was measured; check VRAM against llama3.1's ~5.1 GB first.
  `WHISPER_MODEL` in `config.py` is the only change needed.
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

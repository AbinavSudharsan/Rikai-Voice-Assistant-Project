"""Central tunables for the voice assistant.

Everything you'd realistically want to change while tuning lives here, so the
rest of the code stays free of magic numbers.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# --- Speech-to-text -------------------------------------------------------

# Stock OpenAI Whisper checkpoint name. Downloads on first use into MODEL_CACHE_DIR.
#
# There are no distil models here -- those ship in Hugging Face format and stock
# Whisper only loads its own .pt checkpoints. The lineup is:
#   tiny(.en) base(.en) small(.en) medium(.en) large-v1 large-v2 large-v3 turbo
#
# See the measured VRAM table in the README before changing this: llama3.1
# already occupies ~5.3 GB of the 8 GB card.
WHISPER_MODEL = "small.en"

DEVICE = "cuda"

# "float16" or "float32". Unlike the faster-whisper branch there is no int8
# option, and no Blackwell/sm_120 caveat -- this is plain PyTorch autocast, so
# fp16 works normally on this card.
COMPUTE_TYPE = "float16"

# Whisper is trained on 30 s windows of 16 kHz mono audio. Feeding it exactly
# that means no resampling anywhere in the pipeline.
SAMPLE_RATE = 16000
CHANNELS = 1

# None = greedy decoding (fastest). An integer runs beam search: better on hard
# audio, meaningfully slower on stock Whisper.
BEAM_SIZE = 5
# Pinning the language skips the detection pass. Set to None to auto-detect if
# you want multilingual input -- but ".en" models only accept "en" or None.
LANGUAGE = "en"

# Stock Whisper has no VAD, and hallucinates confident sentences from silence --
# "Thank you." and "Thanks for watching!" are the classic ones. Utterances whose
# RMS falls below this are dropped without ever reaching the model.
# Reference points measured on this mic: silence ~0.0004, normal speech ~0.02-0.1.
SILENCE_RMS_THRESHOLD = 0.005

# Keep model weights inside the project instead of ~/.cache.
MODEL_CACHE_DIR = PROJECT_ROOT / "models"

# --- Staying offline ------------------------------------------------------

# Once Kokoro's weights are cached, stop huggingface_hub revalidating them
# against the CDN on every startup. Verified: with this on, a full turn makes
# zero outbound connections; with it off, twelve. Left as "when cached" so the
# very first run can still download.
HF_OFFLINE_WHEN_CACHED = True

# Hard offline: never reach the network even if weights are missing. Turn this
# on to prove the loop is self-contained; a missing model becomes an error
# instead of a download.
FORCE_OFFLINE = False

# --- Language model -------------------------------------------------------

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1"

# The reply is going to be spoken aloud in Stage 3, so the prompt has to fight
# llama3.1's default habit of emitting markdown -- bullet lists and **bold**
# sound like gibberish coming out of a TTS engine.
SYSTEM_PROMPT = """You are a helpful voice assistant. Your replies are read aloud by a speech synthesizer, so they must sound like natural speech.

Rules:
- Reply in plain spoken prose. Never use markdown, bullet points, numbered lists, asterisks, headers, emoji, or code blocks.
- Keep replies to one to three sentences unless the user explicitly asks for detail.
- Write things the way a person would say them out loud: "twenty percent" not "20%", "doctor Smith" not "Dr. Smith".
- If you don't know something, say so briefly instead of guessing at length."""

# 4096 is ample for short spoken exchanges and leaves more VRAM headroom than
# the 8192 default -- which matters, because Whisper and llama3.1 together only
# just fit on this 8 GB card.
NUM_CTX = 4096

# Cap the reply so a rambling answer can't hold the conversation hostage.
MAX_TOKENS = 300

TEMPERATURE = 0.7

# How long Ollama keeps the model in VRAM after a request. Keeping it resident
# avoids a ~5 s reload on every turn; set to "0" to free VRAM between turns if
# you need the memory for something else.
KEEP_ALIVE = "10m"

# Number of past exchanges (user + assistant pairs) to keep in context.
MAX_HISTORY_TURNS = 8

# --- Text-to-speech -------------------------------------------------------

# Kokoro-82M, running locally. Nothing leaves the machine.
TTS_ENGINE = "kokoro"
TTS_ENABLED = True

# The first letter picks the accent and must match the pipeline language pack:
#   af_* / am_*  American female / male
#   bf_* / bm_*  British  female / male
# Voices: af_heart af_bella af_nicole af_sarah af_sky am_michael am_adam am_puck
#         bf_emma bf_isabella bf_alice bm_george bm_lewis bm_daniel bm_fable
TTS_VOICE = "bm_george"

# 1.0 is natural. Below ~0.8 or above ~1.3 starts to sound artificial.
TTS_SPEED = 1.0

# Where Kokoro runs. Measured on this box: CPU manages 2.7x realtime (2.5 s to
# speak a 7 s sentence -- an audible stall), CUDA manages 41.8x (0.17 s).
# The GPU cost is smaller than it looks: standalone Kokoro takes ~735 MiB, but
# most of that is the CUDA context, which Whisper has already paid for. With
# Whisper loaded first, Kokoro adds only ~80-330 MiB. All three models together
# peak at ~7.1 of 8.15 GB. Switch to "cpu" if you need that back.
TTS_DEVICE = "cuda"

# None = system default output.
OUTPUT_DEVICE: int | None = None

# Speak sentence-by-sentence as the model writes, rather than waiting for the
# whole reply, so playback starts before generation finishes.
TTS_STREAM_SENTENCES = True

# Merge very short fragments into the next sentence -- one-word utterances give
# the model no prosodic context and come out clipped.
MIN_SENTENCE_CHARS = 25

# Safety valve: if the model writes this many characters with no sentence-ending
# punctuation, speak what we have rather than waiting forever.
MAX_SENTENCE_CHARS = 240

# --- Audio capture --------------------------------------------------------

# None = system default input. Run scripts/check_env.py to list device indices,
# then pin this to the Logi USB Headset so a display/webcam mic can't hijack it.
INPUT_DEVICE: int | None = None

# Hold this key to record. Any pynput Key name ("space", "ctrl_r", "f9", ...).
PTT_KEY = "space"

# Anything shorter than this is treated as an accidental tap and discarded.
MIN_RECORD_SECONDS = 0.3

# Capture callback granularity. 30 ms is small enough to feel responsive and
# large enough to avoid callback overhead.
BLOCK_SIZE = 480

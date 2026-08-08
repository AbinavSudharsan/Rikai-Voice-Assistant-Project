"""Central tunables for the voice assistant.

Everything you'd realistically want to change while tuning lives here, so the
rest of the code stays free of magic numbers.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# --- Speech-to-text -------------------------------------------------------

# Built-in faster-whisper shorthand; resolves to Systran/faster-distil-whisper-large-v3
# on Hugging Face and downloads on first use (~1.5 GB).
#   "distil-large-v3.5" -> newer, slightly better, also a built-in shorthand
#   "small.en"          -> ~0.6 GB if you need more VRAM headroom
#   "large-v3"          -> best accuracy, ~3.1 GB, will not co-reside with llama3.1
WHISPER_MODEL = "distil-large-v3"

DEVICE = "cuda"

# NOTE: must stay float16 on this machine. The RTX 5050 is Blackwell (sm_120),
# and CTranslate2 disables INT8 on sm_120 (upstream PR #1937), so the usual
# "int8_float16" speed trick will error out or fall back to CPU.
COMPUTE_TYPE = "float16"

# Whisper is trained on 30 s windows of 16 kHz mono audio. Feeding it exactly
# that means no resampling anywhere in the pipeline.
SAMPLE_RATE = 16000
CHANNELS = 1

BEAM_SIZE = 5
# Pinning the language skips ~200 ms of detection per utterance. Set to None to
# auto-detect if you want multilingual input.
LANGUAGE = "en"
# Trims leading/trailing silence before decoding, which cuts hallucinated text
# on near-empty clips.
VAD_FILTER = True

# Keep model weights inside the project instead of ~/.cache/huggingface.
MODEL_CACHE_DIR = PROJECT_ROOT / "models"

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

# NOTE: gTTS is NOT local -- it POSTs the assistant's reply text to Google's
# translate endpoint and streams back MP3. It is wired in here for testing
# convenience; Kokoro is the local replacement. Anything the assistant says
# leaves the machine while this is enabled.
TTS_ENGINE = "gtts"
TTS_ENABLED = True

TTS_LANG = "en"
# Accent, via Google domain: "com" US, "co.uk" British, "com.au" Australian,
# "ca" Canadian, "co.in" Indian.
TTS_TLD = "com"
TTS_SLOW = False

# None = system default output.
OUTPUT_DEVICE: int | None = None

# Speak sentence-by-sentence as the model writes, rather than waiting for the
# whole reply. Each gTTS call costs ~0.9 s of network round trip almost
# regardless of length, so this is what keeps time-to-first-audio low.
TTS_STREAM_SENTENCES = True

# Don't fire a whole network round trip for "Yes." -- accumulate short
# fragments until there is enough text to be worth a call.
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

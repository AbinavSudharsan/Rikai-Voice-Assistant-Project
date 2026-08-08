"""Stage 2: hold a key, speak, and llama3.1 replies.

Stage 3 will pipe the streamed reply into Kokoro so it's spoken aloud. The
stream loop below is already shaped for that -- chunks arrive incrementally, so
TTS can start on the first sentence while the model is still writing.
"""

from __future__ import annotations

import sys

import config
from audio.capture import PushToTalkRecorder
from llm.ollama_client import OllamaClient, OllamaError
from stt.transcriber import Transcriber

# Spoken words that reset the conversation instead of being sent to the model.
RESET_PHRASES = {"reset", "reset conversation", "new conversation", "start over"}


def _normalize(text: str) -> str:
    return text.strip().rstrip(".!?").lower()


def main() -> None:
    llm = OllamaClient()
    try:
        llm.ensure_available()
    except OllamaError as exc:
        print(f"error: {exc}")
        sys.exit(1)
    print(f"Ollama ready ({llm.model}).")

    print(f"Loading {config.WHISPER_MODEL} on {config.DEVICE}/{config.COMPUTE_TYPE}...")
    transcriber = Transcriber()
    print(f"Whisper ready ({transcriber.warmup():.1f}s warmup).\n")

    with PushToTalkRecorder() as recorder, llm:
        print(f"Hold [{recorder.key_name}] to talk, release to send.")
        print('Say "reset" to clear the conversation. Ctrl-C to quit.\n')
        try:
            for audio in recorder.utterances():
                result = transcriber.transcribe(audio)
                if not result.text:
                    print("  (no speech detected)\n")
                    continue

                print(f"\nYou: {result.text}")
                print(f"     [heard in {result.elapsed_seconds:.2f}s]")

                if _normalize(result.text) in RESET_PHRASES:
                    llm.reset()
                    print("\n     (conversation cleared)\n")
                    continue

                print("\nAssistant: ", end="", flush=True)
                try:
                    for chunk in llm.chat_stream(result.text):
                        print(chunk, end="", flush=True)
                except OllamaError as exc:
                    print(f"\n     error: {exc}\n")
                    continue

                stats = llm.last_stats
                print(
                    f"\n     [first word {stats.time_to_first_token:.2f}s, "
                    f"{stats.total_seconds:.2f}s total, "
                    f"{stats.tokens_per_second:.0f} tok/s]\n"
                )
        except KeyboardInterrupt:
            print("\nBye.")


if __name__ == "__main__":
    main()

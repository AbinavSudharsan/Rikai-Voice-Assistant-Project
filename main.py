"""A fully local voice assistant.

speech -> Whisper -> llama3.1 (Ollama) -> Kokoro -> speech

Every stage runs on this machine. Nothing is sent anywhere: once the models are
downloaded, the whole loop works with the network unplugged.
"""

from __future__ import annotations

import sys

import config
from audio.capture import PushToTalkRecorder
from llm.ollama_client import OllamaClient, OllamaError
from stt.transcriber import Transcriber
from tts.speaker import Speaker, SpeechError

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
    print(f"Whisper ready ({transcriber.warmup():.1f}s warmup).")

    speaker = None
    if config.TTS_ENABLED:
        print(f"Loading Kokoro ({config.TTS_VOICE} on {config.TTS_DEVICE})...")
        speaker = Speaker()
        print(f"Kokoro ready ({speaker.warmup():.1f}s warmup).")

    # Deliberately last: Ollama re-warms once whatever else has claimed VRAM has
    # claimed it, so warming llama before Whisper and Kokoro load would be wasted.
    print(f"Warming {llm.model} ({llm.warmup():.1f}s).\n")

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
                failed = 0
                try:
                    if speaker is not None and config.TTS_STREAM_SENTENCES:
                        # Printing stays token-by-token; the session speaks each
                        # sentence as soon as it is complete.
                        with speaker.stream() as session:
                            for chunk in llm.chat_stream(result.text):
                                print(chunk, end="", flush=True)
                                session.feed(chunk)
                        failed = len(session.errors)
                    else:
                        for chunk in llm.chat_stream(result.text):
                            print(chunk, end="", flush=True)
                        if speaker is not None:
                            # Whole reply in one request: simpler, but nothing is
                            # audible until the model has finished writing.
                            speaker.speak(llm.last_stats.text)
                except OllamaError as exc:
                    print(f"\n     error: {exc}\n")
                    continue
                except SpeechError as exc:
                    print(f"\n     speech error: {exc}\n")
                    continue

                stats = llm.last_stats
                line = (
                    f"\n     [reply: first word {stats.time_to_first_token:.2f}s, "
                    f"{stats.tokens_per_second:.0f} tok/s"
                )
                if speaker is not None and config.TTS_STREAM_SENTENCES:
                    s = speaker.last_stats
                    line += (
                        f" | speech: first audio {s.time_to_first_audio:.2f}s, "
                        f"{s.sentences} sentence(s)"
                    )
                    if failed:
                        line += f", {failed} failed"
                print(line + "]\n")
        except KeyboardInterrupt:
            if speaker is not None:
                speaker.stop()
            print("\nBye.")


if __name__ == "__main__":
    main()

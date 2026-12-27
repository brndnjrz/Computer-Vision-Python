"""Measures how long she takes to answer, stage by stage, with the real models on this machine.

For each test line, her own voice says it (standing in for yours), then:
  hearing   Whisper turns the recording into text
  thinking  the chat model writes until her first full sentence is ready
  voice     Kokoro speaks that first sentence
The sum is roughly the silence between you finishing and her starting to talk (plus a few tens of
milliseconds for the network and audio start in the browser).

Usage (from companion/backend, with Ollama running):
    .venv/bin/python scripts/measure_latency.py [--model llama3.1:8b] [--rounds 2]
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chat.brain import OllamaBrain  # noqa: E402
from chat.protocol import SentenceMessage  # noqa: E402
from chat.session import ChatSession  # noqa: E402
from settings import Settings  # noqa: E402
from voice.stt import WhisperEngine  # noqa: E402
from voice.tts import KokoroEngine  # noqa: E402

logger = logging.getLogger("measure_latency")

LINES = (
    "Hey Nova, how's your day going?",
    "I just got back from a long walk by the lake.",
    "What kind of music do you like?",
    "Can you tell me something interesting about space?",
    "I'm kind of tired, I think I'll make some tea.",
)


async def measure(model: str | None, rounds: int) -> None:
    settings = Settings.from_env()
    brain = OllamaBrain(settings.ollama_url, model or settings.ollama_model, think=settings.ollama_think)
    voice = KokoroEngine(settings.voice_model_path, settings.voices_path, settings.tts_voice, settings.tts_speed)
    hearing = WhisperEngine(settings.whisper_path(), settings.whisper_model, device=settings.whisper_device)

    status = await brain.check()
    if status.state != "ready":
        raise SystemExit(status.detail)
    logger.info("Warming up %s, Kokoro and Whisper (the first load is not counted)...", brain.model)
    await voice.warm_up()
    await hearing.warm_up()
    warm = ChatSession(brain, settings.companion_name)
    async for _ in warm.reply("Hi!"):
        pass

    rows: list[tuple[float, float, float]] = []
    for round_number in range(rounds):
        session = ChatSession(brain, settings.companion_name)
        for line in LINES:
            recording = (await voice.synthesize(line)).wav
            start = time.perf_counter()
            heard = await hearing.transcribe(recording)
            heard_at = time.perf_counter()
            first: SentenceMessage | None = None
            async for message in session.reply(heard):
                if first is None and isinstance(message, SentenceMessage):
                    first = message
                    first_at = time.perf_counter()
            if first is None:
                logger.warning("No reply to %r", heard)
                continue
            spoken_start = time.perf_counter()
            await voice.synthesize(first.text)
            voice_s = time.perf_counter() - spoken_start
            row = (heard_at - start, first_at - heard_at, voice_s)
            rows.append(row)
            logger.info(
                "round %d  hearing %.2fs  thinking %.2fs  voice %.2fs  total %.2fs  | %s -> %s",
                round_number + 1, *row, sum(row), heard, first.text,
            )

    if rows:
        columns = list(zip(*rows))
        medians = [statistics.median(c) for c in columns]
        logger.info(
            "median (%s): hearing %.2fs  thinking %.2fs  voice %.2fs  total %.2fs",
            brain.model, *medians, sum(medians),
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="Ollama model to try instead of the configured one")
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    asyncio.run(measure(args.model, args.rounds))


if __name__ == "__main__":
    main()

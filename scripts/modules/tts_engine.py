"""Text-to-speech with word timestamps (edge-tts free, ElevenLabs premium)."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

import requests

from utils.retry import retry_with_backoff

logger = logging.getLogger(__name__)

DEFAULT_VOICE = "en-US-ChristopherNeural"  # deep, slow — perfect for horror


def _estimate_word_timestamps(text: str, duration: float) -> list[dict[str, Any]]:
    """Fallback timing when word boundaries unavailable."""
    words = text.split()
    if not words or duration <= 0:
        return []
    weights = [max(1, len(w)) for w in words]
    total = sum(weights)
    t = 0.0
    result: list[dict[str, Any]] = []
    for word, w in zip(words, weights):
        seg = (w / total) * duration
        result.append({"word": word, "start": t, "end": t + seg})
        t += seg
    return result


async def _edge_tts_generate(text: str, voice: str, output_path: Path) -> list[dict[str, Any]]:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice, rate="-8%", pitch="-2Hz")
    words: list[dict[str, Any]] = []
    audio_chunks: list[bytes] = []

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])
        elif chunk["type"] == "WordBoundary":
            start = chunk["offset"] / 10_000_000  # 100-ns units → seconds
            dur = chunk["duration"] / 10_000_000
            words.append(
                {
                    "word": chunk["text"].strip(),
                    "start": start,
                    "end": start + dur,
                }
            )

    output_path.write_bytes(b"".join(audio_chunks))

    if not words:
        from moviepy import AudioFileClip

        with AudioFileClip(str(output_path)) as clip:
            words = _estimate_word_timestamps(text, clip.duration)

    logger.info("edge-tts voiceover → %s (%d words)", output_path, len(words))
    return words


def generate_edge_tts(text: str, output_path: Path, voice: str | None = None) -> list[dict[str, Any]]:
    voice = voice or os.environ.get("TTS_VOICE", DEFAULT_VOICE)
    return asyncio.run(_edge_tts_generate(text, voice, output_path))


@retry_with_backoff(max_attempts=4, base_delay=2.0)
def generate_elevenlabs(text: str, output_path: Path, voice_id: str) -> None:
    resp = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        headers={
            "xi-api-key": os.environ["ELEVENLABS_API_KEY"],
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        json={
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.62,
                "similarity_boost": 0.78,
                "style": 0.42,
                "use_speaker_boost": True,
            },
        },
        timeout=600,
    )
    resp.raise_for_status()
    output_path.write_bytes(resp.content)
    logger.info("ElevenLabs voiceover → %s", output_path)


@retry_with_backoff(max_attempts=3, base_delay=3.0)
def transcribe_whisper(audio_path: Path) -> list[dict[str, Any]]:
    with audio_path.open("rb") as f:
        resp = requests.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            data={
                "model": "whisper-1",
                "response_format": "verbose_json",
                "timestamp_granularities[]": "word",
            },
            files={"file": (audio_path.name, f, "audio/mpeg")},
            timeout=600,
        )
    resp.raise_for_status()
    words: list[dict[str, Any]] = []
    for segment in resp.json().get("segments", []):
        for w in segment.get("words", []):
            words.append({"word": w["word"].strip(), "start": w["start"], "end": w["end"]})
    return words


def generate_voiceover(text: str, output_path: Path) -> list[dict[str, Any]]:
    """
    Returns word timestamps. Uses ElevenLabs + Whisper if keys set,
    otherwise edge-tts (free, built-in word boundaries).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if os.environ.get("ELEVENLABS_API_KEY"):
        voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "pNInz6obpgDQGcFmaJgB")
        generate_elevenlabs(text, output_path, voice_id)
        if os.environ.get("OPENAI_API_KEY"):
            return transcribe_whisper(output_path)
        from moviepy import AudioFileClip

        with AudioFileClip(str(output_path)) as clip:
            return _estimate_word_timestamps(text, clip.duration)

    return generate_edge_tts(text, output_path)
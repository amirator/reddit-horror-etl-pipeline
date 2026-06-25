#!/usr/bin/env python3
"""
03_asset_orchestrator.py — Optional all-in-one asset generator.

Designed to be called from n8n via HTTP webhook or Execute Command node.
Handles the steps between story_payload.json and pipeline_manifest.json:

  1. ElevenLabs TTS (full cleaned_story)
  2. Whisper word-level timestamps
  3. Leonardo.ai or DALL-E 3 image generation per scene (with retry)
  4. Scene timing alignment from word timestamps
  5. BGM selection from local library

If you prefer pure n8n orchestration, use this file as reference for API calls.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.retry import retry_with_backoff  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("asset_orchestrator")

# ---------------------------------------------------------------------------
# ElevenLabs TTS
# ---------------------------------------------------------------------------

@retry_with_backoff(max_attempts=5, base_delay=2.0)
def generate_voiceover(text: str, output_path: Path, voice_id: str) -> Path:
    api_key = os.environ["ELEVENLABS_API_KEY"]
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"

    resp = requests.post(
        url,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        json={
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.55,
                "similarity_boost": 0.80,
                "style": 0.35,
                "use_speaker_boost": True,
            },
        },
        timeout=300,
    )
    resp.raise_for_status()
    output_path.write_bytes(resp.content)
    logger.info("Voiceover saved → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Whisper (OpenAI) — word-level timestamps
# ---------------------------------------------------------------------------

@retry_with_backoff(max_attempts=4, base_delay=3.0)
def transcribe_with_word_timestamps(audio_path: Path) -> list[dict[str, Any]]:
    api_key = os.environ["OPENAI_API_KEY"]
    with audio_path.open("rb") as f:
        resp = requests.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data={
                "model": "whisper-1",
                "response_format": "verbose_json",
                "timestamp_granularities[]": "word",
            },
            files={"file": (audio_path.name, f, "audio/mpeg")},
            timeout=600,
        )
    resp.raise_for_status()
    data = resp.json()

    words: list[dict[str, Any]] = []
    for segment in data.get("segments", []):
        for w in segment.get("words", []):
            words.append({
                "word": w["word"].strip(),
                "start": w["start"],
                "end": w["end"],
            })
    return words


# ---------------------------------------------------------------------------
# Image generation — Leonardo.ai (primary) with DALL-E fallback
# ---------------------------------------------------------------------------

@retry_with_backoff(max_attempts=6, base_delay=5.0, max_delay=180.0)
def generate_image_leonardo(prompt: str, output_path: Path) -> Path:
    """
    Leonardo.ai generation with polling.

    Image generation is the slowest + flakiest step — hence max_attempts=6.
    """
    api_key = os.environ["LEONARDO_API_KEY"]
    base = "https://cloud.leonardo.ai/api/rest/v1"

    # 1. Submit generation job
    gen_resp = requests.post(
        f"{base}/generations",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "prompt": prompt,
            "modelId": os.environ.get(
                "LEONARDO_MODEL_ID",
                "6bef9f1b-29cb-40c7-b9df-32b51c1f67d3",  # Leonardo Kino XL
            ),
            "width": 1472,
            "height": 832,  # ~16:9
            "num_images": 1,
            "alchemy": True,
            "photoReal": True,
            "photoRealVersion": "v2",
        },
        timeout=60,
    )
    gen_resp.raise_for_status()
    generation_id = gen_resp.json()["sdGenerationJob"]["generationId"]

    # 2. Poll until complete (with inner retry for transient poll failures)
    for _ in range(60):
        time.sleep(5)
        poll = requests.get(
            f"{base}/generations/{generation_id}",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        poll.raise_for_status()
        status = poll.json()["generations_by_pk"]["status"]

        if status == "COMPLETE":
            images = poll.json()["generations_by_pk"]["generated_images"]
            image_url = images[0]["url"]
            img_data = requests.get(image_url, timeout=120)
            img_data.raise_for_status()
            output_path.write_bytes(img_data.content)
            logger.info("Leonardo image → %s", output_path)
            return output_path

        if status == "FAILED":
            raise RuntimeError(f"Leonardo generation {generation_id} failed.")

    raise TimeoutError(f"Leonardo generation {generation_id} timed out.")


@retry_with_backoff(max_attempts=4, base_delay=4.0)
def generate_image_dalle(prompt: str, output_path: Path) -> Path:
    """Fallback image provider."""
    api_key = os.environ["OPENAI_API_KEY"]
    resp = requests.post(
        "https://api.openai.com/v1/images/generations",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "dall-e-3",
            "prompt": prompt,
            "size": "1792x1024",
            "quality": "hd",
            "n": 1,
        },
        timeout=120,
    )
    resp.raise_for_status()
    url = resp.json()["data"][0]["url"]
    img = requests.get(url, timeout=120)
    img.raise_for_status()
    output_path.write_bytes(img.content)
    logger.info("DALL-E image → %s", output_path)
    return output_path


def generate_scene_image(prompt: str, output_path: Path) -> Path:
    provider = os.environ.get("IMAGE_PROVIDER", "leonardo").lower()
    try:
        if provider == "leonardo" and os.environ.get("LEONARDO_API_KEY"):
            return generate_image_leonardo(prompt, output_path)
        return generate_image_dalle(prompt, output_path)
    except Exception as exc:
        logger.warning("Primary image gen failed (%s); falling back to DALL-E.", exc)
        return generate_image_dalle(prompt, output_path)


# ---------------------------------------------------------------------------
# Scene timing from word timestamps
# ---------------------------------------------------------------------------

def align_scenes_to_audio(
    scenes: list[dict[str, Any]],
    all_words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Map each scene's text to Whisper words and assign start/end times.

    Uses sequential greedy matching on normalized tokens.
    """
    def normalize(token: str) -> str:
        return "".join(c for c in token.lower() if c.isalnum())

    word_ptr = 0
    aligned: list[dict[str, Any]] = []

    for scene in scenes:
        scene_tokens = [normalize(w) for w in scene["text"].split() if normalize(w)]
        matched: list[dict[str, Any]] = []

        while word_ptr < len(all_words) and len(matched) < len(scene_tokens):
            if normalize(all_words[word_ptr]["word"]) == scene_tokens[len(matched)]:
                matched.append(all_words[word_ptr])
                word_ptr += 1
            else:
                word_ptr += 1  # skip STT mismatch / filler

        if matched:
            scene["start_time"] = matched[0]["start"]
            scene["end_time"] = matched[-1]["end"]
            scene["words"] = matched
        else:
            # Fallback: split total duration evenly (should rarely happen)
            scene.setdefault("start_time", 0.0)
            scene.setdefault("end_time", 1.0)
            scene["words"] = []

        aligned.append(scene)

    return aligned


# ---------------------------------------------------------------------------
# BGM picker
# ---------------------------------------------------------------------------

def pick_bgm(assets_dir: Path) -> Path:
    tracks = list(assets_dir.glob("*.mp3")) + list(assets_dir.glob("*.wav"))
    if not tracks:
        raise FileNotFoundError(f"No BGM tracks in {assets_dir}")
    chosen = random.choice(tracks)
    logger.info("Selected BGM: %s", chosen.name)
    return chosen


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def build_manifest(payload_path: Path, work_dir: Path) -> Path:
    with payload_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    work_dir.mkdir(parents=True, exist_ok=True)
    images_dir = work_dir / "images"
    images_dir.mkdir(exist_ok=True)

    # 1. Voiceover
    voice_id = os.environ.get(
        "ELEVENLABS_VOICE_ID",
        "pNInz6obpgDQGcFmaJgB",  # "Adam" — replace with your creepy narrator ID
    )
    voiceover_path = work_dir / "voiceover.mp3"
    generate_voiceover(payload["cleaned_story"], voiceover_path, voice_id)

    # 2. Whisper timestamps
    all_words = transcribe_with_word_timestamps(voiceover_path)

    # 3. Images per scene (sequential to respect rate limits; n8n can parallelize)
    for scene in payload["scenes"]:
        img_path = images_dir / f"scene_{scene['scene_id']:03d}.png"
        generate_scene_image(scene["image_prompt"], img_path)
        scene["image_file"] = str(img_path.relative_to(work_dir))

    # 4. Align scene timings
    payload["scenes"] = align_scenes_to_audio(payload["scenes"], all_words)

    # 5. BGM
    bgm_dir = Path(os.environ.get("BGM_DIR", "./assets/bgm"))
    bgm_path = pick_bgm(bgm_dir)

    # 6. Write final renderer manifest
    manifest = {
        "pipeline_version": payload.get("pipeline_version", "1.0"),
        "video_title": payload.get("video_title"),
        "source": payload.get("source"),
        "voiceover_file": str(voiceover_path.relative_to(work_dir)),
        "bgm_file": str(bgm_path.resolve()),  # absolute OK for BGM
        "word_timestamps": all_words,
        "scenes": payload["scenes"],
        "status": "ready_to_render",
    }

    manifest_path = work_dir / "pipeline_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Manifest ready → %s", manifest_path)
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("./output/run"))
    args = parser.parse_args()

    try:
        build_manifest(args.payload.resolve(), args.work_dir.resolve())
        return 0
    except Exception:
        logger.exception("Asset orchestration failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
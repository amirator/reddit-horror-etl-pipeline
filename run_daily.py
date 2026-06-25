#!/usr/bin/env python3
"""
🎬 YOUTUBE HORROR STORY GENERATOR — Daily One-Command Pipeline

Run this once per day → get a ready-to-upload HD horror video:
  • Top Reddit horror story (r/nosleep, r/shortscarystories, etc.)
  • AI-synced cinematic backgrounds per scene
  • Creepy narration + word-synced subtitles
  • Procedural horror BGM with ducking
  • Ken Burns, vignette, film grain, lighting hits
  • Thumbnail + YouTube metadata (title, description, tags, chapters)

Usage:
  python run_daily.py
  python run_daily.py --subreddit nosleep --dry-run

Free tier (no API keys): Reddit public API + edge-tts + Pollinations images + procedural BGM
Premium: set OPENAI_API_KEY, ELEVENLABS_API_KEY in .env for better quality
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Bootstrap paths
ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "modules"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("horror_daily")


def _today_run_dir() -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d")
    return ROOT / "output" / stamp


def step_fetch_story(subreddit: str | None) -> dict:
    from modules.reddit_fetcher import fetch_top_story

    logger.info("━━━ STEP 1/5: Fetching top Reddit horror story ━━━")
    return fetch_top_story(subreddit)


def step_process_story(story: dict) -> dict:
    from modules.story_processor import process_story

    logger.info("━━━ STEP 2/5: Processing story into visual scenes ━━━")
    return process_story(story)


def step_generate_assets(story: dict, processed: dict, work_dir: Path, *, skip_images: bool = False) -> Path:
    from moviepy import AudioFileClip

    from modules.bgm_generator import pick_or_generate_bgm
    from modules.image_generator import generate_scene_image
    from modules.scene_align import align_scenes_to_audio
    from modules.tts_engine import generate_voiceover

    logger.info("━━━ STEP 3/5: Generating voiceover, images & BGM ━━━")
    work_dir.mkdir(parents=True, exist_ok=True)
    images_dir = work_dir / "images"
    images_dir.mkdir(exist_ok=True)

    # Narration
    voiceover_path = work_dir / "voiceover.mp3"
    all_words = generate_voiceover(processed["cleaned_story"], voiceover_path)

    with AudioFileClip(str(voiceover_path)) as narration:
        video_duration = narration.duration

    # Scene images (synced to story beats)
    scenes = processed["scenes"]
    for i, scene in enumerate(scenes):
        img_path = images_dir / f"scene_{scene['scene_id']:03d}.png"
        if skip_images and img_path.exists():
            logger.info("Reusing image %s", img_path.name)
        else:
            logger.info("Generating image %d/%d…", i + 1, len(scenes))
            generate_scene_image(scene["image_prompt"], img_path)
        scene["image_file"] = str(img_path.relative_to(work_dir).as_posix())

    # Align scene timings to narration
    scenes = align_scenes_to_audio(scenes, all_words)

    # BGM
    bgm_path = pick_or_generate_bgm(work_dir, video_duration)

    manifest = {
        "pipeline_version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "video_title": processed.get("video_title", story["title"]),
        "source": {
            "reddit_id": story["reddit_id"],
            "subreddit": story["subreddit"],
            "title": story["title"],
            "author": story["author"],
            "url": story["url"],
            "score": story["score"],
        },
        "voiceover_file": voiceover_path.name,
        "bgm_file": str(bgm_path.resolve()),
        "word_timestamps": all_words,
        "scenes": scenes,
        "duration": video_duration,
        "status": "ready_to_render",
    }

    manifest_path = work_dir / "pipeline_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Assets ready → %s", manifest_path)
    return manifest_path


def step_render_video(manifest_path: Path, work_dir: Path) -> Path:
    logger.info("━━━ STEP 4/5: Rendering HD video with pro effects ━━━")

    # Import renderer (sets ffmpeg path via env)
    from modules.ffmpeg_utils import ffmpeg_bin

    os.environ.setdefault("FFMPEG_BINARY", ffmpeg_bin())

    import importlib.util

    renderer_path = SCRIPTS / "02_video_renderer.py"
    spec = importlib.util.spec_from_file_location("horror_renderer", renderer_path)
    renderer = importlib.util.module_from_spec(spec)
    sys.modules["horror_renderer"] = renderer
    spec.loader.exec_module(renderer)  # type: ignore[union-attr]

    return renderer.render_video(manifest_path, work_dir)


def step_package(manifest_path: Path, work_dir: Path, video_path: Path) -> None:
    from modules.metadata import build_youtube_metadata
    from modules.thumbnail import generate_thumbnail

    logger.info("━━━ STEP 5/5: Packaging thumbnail + upload metadata ━━━")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Thumbnail from first scene image
    first_scene = manifest["scenes"][0]
    scene_img = work_dir / first_scene["image_file"]
    thumb_path = work_dir / "thumbnail.jpg"
    generate_thumbnail(
        manifest.get("video_title", "True Horror Story"),
        scene_img,
        thumb_path,
        channel_name=os.environ.get("CHANNEL_NAME", "TRUE HORROR"),
    )

    meta_path = work_dir / "youtube_metadata.json"
    build_youtube_metadata(manifest, meta_path)

    # Summary file
    summary = {
        "status": "READY_TO_UPLOAD",
        "video": str(video_path.resolve()),
        "thumbnail": str(thumb_path.resolve()),
        "metadata": str(meta_path.resolve()),
        "title": manifest.get("video_title"),
        "duration_seconds": manifest.get("duration"),
        "reddit_source": manifest.get("source", {}).get("url"),
    }
    summary_path = work_dir / "UPLOAD_READY.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("")
    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║  ✅ VIDEO READY TO UPLOAD                                ║")
    logger.info("╠══════════════════════════════════════════════════════════╣")
    logger.info("║  📹 Video:      %s", video_path.name)
    logger.info("║  🖼️  Thumbnail:  thumbnail.jpg")
    logger.info("║  📋 Metadata:    youtube_metadata.json")
    logger.info("║  ⏱️  Duration:   %.0f seconds", manifest.get("duration", 0))
    logger.info("╚══════════════════════════════════════════════════════════╝")
    logger.info("")


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily horror YouTube video generator")
    parser.add_argument("--subreddit", default=None, help="Force specific subreddit")
    parser.add_argument("--dry-run", action="store_true", help="Fetch + process only, skip assets/render")
    parser.add_argument("--skip-images", action="store_true", help="Reuse existing scene images if present")
    parser.add_argument("--work-dir", type=Path, default=None, help="Override output directory")
    parser.add_argument("--test", action="store_true", help="Quick test: 3 scenes only")
    args = parser.parse_args()

    if args.test:
        os.environ["MAX_SCENES"] = "3"
        os.environ["TARGET_WORDS"] = "400"

    work_dir = args.work_dir or _today_run_dir()
    work_dir.mkdir(parents=True, exist_ok=True)

    logger.info("🎬 Horror Video Generator — run folder: %s", work_dir)

    try:
        story = step_fetch_story(args.subreddit)

        # Cache story for re-runs
        story_cache = work_dir / "story_raw.json"
        with story_cache.open("w", encoding="utf-8") as f:
            json.dump(story, f, indent=2, ensure_ascii=False)

        processed = step_process_story(story)

        payload_cache = work_dir / "story_processed.json"
        with payload_cache.open("w", encoding="utf-8") as f:
            json.dump(processed, f, indent=2, ensure_ascii=False)

        if args.dry_run:
            logger.info("Dry run complete — %d scenes prepared.", len(processed["scenes"]))
            return 0

        manifest_path = step_generate_assets(
            story, processed, work_dir, skip_images=args.skip_images
        )
        video_path = step_render_video(manifest_path, work_dir)
        step_package(manifest_path, work_dir, video_path)
        return 0

    except Exception:
        logger.exception("Pipeline failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
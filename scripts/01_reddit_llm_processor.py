#!/usr/bin/env python3
"""
01_reddit_llm_processor.py — Reddit scraper + LLM scene processor.

Daily CRON entry point (step 1 of the horror video pipeline).

Responsibilities:
  1. Fetch top post from r/nosleep or r/shortscarystories (past 24h)
  2. Filter: ≥500 words, no NSFW/adult content
  3. LLM: clean text, strip edits/links, split into visual scenes (3-4 sentences)
  4. LLM: generate photorealistic 16:9 horror image prompts per scene
  5. Emit JSON payload for downstream asset generation + render

Usage:
  python 01_reddit_llm_processor.py --subreddit nosleep --output ./output/story_payload.json

Environment variables:
  REDDIT_CLIENT_ID
  REDDIT_CLIENT_SECRET
  REDDIT_USER_AGENT       (e.g. "horror-pipeline/1.0 by your_username")
  OPENAI_API_KEY          (or ANTHROPIC_API_KEY — see LLM_PROVIDER)
  LLM_PROVIDER            openai | anthropic  (default: openai)
  LLM_MODEL               (default: gpt-4o)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import praw
import requests

# Allow running as script from repo root or scripts/ dir
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.retry import retry_with_backoff  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("reddit_llm_processor")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_WORD_COUNT = 500
SENTENCES_PER_SCENE = (3, 4)  # LLM targets 3-4 sentences per scene
DEFAULT_SUBREDDITS = ("nosleep", "shortscarystories")

# Regex pre-filters before LLM cleaning
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_REDDIT_EDIT_PATTERN = re.compile(
    r"(edit|update)\s*:\s*.+$",
    re.IGNORECASE | re.MULTILINE,
)
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^)]+\)")


# ---------------------------------------------------------------------------
# Reddit acquisition
# ---------------------------------------------------------------------------

def _build_reddit_client() -> praw.Reddit:
    """Initialize PRAW with credentials from environment."""
    client_id = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    user_agent = os.environ.get("REDDIT_USER_AGENT", "horror-pipeline/1.0")

    if not client_id or not client_secret:
        raise EnvironmentError("REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET are required.")

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _pre_clean_text(raw: str) -> str:
    """Deterministic cleanup before LLM pass."""
    text = _URL_PATTERN.sub("", raw)
    text = _MARKDOWN_LINK_PATTERN.sub(r"\1", text)
    text = _REDDIT_EDIT_PATTERN.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_top_story(
    subreddit_name: str,
    *,
    min_words: int = MIN_WORD_COUNT,
    time_filter: Literal["day", "week"] = "day",
) -> dict[str, Any]:
    """
    Return the highest-scoring qualifying post from the past 24 hours.

    Skips NSFW, stickied, link-only, and short posts.
    """
    reddit = _build_reddit_client()
    sub = reddit.subreddit(subreddit_name)

    logger.info("Scanning r/%s top posts (t=%s)…", subreddit_name, time_filter)

    for submission in sub.top(time_filter=time_filter, limit=25):
        # Basic filters
        if submission.stickied:
            continue
        if submission.over_18:
            logger.debug("Skip NSFW: %s", submission.id)
            continue
        if not getattr(submission, "selftext", None):
            continue

        body = _pre_clean_text(submission.selftext)
        wc = _word_count(body)
        if wc < min_words:
            logger.debug("Skip short post %s (%d words)", submission.id, wc)
            continue

        logger.info(
            "Selected post: %s — %r (%d words, score=%d)",
            submission.id,
            submission.title[:80],
            wc,
            submission.score,
        )

        return {
            "reddit_id": submission.id,
            "subreddit": subreddit_name,
            "title": submission.title,
            "author": str(submission.author) if submission.author else "[deleted]",
            "url": f"https://reddit.com{submission.permalink}",
            "score": submission.score,
            "word_count": wc,
            "raw_text": body,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }

    raise RuntimeError(
        f"No qualifying post found in r/{subreddit_name} "
        f"(min {min_words} words, SFW, text post)."
    )


# ---------------------------------------------------------------------------
# LLM integration (OpenAI + Anthropic)
# ---------------------------------------------------------------------------

SCENE_SYSTEM_PROMPT = """You are a horror screenwriter and visual director for a YouTube narration channel.

Given a Reddit horror story, you will:
1. CLEAN the text: remove Reddit edits, UPDATE notes, URLs, author notes, rickrolls, and meta commentary.
2. SPLIT the cleaned narrative into SCENES of 3-4 sentences each. Each scene must be self-contained visually.
3. For EACH scene, write an IMAGE_PROMPT: a highly detailed, photorealistic, cinematic 16:9 dark horror still.
   - Style: moody volumetric fog, chiaroscuro lighting, hyperreal textures, unsettling atmosphere.
   - NO text, watermarks, or comic/anime style.
   - Include specific subjects, environment, camera lens, and color palette.

Respond ONLY with valid JSON matching this schema:
{
  "title": "short dramatic title",
  "cleaned_story": "full cleaned narrative as one string",
  "scenes": [
    {
      "scene_id": 1,
      "text": "3-4 sentences of narration",
      "image_prompt": "detailed 16:9 photorealistic horror prompt"
    }
  ]
}"""


@retry_with_backoff(max_attempts=5, base_delay=3.0, max_delay=90.0)
def _call_openai(model: str, system: str, user: str) -> str:
    api_key = os.environ["OPENAI_API_KEY"]
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


@retry_with_backoff(max_attempts=5, base_delay=3.0, max_delay=90.0)
def _call_anthropic(model: str, system: str, user: str) -> str:
    api_key = os.environ["ANTHROPIC_API_KEY"]
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": 8192,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        },
        timeout=120,
    )
    resp.raise_for_status()
    # Anthropic may wrap JSON in markdown — extract JSON block if needed
    content = resp.json()["content"][0]["text"]
    return content


def _extract_json_blob(text: str) -> dict[str, Any]:
    """Parse LLM output, tolerating markdown fences."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    return json.loads(text)


def process_story_with_llm(story: dict[str, Any]) -> dict[str, Any]:
    """
    Send raw Reddit story to LLM; return structured scene payload.
    """
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()
    model = os.environ.get("LLM_MODEL", "gpt-4o")

    user_prompt = (
        f"Title: {story['title']}\n\n"
        f"Subreddit: r/{story['subreddit']}\n\n"
        f"Story:\n{story['raw_text']}"
    )

    logger.info("Calling LLM (%s / %s) for scene decomposition…", provider, model)

    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise EnvironmentError("ANTHROPIC_API_KEY required for anthropic provider.")
        raw_response = _call_anthropic(model, SCENE_SYSTEM_PROMPT, user_prompt)
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            raise EnvironmentError("OPENAI_API_KEY required for openai provider.")
        raw_response = _call_openai(model, SCENE_SYSTEM_PROMPT, user_prompt)

    parsed = _extract_json_blob(raw_response)

    # Validate minimal structure
    if "scenes" not in parsed or not parsed["scenes"]:
        raise ValueError("LLM response missing 'scenes' array.")

    for i, scene in enumerate(parsed["scenes"], start=1):
        scene.setdefault("scene_id", i)
        if not scene.get("text") or not scene.get("image_prompt"):
            raise ValueError(f"Scene {i} missing text or image_prompt.")

    return parsed


# ---------------------------------------------------------------------------
# Payload assembly
# ---------------------------------------------------------------------------

def build_pipeline_payload(
    story: dict[str, Any],
    llm_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Merge Reddit metadata + LLM scenes into the downstream JSON contract.

    This payload is consumed by:
      • n8n image-generation nodes (Leonardo / DALL-E)
      • ElevenLabs TTS node (full cleaned_story)
      • Whisper timestamp node (after audio)
      • 02_video_renderer.py (final manifest after assets land)
    """
    return {
        "pipeline_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "reddit_id": story["reddit_id"],
            "subreddit": story["subreddit"],
            "title": story["title"],
            "author": story["author"],
            "url": story["url"],
            "score": story["score"],
        },
        "video_title": llm_result.get("title", story["title"]),
        "cleaned_story": llm_result["cleaned_story"],
        "scenes": [
            {
                "scene_id": s["scene_id"],
                "text": s["text"],
                "image_prompt": s["image_prompt"],
                # Downstream fields populated by n8n after asset gen:
                "image_file": None,
                "start_time": None,
                "end_time": None,
                "words": [],
            }
            for s in llm_result["scenes"]
        ],
        "assets": {
            "voiceover_file": None,
            "bgm_file": None,
            "word_timestamps": [],
        },
        "status": "scenes_ready",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Reddit horror story processor")
    parser.add_argument(
        "--subreddit",
        default="nosleep",
        choices=DEFAULT_SUBREDDITS,
        help="Source subreddit",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./output/story_payload.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=MIN_WORD_COUNT,
        help="Minimum story word count",
    )
    args = parser.parse_args()

    try:
        story = fetch_top_story(args.subreddit, min_words=args.min_words)
        llm_result = process_story_with_llm(story)
        payload = build_pipeline_payload(story, llm_result)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        logger.info("Payload written → %s (%d scenes)", args.output, len(payload["scenes"]))
        return 0

    except Exception:
        logger.exception("Processor failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
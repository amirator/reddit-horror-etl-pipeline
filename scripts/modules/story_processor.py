"""Split stories into visual scenes — LLM or free rule-based fallback."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import requests

from utils.retry import retry_with_backoff

logger = logging.getLogger(__name__)

def _cfg_int(name: str, default: int) -> int:
    import os
    return int(os.environ.get(name, default))


MAX_SCENES = 16          # ~10-15 min video with 40-55 sec per scene
TARGET_WORDS = 2200      # ideal narration length
WORDS_PER_SCENE = 4      # sentences merged per visual beat

HORROR_VISUAL_SUFFIX = (
    "cinematic photorealistic horror still, 16:9 widescreen, dark moody atmosphere, "
    "volumetric fog, chiaroscuro lighting, hyperreal textures, unsettling, shallow depth of field, "
    "film grain, no text, no watermark, 8k detail"
)

SCENE_SYSTEM_PROMPT = """You are a horror YouTube director. Given a Reddit horror story:

1. CLEAN: remove Reddit edits, URLs, meta, author notes.
2. SPLIT into scenes of 2-4 sentences each — each scene = one visual moment.
3. For EACH scene write image_prompt: photorealistic 16:9 horror still (subjects, environment, lighting, palette).
4. Write a punchy video_title (under 70 chars) optimized for YouTube clicks (curiosity gap, no clickbait lies).

Respond ONLY with JSON:
{
  "video_title": "...",
  "cleaned_story": "full narration text",
  "scenes": [{"scene_id": 1, "text": "...", "image_prompt": "..."}]
}"""

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")
_SCENE_KEYWORDS = {
    "basement": "dim basement with concrete walls and single bare bulb",
    "forest": "dense foggy forest at night, twisted trees",
    "bedroom": "dark bedroom, moonlight through curtains",
    "mirror": "cracked antique mirror in dim room",
    "door": "ominous closed door at end of hallway",
    "attic": "dusty attic with rafters and shadows",
    "hospital": "abandoned hospital corridor, flickering lights",
    "road": "empty country road at night, headlights cutting fog",
    "house": "isolated old house, peeling paint, overgrown yard",
    "child": "small silhouette of child in doorway",
    "phone": "glowing phone screen in pitch black room",
    "window": "rain-streaked window, figure outside",
    "woods": "deep woods, flashlight beam, something watching",
    "grave": "old cemetery, mist, tilted headstones",
    "blood": "dark stains on floorboards, low angle",
    "scream": "wide empty room, sound implied by distortion",
    "shadow": "elongated shadow on wall, wrong proportions",
}


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    return json.loads(text)


def _infer_visual_setting(text: str) -> str:
    lower = text.lower()
    for keyword, visual in _SCENE_KEYWORDS.items():
        if keyword in lower:
            return visual
    return "claustrophobic interior, oppressive darkness, something barely visible"


def _rule_based_prompt(scene_text: str) -> str:
    setting = _infer_visual_setting(scene_text)
    excerpt = re.sub(r"\s+", " ", scene_text)[:180]
    return f"{setting}, inspired by: {excerpt}, {HORROR_VISUAL_SUFFIX}"


def _split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_SPLIT.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _trim_to_word_limit(text: str, limit: int = TARGET_WORDS) -> str:
    """Keep story tight for YouTube retention — trim at sentence boundary."""
    words = text.split()
    if len(words) <= limit:
        return text
    trimmed = " ".join(words[:limit])
    # Cut back to last complete sentence
    for end in (".", "!", "?", "…", '"'):
        idx = trimmed.rfind(end)
        if idx > len(trimmed) * 0.7:
            return trimmed[: idx + 1].strip()
    return trimmed.strip()


def _merge_scenes(scenes: list[dict[str, Any]], max_scenes: int) -> list[dict[str, Any]]:
    """Merge adjacent scenes until count fits YouTube pacing."""
    while len(scenes) > max_scenes:
        # Merge the pair of shortest adjacent scenes
        best_i, best_len = 0, float("inf")
        for i in range(len(scenes) - 1):
            combined = len(scenes[i]["text"]) + len(scenes[i + 1]["text"])
            if combined < best_len:
                best_len = combined
                best_i = i
        merged_text = scenes[best_i]["text"] + " " + scenes[best_i + 1]["text"]
        scenes[best_i] = {
            "scene_id": scenes[best_i]["scene_id"],
            "text": merged_text,
            "image_prompt": _rule_based_prompt(merged_text),
        }
        scenes.pop(best_i + 1)
    for i, s in enumerate(scenes, start=1):
        s["scene_id"] = i
    return scenes


def process_story_fallback(story: dict[str, Any], sentences_per_scene: int = WORDS_PER_SCENE) -> dict[str, Any]:
    """Free offline scene splitter — no API keys."""
    raw = story["raw_text"]
    cleaned = re.sub(r"\[.*?\]", "", raw)
    cleaned = re.sub(r"\(continued\)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    cleaned = _trim_to_word_limit(cleaned, _cfg_int("TARGET_WORDS", TARGET_WORDS))

    sentences = _split_sentences(cleaned)
    scenes: list[dict[str, Any]] = []
    for i in range(0, len(sentences), sentences_per_scene):
        chunk = " ".join(sentences[i : i + sentences_per_scene])
        scenes.append(
            {
                "scene_id": len(scenes) + 1,
                "text": chunk,
                "image_prompt": _rule_based_prompt(chunk),
            }
        )

    scenes = _merge_scenes(scenes, _cfg_int("MAX_SCENES", MAX_SCENES))

    title = story["title"]
    if len(title) > 70:
        title = title[:67] + "..."

    logger.info("Rule-based split: %d scenes (%d words)", len(scenes), len(cleaned.split()))
    return {"video_title": title, "cleaned_story": cleaned, "scenes": scenes}


@retry_with_backoff(max_attempts=4, base_delay=3.0)
def _call_openai(model: str, system: str, user: str) -> str:
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.35,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def process_story_with_llm(story: dict[str, Any]) -> dict[str, Any]:
    model = os.environ.get("LLM_MODEL", "gpt-4o")
    user_prompt = f"Title: {story['title']}\n\nSubreddit: r/{story['subreddit']}\n\nStory:\n{story['raw_text']}"
    logger.info("LLM scene decomposition (%s)…", model)
    raw = _call_openai(model, SCENE_SYSTEM_PROMPT, user_prompt)
    parsed = _extract_json(raw)
    if not parsed.get("scenes"):
        raise ValueError("LLM response missing scenes")
    parsed["cleaned_story"] = _trim_to_word_limit(
        parsed.get("cleaned_story", ""), _cfg_int("TARGET_WORDS", TARGET_WORDS)
    )
    scenes = parsed.get("scenes", [])
    for i, scene in enumerate(scenes, start=1):
        scene.setdefault("scene_id", i)
        if not scene.get("image_prompt"):
            scene["image_prompt"] = _rule_based_prompt(scene.get("text", ""))
    parsed["scenes"] = _merge_scenes(scenes, _cfg_int("MAX_SCENES", MAX_SCENES))
    return parsed


def process_story(story: dict[str, Any]) -> dict[str, Any]:
    if os.environ.get("OPENAI_API_KEY"):
        try:
            return process_story_with_llm(story)
        except Exception as exc:
            logger.warning("LLM failed (%s), using rule-based fallback.", exc)
    return process_story_fallback(story)
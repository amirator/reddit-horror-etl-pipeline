"""Align scene text to TTS word timestamps."""

from __future__ import annotations

import re
from typing import Any


def _normalize(token: str) -> str:
    return re.sub(r"[^a-z0-9]", "", token.lower())


def align_scenes_to_audio(
    scenes: list[dict[str, Any]],
    all_words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    word_ptr = 0
    aligned: list[dict[str, Any]] = []

    for scene in scenes:
        scene_tokens = [_normalize(w) for w in scene["text"].split() if _normalize(w)]
        matched: list[dict[str, Any]] = []
        search_limit = word_ptr + len(scene_tokens) * 3

        while word_ptr < len(all_words) and word_ptr < search_limit and len(matched) < len(scene_tokens):
            if _normalize(all_words[word_ptr]["word"]) == scene_tokens[len(matched)]:
                matched.append(all_words[word_ptr])
                word_ptr += 1
            else:
                word_ptr += 1

        if matched:
            scene["start_time"] = matched[0]["start"]
            scene["end_time"] = matched[-1]["end"]
            scene["words"] = matched
        else:
            prev_end = aligned[-1]["end_time"] if aligned else 0.0
            scene["start_time"] = prev_end
            scene["end_time"] = prev_end + max(3.0, len(scene["text"].split()) * 0.35)
            scene["words"] = []

        aligned.append(scene)

    return aligned
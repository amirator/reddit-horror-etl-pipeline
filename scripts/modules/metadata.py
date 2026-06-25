"""YouTube upload metadata — title, description, tags, chapters."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def build_youtube_metadata(manifest: dict[str, Any], output_path: Path) -> dict[str, Any]:
    source = manifest.get("source", {})
    title = manifest.get("video_title", "True Horror Story")
    subreddit = source.get("subreddit", "nosleep")
    author = source.get("author", "anonymous")
    url = source.get("url", "")

    # Chapters from scenes
    chapters: list[str] = ["00:00 Intro"]
    for scene in manifest.get("scenes", []):
        ts = _format_timestamp(float(scene.get("start_time", 0)))
        preview = scene.get("text", "")[:40].replace("\n", " ")
        chapters.append(f"{ts} {preview}...")

    description = f"""{title}

A terrifying true-style horror story sourced from Reddit's r/{subreddit}.

📖 Original post by u/{author}
🔗 {url}

---
⏱️ CHAPTERS
{chr(10).join(chapters)}

---
🔔 Subscribe for daily horror stories
👍 Like if this gave you chills
💬 Comment your scariest experience below

#horror #scarystories #nosleep #horrorstories #truehorror #reddit #creepy #scary #storytime #narration

---
⚠️ This is a narrated horror story for entertainment. Names and details may be altered.
"""

    tags = [
        "horror stories",
        "scary stories",
        "nosleep",
        "reddit horror",
        "true horror",
        "creepy stories",
        "horror narration",
        "scary narration",
        "bedtime horror",
        "horror youtube",
        subreddit,
        "ghost stories",
        "paranormal",
        "creepy pasta",
        "horror story time",
    ]

    meta = {
        "title": title,
        "description": description.strip(),
        "tags": tags,
        "category": "24",  # Entertainment
        "privacy": "public",
        "source_reddit_url": url,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return meta
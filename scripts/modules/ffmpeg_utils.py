"""FFmpeg binary resolution (imageio-ffmpeg fallback)."""

from __future__ import annotations

import os
import shutil
from functools import lru_cache


@lru_cache(maxsize=1)
def ffmpeg_bin() -> str:
    env = os.environ.get("FFMPEG_BINARY")
    if env and Path_exists(env):
        return env
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg or: pip install imageio-ffmpeg"
        ) from exc


def probe_duration_seconds(media_path: str | Path) -> float:
    """Get media duration without ffprobe (imageio bundle lacks it)."""
    import re
    import subprocess

    ffmpeg = ffmpeg_bin()
    proc = subprocess.run(
        [ffmpeg, "-i", str(media_path)],
        capture_output=True,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not match:
        raise RuntimeError(f"Could not probe duration: {media_path}")
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def Path_exists(path: str) -> bool:
    from pathlib import Path

    return Path(path).exists()
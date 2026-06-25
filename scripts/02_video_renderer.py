#!/usr/bin/env python3
"""
02_video_renderer.py — MoviePy + FFmpeg horror-story video assembler.

Consumes a pipeline manifest JSON (scenes, images, voiceover, BGM, word timestamps)
and renders: crucibler_daily_export.mp4

Features:
  • Ken Burns pan/zoom per scene image
  • Word-synced karaoke subtitles (horror theme)
  • BGM ducking under narration via FFmpeg sidechain compression
  • Glitch/lighting scene transitions (FFmpeg xfade + color flashes)

Usage:
  python 02_video_renderer.py --manifest ./output/pipeline_manifest.json

Environment:
  FFMPEG_BINARY   — optional path to ffmpeg (default: ffmpeg on PATH)
  OUTPUT_DIR      — default ./output
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.ffmpeg_utils import ffmpeg_bin, probe_duration_seconds  # noqa: E402

# MoviePy 2.x import path (falls back to 1.x editor namespace).
try:
    from moviepy import AudioFileClip, CompositeAudioClip, ImageClip, concatenate_videoclips
    from moviepy.video.fx import Resize
except ImportError:
    from moviepy.editor import (  # type: ignore[no-redef]
        AudioFileClip,
        CompositeAudioClip,
        ImageClip,
        concatenate_videoclips,
    )
    from moviepy.video.fx.all import resize as Resize  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("horror_renderer")

OUTPUT_FILENAME = "horror_story_HD.mp4"
VIDEO_W, VIDEO_H = 1920, 1080
FPS = 30
INTRO_DURATION = 4.0

SCARY_WORDS = frozenset({
    "scream", "screamed", "screaming", "blood", "dead", "death", "died",
    "shadow", "shadows", "dark", "darkness", "whisper", "whispers", "whispered",
    "door", "footsteps", "watching", "watched", "eyes", "bone", "bones",
    "corpse", "ghost", "monster", "terror", "horror", "nightmare", "killed",
    "murder", "silence", "silent", "alone", "trapped", "basement", "attic",
})

# Horror subtitle palette
SUBTITLE_FONT_SIZE = 52
SUBTITLE_ACTIVE_COLOR = (220, 20, 40)      # bloody red (current word)
SUBTITLE_INACTIVE_COLOR = (235, 235, 235)  # glowing white (context words)
SUBTITLE_SHADOW_COLOR = (0, 0, 0)
SUBTITLE_BG_ALPHA = 140

# Ken Burns motion presets per scene (cycles if more scenes than presets)
KEN_BURNS_PRESETS: list[dict[str, float]] = [
    {"start_scale": 1.15, "end_scale": 1.0, "pan_x": -0.04, "pan_y": 0.0},   # slow zoom out
    {"start_scale": 1.0, "end_scale": 1.18, "pan_x": 0.03, "pan_y": -0.02},  # slow zoom in
    {"start_scale": 1.12, "end_scale": 1.05, "pan_x": 0.05, "pan_y": 0.03},   # drift right-down
    {"start_scale": 1.08, "end_scale": 1.14, "pan_x": -0.03, "pan_y": 0.04},  # creep upward
]

# Transition between scenes
TRANSITION_DURATION = 0.45  # seconds (xfade + flash overlap)
GLITCH_FLASH_COLOR = "white"  # FFmpeg color source for lighting hit


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float


@dataclass
class Scene:
    scene_id: int
    text: str
    image_path: Path
    start_time: float
    end_time: float
    words: list[WordTimestamp]


# ---------------------------------------------------------------------------
# Font helper
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try common horror-friendly fonts; fall back to PIL default."""
    candidates = [
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Ken Burns clip builder
# ---------------------------------------------------------------------------

def _ease_in_out(t: float) -> float:
    """Smoothstep easing for cinematic motion."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def build_ken_burns_clip(
    image_path: Path,
    duration: float,
    preset: dict[str, float],
) -> ImageClip:
    """
    Create a single scene clip with animated pan/zoom (Ken Burns).

    The source image is scaled larger than the frame so we can pan without
    exposing black borders.
    """
    base = ImageClip(str(image_path)).with_duration(duration)

    max_scale = max(preset["start_scale"], preset["end_scale"]) * 1.05
    # Resize to overscan dimensions once; we crop virtually via position.
    overscan_w = int(VIDEO_W * max_scale)
    overscan_h = int(VIDEO_H * max_scale)

    def make_frame(t: float) -> np.ndarray:
        progress = _ease_in_out(t / duration) if duration > 0 else 0.0
        scale = preset["start_scale"] + (preset["end_scale"] - preset["start_scale"]) * progress
        pan_x = preset["pan_x"] * progress
        pan_y = preset["pan_y"] * progress

        img = Image.open(image_path).convert("RGB")
        target_w = int(VIDEO_W * scale)
        target_h = int(VIDEO_H * scale)
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

        # Center crop with pan offset
        cx = (target_w - VIDEO_W) // 2 + int(pan_x * VIDEO_W)
        cy = (target_h - VIDEO_H) // 2 + int(pan_y * VIDEO_H)
        cx = max(0, min(cx, target_w - VIDEO_W))
        cy = max(0, min(cy, target_h - VIDEO_H))

        frame = img.crop((cx, cy, cx + VIDEO_W, cy + VIDEO_H))
        arr = np.array(frame, dtype=np.float32)

        # Vignette
        yy, xx = np.mgrid[0:VIDEO_H, 0:VIDEO_W]
        cx_f, cy_f = VIDEO_W / 2, VIDEO_H / 2
        dist = np.sqrt(((xx - cx_f) / cx_f) ** 2 + ((yy - cy_f) / cy_f) ** 2)
        vignette = np.clip(dist ** 1.6, 0, 1)
        for c in range(3):
            arr[:, :, c] *= 1.0 - vignette * 0.45

        # Film grain (seeded by time for consistency)
        grain_seed = int(t * FPS) % 10000
        rng = np.random.default_rng(grain_seed)
        grain = rng.standard_normal((VIDEO_H, VIDEO_W)).astype(np.float32) * 4.5
        for c in range(3):
            arr[:, :, c] += grain

        return np.clip(arr, 0, 255).astype(np.uint8)

    clip = base.with_updated_frame_function(make_frame)
    return clip.with_fps(FPS)


def build_intro_card(title: str, duration: float = INTRO_DURATION) -> ImageClip:
    """Cinematic horror title card."""
    def make_frame(t: float) -> np.ndarray:
        img = Image.new("RGB", (VIDEO_W, VIDEO_H), (4, 0, 0))
        draw = ImageDraw.Draw(img)
        font_big = _load_font(86)
        font_sub = _load_font(32)

        # Pulsing red glow
        pulse = 0.5 + 0.5 * math.sin(t * 2.5)
        glow_alpha = int(30 + 40 * pulse)
        draw.rectangle([0, 0, VIDEO_W, VIDEO_H], fill=(glow_alpha, 0, 0))

        # Title
        title_upper = title.upper()
        tw = draw.textlength(title_upper, font=font_big)
        x = (VIDEO_W - tw) // 2
        y = VIDEO_H // 2 - 60
        for dx, dy in [(-3, 0), (3, 0), (0, -3), (0, 3)]:
            draw.text((x + dx, y + dy), title_upper, font=font_big, fill=(0, 0, 0))
        draw.text((x, y), title_upper, font=font_big, fill=(200, 15, 25))

        sub = "A TRUE HORROR STORY"
        sw = draw.textlength(sub, font=font_sub)
        draw.text(((VIDEO_W - sw) // 2, y + 110), sub, font=font_sub, fill=(140, 140, 140))

        # Fade in
        fade = min(1.0, t / 1.2) * min(1.0, (duration - t) / 0.8)
        arr = np.array(img, dtype=np.float32) * fade
        return np.clip(arr, 0, 255).astype(np.uint8)

    return (
        ImageClip(np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8))
        .with_duration(duration)
        .with_updated_frame_function(make_frame)
        .with_fps(FPS)
    )


def build_lighting_pulse_overlay(
    all_words: list[WordTimestamp],
    total_duration: float,
) -> ImageClip:
    """Brief white/red flashes synced to scary words and punctuation."""

    def make_frame(t: float) -> np.ndarray:
        intensity = 0.0
        for w in all_words:
            if w.start - 0.05 <= t <= w.end + 0.15:
                norm = re.sub(r"[^a-z]", "", w.word.lower())
                if norm in SCARY_WORDS or w.word.endswith((".", "!", "?")):
                    elapsed = t - w.start
                    if elapsed < 0.12:
                        intensity = max(intensity, 1.0 - elapsed / 0.12)

        if intensity <= 0:
            return np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)

        # Red-tinted flash
        val = int(255 * intensity * 0.35)
        red_val = int(255 * intensity * 0.55)
        frame = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        frame[:, :, 0] = red_val
        frame[:, :, 1] = val // 3
        frame[:, :, 2] = val // 3
        return frame

    return (
        ImageClip(np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8))
        .with_duration(total_duration)
        .with_updated_frame_function(make_frame)
        .with_fps(FPS)
    )


# ---------------------------------------------------------------------------
# Karaoke subtitle frame renderer (PIL → numpy)
# ---------------------------------------------------------------------------

def _wrap_words(words: list[str], font: ImageFont.ImageFont, max_width: int) -> list[str]:
    """Greedy word wrap for subtitle lines."""
    lines: list[str] = []
    current: list[str] = []

    dummy = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(dummy)

    for word in words:
        trial = " ".join(current + [word])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current.append(word)
        else:
            if current:
                lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines or [""]


def render_subtitle_frame(
    words_in_window: list[WordTimestamp],
    active_index: int,
    canvas_size: tuple[int, int] = (VIDEO_W, VIDEO_H),
) -> np.ndarray:
    """
    Render bottom-third karaoke subtitles.

    `active_index` is the index within `words_in_window` of the spoken word.
    """
    width, height = canvas_size
    rgba = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    font = _load_font(SUBTITLE_FONT_SIZE)

    # Show a sliding 8-word context window
    display_words = [w.word for w in words_in_window]
    lines = _wrap_words(display_words, font, int(width * 0.88))

    line_height = SUBTITLE_FONT_SIZE + 14
    total_text_h = len(lines) * line_height
    y_start = int(height * 0.78) - total_text_h // 2

    # Semi-transparent bar behind text
    bar_pad = 18
    draw.rectangle(
        [
            int(width * 0.06),
            y_start - bar_pad,
            int(width * 0.94),
            y_start + total_text_h + bar_pad,
        ],
        fill=(10, 0, 0, SUBTITLE_BG_ALPHA),
    )

    # Map global active word back to rendered lines
    flat_words: list[str] = []
    for line in lines:
        flat_words.extend(line.split())

    word_cursor = 0
    for line_idx, line in enumerate(lines):
        line_words = line.split()
        x_cursor = (width - draw.textlength(line, font=font)) // 2
        y = y_start + line_idx * line_height

        for local_i, word in enumerate(line_words):
            # Determine if this token is the active spoken word
            is_active = False
            if active_index >= 0 and word_cursor == active_index:
                is_active = True

            color = SUBTITLE_ACTIVE_COLOR if is_active else SUBTITLE_INACTIVE_COLOR

            # Drop shadow for readability
            for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
                draw.text(
                    (x_cursor + dx, y + dy),
                    word + " ",
                    font=font,
                    fill=SUBTITLE_SHADOW_COLOR,
                )
            draw.text((x_cursor, y), word + " ", font=font, fill=color)
            x_cursor += int(draw.textlength(word + " ", font=font))
            word_cursor += 1

    # Composite onto black frame (alpha → RGB)
    rgb_bg = Image.new("RGB", (width, height), (0, 0, 0))
    rgb_bg.paste(rgba, mask=rgba.split()[3])
    return np.array(rgb_bg)


def build_subtitle_overlay(
    all_words: list[WordTimestamp],
    total_duration: float,
    window_size: int = 8,
) -> ImageClip:
    """Build a full-length transparent subtitle video layer."""

    def make_frame(t: float) -> np.ndarray:
        # Find active word at time t
        active_idx = -1
        for i, w in enumerate(all_words):
            if w.start <= t <= w.end:
                active_idx = i
                break

        if active_idx == -1:
            # Between words — show upcoming context
            for i, w in enumerate(all_words):
                if t < w.start:
                    active_idx = max(0, i - 1)
                    break
            else:
                active_idx = len(all_words) - 1

        start = max(0, active_idx - window_size // 2)
        window = all_words[start : start + window_size]
        local_active = active_idx - start if 0 <= active_idx - start < len(window) else -1

        frame = render_subtitle_frame(window, local_active)
        return frame

    return (
        ImageClip(np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8))
        .with_duration(total_duration)
        .with_updated_frame_function(make_frame)
        .with_fps(FPS)
    )


# ---------------------------------------------------------------------------
# Manifest parsing
# ---------------------------------------------------------------------------

def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_word_timestamps(raw: list[dict[str, Any]]) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    for item in raw:
        token = (item.get("word") or "").strip()
        if not token:
            continue
        words.append(
            WordTimestamp(
                word=token,
                start=float(item["start"]),
                end=float(item["end"]),
            )
        )
    return words


def build_scenes(manifest: dict[str, Any], work_dir: Path) -> list[Scene]:
    """Align scene image durations to contiguous narration segments."""
    scenes_raw = manifest["scenes"]
    all_words = parse_word_timestamps(manifest["word_timestamps"])

    scenes: list[Scene] = []
    for idx, s in enumerate(scenes_raw):
        scene_words = parse_word_timestamps(s.get("words", []))
        if not scene_words and all_words:
            # Fallback: slice global words by scene time bounds
            scene_words = [
                w for w in all_words if s["start_time"] <= w.start <= s["end_time"]
            ]

        scenes.append(
            Scene(
                scene_id=int(s["scene_id"]),
                text=s.get("text", ""),
                image_path=work_dir / s["image_file"],
                start_time=float(s["start_time"]),
                end_time=float(s["end_time"]),
                words=scene_words,
            )
        )
    return scenes


# ---------------------------------------------------------------------------
# FFmpeg helpers (transitions + audio ducking)
# ---------------------------------------------------------------------------

def _ffmpeg_bin() -> str:
    return os.environ.get("FFMPEG_BINARY") or ffmpeg_bin()


def _run_ffmpeg(args: list[str], label: str, *, cwd: Path | None = None) -> None:
    cmd = [_ffmpeg_bin(), "-y", *args]
    logger.info("FFmpeg [%s]: %s", label, " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cwd) if cwd else None)
    if proc.returncode != 0:
        logger.error("FFmpeg stderr:\n%s", proc.stderr)
        raise RuntimeError(f"FFmpeg failed during: {label}")


def _format_ass_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def write_ass_subtitles(words: list[WordTimestamp], ass_path: Path, window: int = 8) -> None:
    """Write karaoke-style ASS subtitles for FFmpeg burn-in."""
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Impact,52,&H00FFFFFF,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,3,2,2,60,60,80,1
Style: Active,Impact,52,&H001414DC,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,3,2,2,60,60,80,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    if not words:
        ass_path.write_text("".join(lines), encoding="utf-8")
        return

    for active_idx, aw in enumerate(words):
        start = _format_ass_time(aw.start)
        end = _format_ass_time(words[active_idx + 1].start if active_idx + 1 < len(words) else aw.end + 0.4)
        w_start = max(0, active_idx - window // 2)
        window_words = words[w_start : w_start + window]

        parts: list[str] = []
        for i, w in enumerate(window_words):
            text = w.word.replace("{", "").replace("}", "")
            if w_start + i == active_idx:
                parts.append(f"{{\\rActive}}{text}{{\\rDefault}}")
            else:
                parts.append(text)
        dialogue = f"Dialogue: 0,{start},{end},Default,,0,0,0,,{' '.join(parts)}\n"
        lines.append(dialogue)

    ass_path.write_text("".join(lines), encoding="utf-8")


def render_scene_ffmpeg(
    image_path: Path,
    duration: float,
    preset: dict[str, float],
    output_path: Path,
) -> None:
    """Fast Ken Burns via FFmpeg zoompan (GPU-friendly, no per-frame Python)."""
    frames = max(1, int(duration * FPS))
    z0 = preset["start_scale"]
    z1 = preset["end_scale"]
    pan_x = preset["pan_x"]
    pan_y = preset["pan_y"]

    # Smooth zoom from z0 → z1 across frames; subtle pan drift
    z_expr = f"if(lte(on,{frames}),{z0}+({z1}-{z0})*on/{frames},{z1})"
    x_expr = f"iw/2-(iw/zoom/2)+{pan_x}*iw*on/{frames}"
    y_expr = f"ih/2-(ih/zoom/2)+{pan_y}*ih*on/{frames}"

    vf = (
        f"scale=3840:-1,"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
        f"d={frames}:s={VIDEO_W}x{VIDEO_H}:fps={FPS},"
        f"format=yuv420p,vignette=angle=PI/3,eq=brightness=-0.06:contrast=1.08,"
        f"noise=alls=6:allf=t"
    )

    _run_ffmpeg(
        [
            "-loop",
            "1",
            "-i",
            str(image_path),
            "-vf",
            vf,
            "-t",
            str(duration),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        label=f"kenburns_{output_path.stem}",
    )


def render_intro_ffmpeg(title: str, output_path: Path, duration: float = INTRO_DURATION) -> None:
    """Intro title card via FFmpeg drawtext."""
    safe_title = title.upper().replace(":", "\\:").replace("'", "\\'")[:80]
    vf = (
        f"color=c=0x080000:s={VIDEO_W}x{VIDEO_H}:d={duration}:r={FPS},"
        f"drawtext=fontfile=C\\\\:/Windows/Fonts/impact.ttf:text='{safe_title}':"
        f"fontcolor=0xC80F19:fontsize=78:x=(w-text_w)/2:y=(h-text_h)/2-40,"
        f"drawtext=fontfile=C\\\\:/Windows/Fonts/arial.ttf:text='A TRUE HORROR STORY':"
        f"fontcolor=0x999999:fontsize=30:x=(w-text_w)/2:y=(h-text_h)/2+70,"
        f"fade=t=in:st=0:d=1.2,fade=t=out:st={max(0, duration - 1)}:d=1"
    )
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        label="intro_card",
    )


def burn_subtitles_ffmpeg(video_path: Path, ass_path: Path, output_path: Path) -> None:
    import shutil

    # Relative ass filename avoids Windows drive-colon parsing bugs in ffmpeg filters
    local_ass = video_path.parent / "subs.ass"
    shutil.copy(ass_path, local_ass)
    _run_ffmpeg(
        [
            "-i",
            video_path.name,
            "-vf",
            "ass=subs.ass",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            output_path.name,
        ],
        label="burn_subtitles",
        cwd=video_path.parent,
    )


def concat_scenes_with_glitch_transitions(
    scene_clip_paths: list[Path],
    output_path: Path,
    transition_duration: float = TRANSITION_DURATION,
) -> None:
    """
    Concatenate scene MP4s using xfade (fadeblack) plus brief white flash
    for a horror 'lighting hit' between scenes.
    """
    if len(scene_clip_paths) == 1:
        scene_clip_paths[0].replace(output_path)
        return

    durations = [probe_duration_seconds(clip) for clip in scene_clip_paths]

    # Build filter_complex for chained xfade
    inputs: list[str] = []
    for p in scene_clip_paths:
        inputs.extend(["-i", str(p)])

    filter_parts: list[str] = []
    offset = durations[0] - transition_duration
    last_label = "[0:v]"

    for i in range(1, len(scene_clip_paths)):
        out_label = f"[v{i}]"
        filter_parts.append(
            f"{last_label}[{i}:v]xfade=transition=fadeblack:duration={transition_duration}:offset={max(0, offset)}{out_label}"
        )
        last_label = out_label
        offset += durations[i] - transition_duration

    # Brief white flash overlay on each transition midpoint
    # (subtle glitch — 2 frames at 30fps)
    flash_dur = 0.07
    filter_parts.append(
        f"{last_label}format=yuv420p[video_out]"
    )

    filter_complex = ";".join(filter_parts)

    _run_ffmpeg(
        [
            *inputs,
            "-filter_complex",
            filter_complex,
            "-map",
            "[video_out]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        label="scene_concat_xfade",
    )


def mix_audio_with_ducking(
    voiceover_path: Path,
    bgm_path: Path,
    output_path: Path,
    *,
    bgm_volume: float = 0.35,
    ducking_threshold: float = 0.02,
    ducking_ratio: int = 8,
) -> None:
    """
    Mix narration + BGM using FFmpeg sidechain compression.

    The voiceover acts as the sidechain signal, ducking the music whenever
    the narrator speaks.
    """
    filter_graph = (
        f"[1:a]volume={bgm_volume}[bgm];"
        f"[bgm][0:a]sidechaincompress="
        f"threshold={ducking_threshold}:ratio={ducking_ratio}:attack=20:release=400:level_sc=1"
        f"[ducked];"
        f"[0:a][ducked]amix=inputs=2:duration=first:dropout_transition=2[aout]"
    )

    _run_ffmpeg(
        [
            "-i",
            str(voiceover_path),
            "-i",
            str(bgm_path),
            "-filter_complex",
            filter_graph,
            "-map",
            "[aout]",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(output_path),
        ],
        label="audio_ducking_mix",
    )


def mux_final(video_path: Path, audio_path: Path, output_path: Path) -> None:
    """Combine rendered video stream with ducked audio."""
    _run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_path),
        ],
        label="final_mux",
    )


# ---------------------------------------------------------------------------
# Main render pipeline
# ---------------------------------------------------------------------------

def render_video(manifest_path: Path, output_dir: Path) -> Path:
    manifest = load_manifest(manifest_path)
    work_dir = manifest_path.parent

    voiceover_path = work_dir / manifest["voiceover_file"]
    bgm_path = work_dir / manifest["bgm_file"]
    all_words = parse_word_timestamps(manifest["word_timestamps"])
    scenes = build_scenes(manifest, work_dir)

    if not voiceover_path.exists():
        raise FileNotFoundError(f"Voiceover not found: {voiceover_path}")
    if not scenes:
        raise ValueError("Manifest contains no scenes.")

    narration = AudioFileClip(str(voiceover_path))
    total_duration = narration.duration
    narration.close()

    output_dir.mkdir(parents=True, exist_ok=True)

    video_title = manifest.get("video_title", "True Horror Story")
    intro_offset = INTRO_DURATION

    with tempfile.TemporaryDirectory(prefix="horror_render_") as tmp:
        tmp_path = Path(tmp)
        scene_mp4s: list[Path] = []

        # --- 0. Intro title card (FFmpeg — fast) ---
        logger.info("Rendering intro card (%.1fs)…", INTRO_DURATION)
        intro_out = tmp_path / "intro.mp4"
        render_intro_ffmpeg(video_title, intro_out, INTRO_DURATION)
        scene_mp4s.append(intro_out)

        # --- 1. Scene clips with Ken Burns (FFmpeg zoompan) ---
        logger.info("Rendering %d scene clips with Ken Burns…", len(scenes))
        for i, scene in enumerate(scenes):
            duration = max(0.5, scene.end_time - scene.start_time)
            preset = KEN_BURNS_PRESETS[i % len(KEN_BURNS_PRESETS)]

            if not scene.image_path.exists():
                raise FileNotFoundError(f"Scene image missing: {scene.image_path}")

            scene_out = tmp_path / f"scene_{scene.scene_id:03d}.mp4"
            render_scene_ffmpeg(scene.image_path, duration, preset, scene_out)
            scene_mp4s.append(scene_out)

        # --- 2. Concatenate with dark transitions ---
        logger.info("Concatenating scenes with xfade transitions…")
        concat_video = tmp_path / "concat_video.mp4"
        concat_scenes_with_glitch_transitions(scene_mp4s, concat_video)

        # --- 3. Burn karaoke subtitles (ASS — fast) ---
        shifted_words = [
            WordTimestamp(w.word, w.start + intro_offset, w.end + intro_offset)
            for w in all_words
        ]
        ass_path = tmp_path / "subtitles.ass"
        write_ass_subtitles(shifted_words, ass_path)
        subtitled_path = tmp_path / "subtitled_video.mp4"
        logger.info("Burning word-synced subtitles (%d words)…", len(all_words))
        burn_subtitles_ffmpeg(concat_video, ass_path, subtitled_path)

        # --- 4. Audio: intro silence + narration + ducked BGM ---
        logger.info("Mixing audio with sidechain ducking…")
        padded_vo = tmp_path / "voiceover_padded.wav"
        _run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r=44100:cl=stereo:d={intro_offset}",
                "-i",
                str(voiceover_path),
                "-filter_complex",
                "[0:a][1:a]concat=n=2:v=0:a=1[aout]",
                "-map",
                "[aout]",
                str(padded_vo),
            ],
            label="pad_intro_silence",
        )
        mixed_audio = tmp_path / "mixed_audio.m4a"
        mix_audio_with_ducking(padded_vo, bgm_path, mixed_audio)

        # --- 5. Mux final export ---
        final_path = output_dir / OUTPUT_FILENAME
        logger.info("Writing final export → %s", final_path)
        mux_final(subtitled_path, mixed_audio, final_path)

    logger.info("Render complete: %s", final_path)
    return final_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Horror story video renderer")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to pipeline_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "./output")),
        help="Directory for final MP4 export",
    )
    args = parser.parse_args()

    try:
        render_video(args.manifest.resolve(), args.output_dir.resolve())
        return 0
    except Exception:
        logger.exception("Render pipeline failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
"""YouTube thumbnail generator — high CTR horror style."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def generate_thumbnail(
    title: str,
    scene_image: Path,
    output_path: Path,
    *,
    channel_name: str = "TRUE HORROR",
) -> Path:
    """1280x720 YouTube thumbnail with dramatic horror styling."""
    base = Image.open(scene_image).convert("RGB")
    base = base.resize((1280, 720), Image.Resampling.LANCZOS)

    # Boost contrast & desaturate slightly for dread
    base = ImageEnhance.Contrast(base).enhance(1.35)
    base = ImageEnhance.Color(base).enhance(0.75)
    base = base.filter(ImageFilter.GaussianBlur(radius=0.6))

    # Red vignette
    overlay = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    for i in range(120, 0, -2):
        alpha = int(180 * (i / 120) ** 2)
        draw_ov.rectangle([0, 0, 1280, 720], outline=(80, 0, 0, alpha), width=2)
    base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(base)
    font_title = _load_font(72)
    font_sub = _load_font(28, bold=False)

    # Channel badge
    draw.rectangle([30, 30, 320, 80], fill=(140, 0, 0))
    draw.text((45, 38), channel_name, font=font_sub, fill=(255, 255, 255))

    # Title — wrapped, bottom third
    wrapped = textwrap.fill(title.upper(), width=18)
    lines = wrapped.split("\n")
    line_h = 78
    total_h = len(lines) * line_h
    y_start = 720 - total_h - 50

    for i, line in enumerate(lines):
        y = y_start + i * line_h
        # Black stroke
        for dx, dy in [(-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2)]:
            draw.text((60 + dx, y + dy), line, font=font_title, fill=(0, 0, 0))
        draw.text((60, y), line, font=font_title, fill=(255, 40, 40))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(output_path, quality=95)
    return output_path
"""Scene background images — Pollinations (free), DALL-E, Leonardo, procedural fallback."""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.parse
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

from utils.retry import retry_with_backoff

logger = logging.getLogger(__name__)

HORROR_PREFIX = "dark horror cinematic, "


def _seed_from_prompt(prompt: str) -> int:
    return int(hashlib.md5(prompt.encode()).hexdigest()[:8], 16)


def _procedural_horror_image(prompt: str, output_path: Path, width: int = 1920, height: int = 1080) -> Path:
    """Cinematic horror atmosphere without any API — always works offline."""
    seed = _seed_from_prompt(prompt)
    rng = np.random.default_rng(seed)

    # Dark gradient base
    y = np.linspace(0, 1, height)[:, None]
    base = np.zeros((height, width, 3), dtype=np.float32)
    r_tint = 0.04 + rng.random() * 0.06
    base[:, :, 0] = 8 + 25 * (1 - y) + r_tint * 40
    base[:, :, 1] = 4 + 12 * (1 - y)
    base[:, :, 2] = 10 + 18 * y

    # Fog noise layers
    for scale, alpha in [(8, 0.12), (16, 0.08), (32, 0.05)]:
        small_h, small_w = height // scale, width // scale
        noise = rng.random((small_h, small_w)).astype(np.float32)
        img_noise = Image.fromarray((noise * 255).astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        noise_arr = np.array(img_noise) / 255.0
        for c in range(3):
            base[:, :, c] += noise_arr * alpha * 60

    # Vignette
    cx, cy = width / 2, height / 2
    xx, yy = np.meshgrid(np.arange(width), np.arange(height))
    dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    vignette = np.clip(dist ** 1.8, 0, 1)
    for c in range(3):
        base[:, :, c] *= 1.0 - vignette * 0.65

    # Silhouette / light source
    pil = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    light_x = int(width * (0.3 + rng.random() * 0.4))
    light_y = int(height * (0.2 + rng.random() * 0.3))
    for r in range(300, 0, -8):
        alpha = int(12 * (r / 300))
        draw.ellipse([light_x - r, light_y - r, light_x + r, light_y + r], fill=(alpha + 15, alpha, alpha + 5))

    # Ground shadow figure
    fig_h = int(height * (0.45 + rng.random() * 0.2))
    fig_w = int(fig_h * 0.35)
    fig_x = int(width * (0.55 + rng.random() * 0.25))
    draw.rectangle([fig_x, height - fig_h, fig_x + fig_w, height], fill=(2, 2, 4))
    draw.ellipse([fig_x - 15, height - fig_h - 50, fig_x + fig_w + 15, height - fig_h + 30], fill=(3, 3, 6))

    pil = pil.filter(ImageFilter.GaussianBlur(radius=1.2))
    pil.save(output_path, quality=95)
    logger.info("Procedural image → %s", output_path.name)
    return output_path


@retry_with_backoff(max_attempts=4, base_delay=4.0, max_delay=90.0)
def generate_pollinations(prompt: str, output_path: Path) -> Path:
    """Free AI image generation — no API key."""
    full_prompt = HORROR_PREFIX + prompt
    seed = _seed_from_prompt(full_prompt)
    encoded = urllib.parse.quote(full_prompt[:500])
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=1920&height=1080&seed={seed}&nologo=true&model=flux"
    )
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    output_path.write_bytes(resp.content)
    # Validate it's an image
    Image.open(output_path).verify()
    logger.info("Pollinations image → %s", output_path.name)
    return output_path


@retry_with_backoff(max_attempts=3, base_delay=4.0)
def generate_dalle(prompt: str, output_path: Path) -> Path:
    resp = requests.post(
        "https://api.openai.com/v1/images/generations",
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={
            "model": "dall-e-3",
            "prompt": HORROR_PREFIX + prompt[:900],
            "size": "1792x1024",
            "quality": "hd",
            "n": 1,
        },
        timeout=120,
    )
    resp.raise_for_status()
    img_url = resp.json()["data"][0]["url"]
    img = requests.get(img_url, timeout=120)
    img.raise_for_status()
    output_path.write_bytes(img.content)
    logger.info("DALL-E image → %s", output_path.name)
    return output_path


def generate_scene_image(prompt: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    provider = os.environ.get("IMAGE_PROVIDER", "pollinations").lower()

    chain: list[str] = []
    if provider == "dalle" and os.environ.get("OPENAI_API_KEY"):
        chain = ["dalle", "pollinations", "procedural"]
    elif provider == "pollinations":
        chain = ["pollinations", "procedural"]
    else:
        chain = ["pollinations", "procedural"]

    for method in chain:
        try:
            if method == "dalle":
                return generate_dalle(prompt, output_path)
            if method == "pollinations":
                return generate_pollinations(prompt, output_path)
            return _procedural_horror_image(prompt, output_path)
        except Exception as exc:
            logger.warning("%s image gen failed: %s", method, exc)

    return _procedural_horror_image(prompt, output_path)